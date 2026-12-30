"""Small CUDA driver bridge restricted to the V284 experiment.

Only the isolated worker instantiates this class. Never JIT source or PTX.
Load prechecked cubins into a private context and use a single default
stream. The fixed ctypes signatures also make pointer truncation an error.
"""

import ctypes as c
import os

from . import dream_device284 as d

need = d.need
u32, u64, i32, p = c.c_uint32, c.c_uint64, c.c_int32, c.c_void_p
ref = c.byref
ip, up, pp = c.POINTER(i32), c.POINTER(u64), c.POINTER(p)
ATTR = ("threads", "shared", "constant", "local", "registers", "ptx", "sm")
FUNCTIONS = {
    "cuInit": [u32],
    "cuDriverGetVersion": [ip],
    "cuDeviceGetCount": [ip],
    "cuDeviceGet": [ip, i32],
    "cuDeviceGetName": [p, i32, i32],
    "cuDeviceGetAttribute": [ip, i32, i32],
    "cuDeviceTotalMem_v2": [up, i32],
    "cuCtxCreate_v2": [pp, u32, i32],
    "cuCtxDestroy_v2": [p],
    "cuCtxSynchronize": [],
    "cuMemGetInfo_v2": [up, up],
    "cuMemAlloc_v2": [up, u64],
    "cuMemFree_v2": [u64],
    "cuMemcpyHtoD_v2": [u64, p, u64],
    "cuMemcpyDtoH_v2": [p, u64, u64],
    "cuMemsetD32_v2": [u64, u32, u64],
    "cuModuleLoadData": [pp, p],
    "cuModuleUnload": [p],
    "cuModuleGetFunction": [pp, p, c.c_char_p],
    "cuFuncGetAttribute": [ip, i32, p],
    "cuOccupancyMaxActiveBlocksPerMultiprocessor": [ip, p, i32, u64],
    "cuEventCreate": [pp, u32],
    "cuEventDestroy_v2": [p],
    "cuEventRecord": [p, p],
    "cuEventSynchronize": [p],
    "cuEventElapsedTime": [c.POINTER(c.c_float), p, p],
    "cuLaunchKernel": [p, u32, u32, u32, u32, u32, u32, u32, p, pp, pp],
}
RED = 4096
MAX_ALLOC = 400 << 20
ORACLE = "9dbe8240d97342ec6be33f79134573418b05ad0cb208dcc595f6fed71613b246"


def check(code, name, args):
    if code != 0:
        raise RuntimeError(f"{name.__name__} failed with {code}")


def pack_args(words):
    values = []
    for width, value in words:
        if width == 12:
            need(
                type(value) is tuple
                and len(value) == 3
                and all(type(v) is int and 0 <= v < 1 << 32 for v in value),
                "invalid uint3",
            )
            values.append((u32 * 3)(*value))
        else:
            need(
                width in (4, 8)
                and type(value) is int
                and 0 <= value < 1 << (width * 8),
                "invalid parameter",
            )
            values.append((u32 if width == 4 else u64)(value))
    array = (p * len(values))(*(c.addressof(v) for v in values))
    # Retain the original objects, array itself contains raw pointers.
    return values, array


class Driver:
    def __init__(self):
        need(
            c.sizeof(p) == 8 and os.geteuid() != 0 and not os.getgroups(),
            "unisolated process",
        )
        library = c.CDLL("libcuda.so.1")
        for name, types in FUNCTIONS.items():
            fn = getattr(library, name)
            fn.argtypes = types
            fn.restype = i32
            fn.errcheck = check
        self.api = library
        library.cuInit(0)
        count = i32()
        library.cuDeviceGetCount(ref(count))
        need(count.value == 1, "not one GPU")
        device = i32()
        version = i32()
        buf = c.create_string_buffer(128)
        total = u64()
        library.cuDriverGetVersion(ref(version))
        library.cuDeviceGet(ref(device), 0)
        library.cuDeviceGetName(buf, len(buf), device)
        library.cuDeviceTotalMem_v2(ref(total), device)
        attributes = []
        for key in (75, 76, 16, 10, 8, 1):
            value = i32()
            library.cuDeviceGetAttribute(ref(value), key, device)
            attributes.append(value.value)
        need(
            buf.value == b"NVIDIA RTX A6000"
            and attributes[:4] == [8, 6, 84, 32]
            and attributes[4] >= max(d.SMEM.values())
            and attributes[5] >= 256
            and total.value >= 46 << 30
            and version.value >= 12080,
            "wrong target",
        )
        self.ctx = p()
        library.cuCtxCreate_v2(ref(self.ctx), 0, device)
        self.device = {
            "name": buf.value.decode("ascii"),
            "attributes": attributes,
            "driver": version.value,
            "total": total.value,
            "free_before": self.free(),
        }
        need(self.device["free_before"] >= 44 << 30, "busy GPU")
        self.events = [p(), p()]
        for event in self.events:
            library.cuEventCreate(ref(event), 0)
        self.modules = {}
        self.functions = {}
        self.inventory = {}
        self.taken = 0
        self.buffers = []
        self.launches = 0

    def free(self):
        available, total = u64(), u64()
        self.api.cuMemGetInfo_v2(ref(available), ref(total))
        return available.value

    def load(self, arm, cube, meta):
        oracle = arm == "oracle"
        need(
            arm not in self.modules
            and arm in (*d.ARMS, "oracle")
            and d.digest(cube) == meta["image"]
            and (not oracle or meta["image"] == ORACLE),
            "bad load",
        )
        module, func = p(), p()
        self.api.cuModuleLoadData(ref(module), cube)
        self.api.cuModuleGetFunction(ref(func), module, meta["name"].encode("ascii"))
        fields = {}
        for i, k in enumerate(ATTR):
            x = i32()
            self.api.cuFuncGetAttribute(ref(x), i, func)
            fields[k] = x.value
        shared = 0 if oracle else d.SMEM[arm]
        active = i32()
        self.api.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ref(active), func, 256, shared
        )
        need(
            module.value
            and func.value
            and fields["threads"] >= 256
            and fields["sm"] == 86
            and fields["registers"] == meta["registers"]
            and fields["shared"] + shared <= 49152
            and 1 <= active.value <= 6,
            "unexpected module resources",
        )
        self.modules[arm] = module
        self.functions[arm] = func
        self.inventory[arm] = {
            **fields,
            "active": active.value,
            "dynamic": shared,
            "image": meta["image"],
            "symbol": meta["name"],
        }

    def allocation(self, tag, raw):
        readonly = type(raw) is bytes
        size = len(raw) if readonly else raw
        need(
            type(size) is int
            and size > 0
            and size % 4 == 0
            and self.taken + size + 2 * RED <= MAX_ALLOC,
            "allocation bound",
        )
        self.taken += size + 2 * RED
        addr = u64()
        self.api.cuMemAlloc_v2(ref(addr), size + 2 * RED)
        a = addr.value
        need(
            a
            and a % 256 == 0
            and all(
                a + size + 2 * RED <= old or old + n + 2 * RED <= a
                for old, n, *_ in self.buffers
            ),
            "overlapping device buffers",
        )
        left = bytes.fromhex(d.digest(d.salt([tag, 0]))) * (RED // 32)
        right = bytes.fromhex(d.digest(d.salt([tag, 1]))) * (RED // 32)
        self.api.cuMemcpyHtoD_v2(a, left, RED)
        self.api.cuMemcpyHtoD_v2(a + RED + size, right, RED)
        if readonly:
            self.api.cuMemcpyHtoD_v2(a + RED, raw, size)
        self.buffers.append((a, size, left, right, d.digest(raw) if readonly else None))
        return a + RED

    def copy(self, addr, n):
        data = c.create_string_buffer(n)
        self.api.cuMemcpyDtoH_v2(data, addr, n)
        return data.raw

    def validate(self, full):
        for a, n, left, right, expected in self.buffers:
            need(
                self.copy(a, RED) == left and self.copy(a + RED + n, RED) == right,
                "modified red zone",
            )
            if expected and (full or n < d.BANK):
                need(d.digest(self.copy(a + RED, n)) == expected, "input changed")

    def build(self, arm, n, addresses):
        if arm == "oracle":
            need(len(addresses) == 2 and 2 <= n <= 16, "oracle grid")
            words = [(8, x) for x in addresses]
            grid, block, smem = (2 * n, 1, 1), (256, 1, 1), 0
        else:
            words = d.args(arm, n, addresses)
            grid, block, smem = (n + 256, 8, 1), (32, 8, 1), d.SMEM[arm]
        storage, argv = pack_args(words)
        spec = (self.functions[arm], *grid, *block, smem, None, argv, None)
        return storage, spec

    def run(self, prepared, addr, size, *, timed):
        need(
            type(timed) is bool
            and any(
                a + RED == addr and n == size and not expected
                for a, n, _, _, expected in self.buffers
            ),
            "wrong output",
        )
        launch = self.api.cuLaunchKernel
        args = prepared[1]
        self.api.cuMemsetD32_v2(addr, 0x7FC0BEEF, size // 4)
        start, end = self.events
        if timed:
            self.api.cuEventRecord(start, None)
            for _ in range(d.INNER):
                launch(*args)
            self.api.cuEventRecord(end, None)
            self.api.cuEventSynchronize(end)
            elapsed = c.c_float()
            self.api.cuEventElapsedTime(ref(elapsed), start, end)
            ns = round(elapsed.value * 1_000_000)
            self.launches += d.INNER
            need(0 < ns <= 1_000_000_000, "invalid CUDA interval")
        else:
            launch(*args)
            self.api.cuCtxSynchronize()
            ns = 0
            self.launches += 1
        return ns, self.copy(addr, size)

    def close(self):
        self.api.cuCtxSynchronize()
        for addr, *_ in self.buffers:
            self.api.cuMemFree_v2(addr)
        for event in self.events:
            self.api.cuEventDestroy_v2(event)
        for module in self.modules.values():
            self.api.cuModuleUnload(module)
        self.api.cuCtxDestroy_v2(self.ctx)
