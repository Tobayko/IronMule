"""Defense in depth for the dedicated Linux x86_64 device child.

The parent first drops all groups and privileges, closes descriptors, and
sets a minimal environment. Do not start generated code until after the
second process-wide (TSYNC) filter succeeds. There is no permissive mode.
"""

import ctypes as c
import errno
import os
import resource
import sys

from . import dream_device284 as d

need = d.need
# seccomp_data, classic BPF, Linux x86_64. Deny networking, namespace
# changes, process inspection, execution and io_uring even during cuInit.
FORBIDDEN = (
    41,
    42,
    43,
    44,
    45,
    46,
    47,
    48,
    49,
    50,
    51,
    52,
    54,
    55,
    57,
    58,
    59,
    101,
    155,
    161,
    165,
    166,
    246,
    248,
    249,
    250,
    272,
    288,
    299,
    304,
    308,
    310,
    311,
    321,
    322,
    425,
    426,
    427,
    428,
    429,
    430,
    431,
    432,
    433,
    434,
    438,
    442,
)
# Once buffers and modules are ready allow only ordinary memory, CPU
# synchronization, timing, signals, and operations on already-open fds.
ALLOWED = (
    0,
    1,
    3,
    5,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    19,
    20,
    23,
    24,
    25,
    26,
    27,
    28,
    35,
    36,
    39,
    60,
    63,
    72,
    77,
    96,
    97,
    98,
    99,
    100,
    102,
    104,
    107,
    108,
    110,
    111,
    115,
    121,
    124,
    127,
    128,
    130,
    131,
    137,
    138,
    140,
    142,
    143,
    144,
    145,
    146,
    147,
    148,
    157,
    158,
    186,
    202,
    204,
    217,
    218,
    219,
    228,
    229,
    230,
    231,
    232,
    233,
    234,
    270,
    271,
    273,
    274,
    281,
    284,
    286,
    287,
    290,
    291,
    302,
    309,
    318,
    324,
    334,
    441,
    449,
)
DENY = 0x00050000 | errno.EPERM
ALLOW = 0x7FFF0000


class _Filter(c.Structure):
    _fields_ = [
        ("op", c.c_uint16),
        ("jt", c.c_uint8),
        ("jf", c.c_uint8),
        ("k", c.c_uint32),
    ]


class _Program(c.Structure):
    _fields_ = [("size", c.c_uint16), ("code", c.POINTER(_Filter))]


def _install(rules, accept):
    # Check arch, reject x32 and non-native ABIs, dispatch on syscall nr.
    ops = [
        (0x20, 0, 0, 4),
        (0x15, 1, 0, 0xC000003E),
        (6, 0, 0, DENY),
        (0x20, 0, 0, 0),
        (0x35, 0, 1, 0x40000000),
        (6, 0, 0, DENY),
    ]
    for nr in rules:
        ops.extend([(0x15, 0, 1, nr), (6, 0, 0, ALLOW if accept else DENY)])
    ops.append((6, 0, 0, DENY if accept else ALLOW))
    memory = (_Filter * len(ops))(*(_Filter(*v) for v in ops))
    program = _Program(len(memory), memory)
    libc = c.CDLL(None, use_errno=True)
    need(libc.syscall(317, 1, 1, c.byref(program)) == 0, "filter unavailable")
    return d.digest(bytes(memory))


def _prove(nr, *args):
    libc = c.CDLL(None, use_errno=True)
    c.set_errno(0)
    need(
        libc.syscall(nr, *args) == -1 and c.get_errno() == errno.EPERM,
        "unexpected system-call access",
    )


def start():
    need(
        sys.platform == "linux"
        and os.uname().machine == "x86_64"
        and sys.byteorder == "little"
        and c.sizeof(c.c_void_p) == 8
        and os.getuid() == os.geteuid() != 0
        and not os.getgroups()
        and os.getgid() == os.getegid() != 0
        and sys.flags.isolated
        and sys.flags.no_site
        and sys.flags.dont_write_bytecode,
        "wrong sandbox",
    )
    need(
        set(os.environ)
        <= {
            "PATH",
            "LC_ALL",
            "HOME",
            "TMPDIR",
            "CUDA_VISIBLE_DEVICES",
            "CUDA_MODULE_LOADING",
            "CUDA_CACHE_DISABLE",
            "LD_LIBRARY_PATH",
            "PYTHONCOERCECLOCALE",
        }
        and os.environ.get("CUDA_CACHE_DISABLE") == "1"
        and os.environ.get("CUDA_MODULE_LOADING") == "EAGER"
        and not [k for k in os.listdir("/proc/self/fd") if int(k) > 3],
        "foreign environment",
    )
    with open("/proc/self/status", encoding="ascii") as f:
        status = {k: v.strip() for k, v in (line.split(":", 1) for line in f)}
    need(
        all(int(status[k], 16) == 0 for k in ("CapEff", "CapInh", "CapPrm", "CapAmb")),
        "unintended capabilities",
    )
    limits = {}
    for name, value in (
        ("CORE", 0),
        ("CPU", 150),
        ("NOFILE", 256),
        ("NPROC", 64),
        ("FSIZE", 0),
    ):
        key = getattr(resource, "RLIMIT_" + name)
        ceiling = resource.getrlimit(key)[1]
        if ceiling != resource.RLIM_INFINITY:
            value = min(ceiling, value)
        resource.setrlimit(key, (value, value))
        limits[name] = value
    libc = c.CDLL(None, use_errno=True)
    need(
        libc.prctl(38, 1, 0, 0, 0) == 0
        and libc.prctl(4, 0, 0, 0, 0) == 0
        and libc.prctl(39, 0, 0, 0, 0) == 1,
        "unsafe privileges",
    )
    signature = _install(FORBIDDEN, False)
    _prove(41, 2, 1, 0)
    return {
        "uid": os.getuid(),
        "gid": os.getgid(),
        "limits": limits,
        "start": signature,
    }


def seal():
    signature = _install(ALLOWED, True)
    _prove(41, 2, 1, 0)
    _prove(257, -100, b"/dev/null", 0, 0)
    _prove(56, 0x00000800, 0, 0, 0, 0)
    return signature
