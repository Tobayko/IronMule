"""Device-side preparation for the isolated expert experiment.

No provider access or permission to activate a result. The driver receives
only the three fixed SM86 functions. The old randomized names are opaque
timing slots inside the original measurement routine. Export the assigned
names before a record may leave this module.
"""

from __future__ import annotations

import ctypes as c

from . import dream_device737 as dispatch
from . import dream_intervention as plan

driver, stock, source, need = plan.driver, plan.stock, plan.source, plan.need


def _columns(gpu, raw, symbol):
    """Check all resources separately for the new dynamic-memory layout."""
    need(
        "columns" not in gpu.modules and dispatch.signature("columns", raw) == symbol,
        "unbound columns image",
    )
    module, function = driver.p(), driver.p()
    gpu.api.cuModuleLoadData(c.byref(module), raw)
    gpu.api.cuModuleGetFunction(
        c.byref(function), module, symbol["name"].encode("ascii")
    )
    attr = {}
    for i, key in enumerate(driver.ATTR):
        value = driver.i32()
        gpu.api.cuFuncGetAttribute(c.byref(value), i, function)
        attr[key] = value.value
    occ = driver.i32()
    gpu.api.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        c.byref(occ), function, 256, dispatch.SHARED
    )
    need(
        module.value
        and function.value
        and attr["threads"] == 256
        and attr["sm"] == 86
        and attr["registers"] == symbol["registers"]
        and attr["local"] == 0
        and 0 <= attr["shared"] <= 49152 - dispatch.SHARED
        and 1 <= occ.value <= 6,
        "invalid occupancy",
    )
    gpu.modules["columns"] = module
    gpu.functions["columns"] = function
    gpu.inventory["columns"] = dict(
        **attr,
        active=occ.value,
        dynamic=dispatch.SHARED,
        image=symbol["image"],
        symbol=symbol["name"],
    )


def load(gpu, cubins):
    checked = plan.images(cubins)
    need(
        not gpu.modules
        and not gpu.functions
        and not gpu.inventory
        and gpu.launches == 0,
        "dirty context",
    )
    for kind in ("routed", "oracle"):
        gpu.load(kind, cubins[kind], checked[kind])
    _columns(gpu, cubins["columns"], checked["columns"])
    need(
        all(
            len({h.value for h in items.values()}) == 3 and set(items) == set(checked)
            for items in (gpu.modules, gpu.functions)
        ),
        "wrong module count",
    )
    return checked


def prepare(gpu, kind, n, addresses):
    words = dispatch.arguments(kind, n, addresses)
    if kind == "routed":
        return gpu.build(kind, n, addresses)
    storage, argv = driver.pack_args(words)
    return storage, (
        gpu.functions["columns"],
        n + 256,
        8,
        1,
        32,
        8,
        1,
        dispatch.SHARED,
        None,
        argv,
        None,
    )


def stage(gpu, spec, rows, weights):
    """All descriptors and witnesses are validated before device allocation."""
    staged, contract = plan.program(spec, rows)
    need(
        set(weights) == set(contract["weights"])
        and all(
            type(data) is bytes
            and len(data) == stock.BANK
            and stock.digest(data) == contract["weights"][name]
            for name, data in weights.items()
        ),
        "unbound matrix",
    )
    need(not gpu.taken and not gpu.buffers, "nonempty buffers")
    banks = tuple(gpu.allocation(role, weights[role]) for role in ("up", "gate"))
    result = []
    for i, (y, ids, packets, witness, slots) in enumerate(staged):
        n = stock.LENGTHS[i]
        common = (*banks, gpu.allocation([i, "y"], y), gpu.allocation([i, "ids"], ids))
        pointers = {k: gpu.allocation([i, k], v) for k, v in packets.items()}
        size = n * 8 * 512 * 4
        dst = gpu.allocation([i, "dst"], size)
        prepared = {}
        for slot, arm in plan.LABEL.items():
            kind = "routed" if arm == "routed" else "columns"
            alias = (
                "legacy"
                if arm == "routed"
                else contract["panels"][i]["policies"][arm]["alias"]
            )
            prepared[slot] = prepare(gpu, kind, n, (*common, pointers[alias], dst))
        sample = gpu.allocation([i, "pairs"], witness)
        small = gpu.allocation([i, "scalar"], len(witness) // 2)
        oracle = gpu.build("oracle", len(slots), (sample, small))
        result.append((prepared, dst, size, oracle, small, slots))
    need(gpu.taken == contract["allocated_bytes"], "resident set changed")
    return result, contract


def evaluate(gpu, prepared, record):
    """Use all original data comparisons, timings and canary checks."""
    need(gpu.launches == 0, "preexisting launches")
    source.evaluate(gpu, prepared, record)
    need(gpu.launches == plan.LAUNCHES and record["step"] == "checked", "early exit")
    translate(record)


def translate(record):
    """Relabel the original timing slots, preserving each recorded number."""
    for i, panel in enumerate(record["panels"]):
        panel["warm"] = [[plan.LABEL[key], d] for key, d in panel["warm"]]
        for (r, arm, order), window in zip(
            plan.blocks(i), panel["windows"], strict=True
        ):
            need(
                window[0] == r and plan.LABEL[window[1]] == arm and window[2] == order,
                "slot order changed",
            )
            window[1] = arm
            for row in window[3]:
                row[0] = plan.LABEL[row[0]]
