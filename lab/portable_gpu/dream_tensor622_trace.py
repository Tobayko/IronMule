"""Reconcile live and masked CTAs on all three observed SM86 paths."""

from collections import Counter

from ironmule import expert_binding as binding
from ironmule import expert_compact_carry as carry
from ironmule._experience_store import sha

from . import dream_coverage591_signature as codes
from . import dream_lanes505_trace as earlier
from . import dream_tensor617_ir as ir
from .dream_match import need

legacy = earlier.legacy
HEADER = legacy.HEADER
SITE = legacy.SITE
size = legacy.size
DIMS = {"single": 104, "pair": 104, "fold": 72}


def path(case):
    case.header()
    return carry.mode(case.width, case.legacy)


def carries(c, i, *, incumbent=False):
    g = binding.Group(c.e, c.low, c.first, c.second if c.width > 8 else None, c.labels)
    return carry.predict(c.n, g, i, c.legacy, incumbent=incumbent).values()


def contract(c, index, *, incumbent=False):
    kind = path(c)
    old = legacy.contract("pair" if c.width > 8 else "single", c, index)
    live = int(c.width > 0)
    old["shuffles"] = 4 * 48 * live
    old["multiplies"] += 1024 * 10 * live
    if kind == "fold" and not incumbent:
        old.update(
            right=4 * 144,
            masked=144 * (4 - c.width),
            payload=81920,
            multiplies=1024 * (32 + 10),
            fmas=65536,
        )
    old.update(
        zip(legacy.COUNTERS[22:27], carries(c, index, incumbent=incumbent), strict=True)
    )
    return old


def check_header(case, index, raw, *, incumbent):
    need(type(raw) is bytes and len(raw) == HEADER.size, "unreadable predecessor")
    *values, mask, late = HEADER.unpack(raw)
    observed = dict(zip(legacy.COUNTERS, values, strict=True))
    expected = contract(case, index, incumbent=incumbent)
    need(
        not late
        and set(expected) == set(observed) - {"visits", "lanes"}
        and all(observed[k] == v for k, v in expected.items()),
        "different transfer or activation count",
    )
    return observed, mask


def block(page, case, index, raw, baseline):
    path = page.kind
    p = page.program
    active = int(case.width > 0)
    need(
        path == carry.mode(case.width, case.legacy)
        and sha(p.code) == ir.PINS[path]
        and len(raw) == size(page),
        "unverified execution mode",
    )
    check_header(case, index, baseline, incumbent=True)
    observed, mask = check_header(case, index, raw[: HEADER.size], incumbent=False)
    moves, widens, corrections = 48, DIMS[path], 10
    products = 32 if path == "fold" else 64
    visits = coverage = 0
    phases = [0, 0, 0]
    issues, reduction, enabled, lanes = (Counter() for _ in range(4))
    need(
        0 < p.begin < p.leave < len(p.entries) - 1
        and p.entries.count("Shuffle") == moves
        and p.entries.count("Extract") == widens,
        "unexpected transport",
    )
    slots = zip(
        p.entries, page.physical, SITE.iter_unpack(raw[HEADER.size :]), strict=True
    )
    for i, (op, pc, sample) in enumerate(slots):
        turns, n, warps, issued = sample
        loop = p.begin <= i <= p.leave + 1
        limit = (4 if loop else 1) if active else int(i < 9)
        need(
            turns <= limit
            and turns <= issued <= 8 * turns
            and warps <= issued
            and warps <= n <= 32 * warps
            and (not turns or pc >= 0)
            and (not n or op != "Halt"),
            "impossible instruction",
        )
        if op in earlier.COLLECTIVE or op in {"Copy", "Fill", "Panel"}:
            per = (
                (4, 288, 12, 32)
                if op == "Fill" and path == "fold"
                else (
                    (4, 576, 20, 32) if op in {"Fill", "Panel"} else (4, 1024, 32, 32)
                )
            )
            need(
                loop and sample == (per if active else (0, 0, 0, 0)),
                "different shared transaction",
            )
        if active and loop:
            need(
                (turns, issued) == ((3, 24) if i == p.leave + 1 else (4, 32)),
                "partial reduction",
            )
            if i >= p.leave:
                need(
                    (n, warps) == ((256, 8) if i == p.leave else (768, 24)),
                    "invalid back edge",
                )
        if n:
            coverage |= 1 << i
        visits += turns
        phases[1 if loop else 0 if i < p.begin else 2] += issued
        issues[op] += issued
        if loop:
            reduction[op] += issued
        enabled[op] += warps
        lanes[op] += n
    outputs = observed["outputs"]
    need(
        visits == observed["visits"]
        and lanes.total() == observed["lanes"]
        and coverage == int.from_bytes(mask, "little")
        and issues.total() == sum(phases)
        and reduction.total() == phases[1],
        "inconsistent coverage",
    )
    need(
        lanes["Exit"] == 256
        and lanes["Global"] + lanes["Strong"]
        == observed["descriptors"] + observed["id_loads"]
        and lanes["Strong"] == 256 * active * int(case.legacy)
        and lanes["Map"] == observed["id_stores"]
        and lanes["Copy"] == observed["left"]
        and lanes["Fill"] + lanes["Panel"] == observed["right"]
        and lanes["Header"] == observed["headers"]
        and lanes["Fused"] == observed["fmas"]
        and lanes["Scalar"] + 4 * (lanes["Shared4"] + lanes["Matrix"])
        == observed["payload"] + observed["id_reads"]
        and lanes["Scale"] == observed["multiplies"] + 3 * outputs
        and all(
            lanes[op] == outputs for op in ("Store", "Exp", "Denominator", "Reciprocal")
        )
        and lanes["Shuffle"] == observed["shuffles"] * 256
        and lanes["Extract"] == widens * 1024 * active
        and lanes["Dot"] == observed["dots"] * 256,
        "different operands",
    )
    if not active:
        need(
            (visits, lanes.total(), enabled.total(), issues.total())
            == (9, 2304, 72, 72),
            "unexpected empty path",
        )
    need(
        reduction["Shuffle"] == moves * 32 * active
        and reduction["Extract"] == widens * 32 * active
        and reduction["Scale"] == (products + corrections) * 32 * active
        and reduction["Dot"] == 16 * 32 * active,
        "missing arithmetic or transfer",
    )
    volume = observed["left"] + observed["right"]
    result = {
        "global_input": 4 * (observed["descriptors"] + observed["id_loads"])
        + 16 * (volume + observed["headers"] - observed["masked"]),
        "global_output": 4 * outputs,
        "shared_write": 4 * observed["id_stores"] + 16 * volume,
        "shared_read": 4 * (observed["payload"] + observed["id_reads"]),
        "front": phases[0],
        "loop": phases[1],
        "tail": phases[2],
        "issued": issues.total(),
        "enabled": enabled.total(),
        "lanes": lanes.total(),
        "mma": lanes["Dot"],
        "fp32_fma": observed["fmas"],
        "outputs": outputs,
    }
    return result, +issues, +reduction, +enabled, coverage


def cost(raw, positions):
    need(
        type(raw) is bytes and len(raw) == HEADER.size + positions * SITE.size,
        "unrecognized extent",
    )
    *values, coverage, delay = HEADER.unpack_from(raw)
    stats = dict(zip(legacy.COUNTERS, values, strict=True))
    tallies = list(SITE.iter_unpack(raw[HEADER.size :]))
    visits, lanes, warps, issued = map(sum, zip(*tallies, strict=True))
    need(
        not delay
        and lanes == stats["lanes"]
        and visits == stats["visits"]
        and sum((1 << i) for i, slot in enumerate(tallies) if slot[1])
        == int.from_bytes(coverage, "little"),
        "inconsistent active mask",
    )
    volume = stats["left"] + stats["right"]
    return {
        "issued": issued,
        "enabled": warps,
        "lanes": lanes,
        "global_input": 4 * (stats["descriptors"] + stats["id_loads"])
        + 16 * (volume + stats["headers"] - stats["masked"]),
        "global_output": 4 * stats["outputs"],
        "shared_read": 4 * (stats["payload"] + stats["id_reads"]),
        "shared_write": 4 * stats["id_stores"] + 16 * volume,
    }


def audit(page, case, record, old):
    name = path(case)
    ctrl = "pair" if name == "pair" else "single"
    need(name == page.kind and type(record) is type(old) is bytes, "bad report")
    number = 16 if name == "pair" else 8
    stride = size(page)
    prior = HEADER.size + codes.SITES[ctrl] * SITE.size
    need(len(record) == number * stride and len(old) == number * prior, "partial slot")
    summary = Counter()
    before = Counter()
    coverage = 0
    known = {}
    for i in range(number):
        older = old[i * prior : (i + 1) * prior]
        fresh = record[i * stride : (i + 1) * stride]
        observed, _, _, _, mask = block(page, case, i, fresh, older[: HEADER.size])
        total = cost(fresh, len(page.physical))
        need(all(observed[k] == v for k, v in total.items()), "ledger mismatch")
        summary.update(observed)
        before.update(cost(older, codes.SITES[ctrl]))
        coverage |= mask
        signature = (case.label(), case.width, i // 8)
        row = (fresh[: codes.START], fresh[codes.STOP :])
        need(known.setdefault(signature, row) == row, "unstable counters")
    diff = {k: summary[k] - v for k, v in before.items()}
    fold = name == "fold"
    need(
        diff["global_input"] == diff["global_output"] == 0
        and diff["shared_write"] == (-73728 if fold else 0)
        and diff["shared_read"] == (-524288 if fold else 0),
        "different physical traffic",
    )
    if fold:
        need(
            summary["loop"] == (512 * 32 - 8) * 8
            and summary["fp32_fma"] == 524288
            and summary["issued"] < min(151000, before["issued"]),
            "insufficient narrow work reduction",
        )
    need(summary["outputs"] == 512 * case.width, "lost output")
    return (
        {"current": dict(summary), "before": dict(before), "change": diff},
        coverage,
        known,
    )
