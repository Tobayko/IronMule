"""Independently count work and compare both unactivated output planes.

This verifier accepts raw counters for a known instruction image. The old
traffic, lane shapes and enabled-work tests still apply. The integer product
is wider and the explicit binary correction must account for the difference
in the floating multiplication counter.
"""

from collections import Counter

from ironmule._experience_store import sha

from . import dream_lanes505_trace as earlier
from . import dream_nibble527_ir as core
from .dream_match import need

legacy = earlier.legacy
HEADER = earlier.HEADER
SITE = earlier.SITE
size = earlier.size
PROGRAM = "a4e7cc367799c7c54b7bd7294804bd5a5bfff872fa3c1681e6b35616be08d553"
CONTROL = "1f1260daed6ea5da42f67044e49d7ef5ccbd36a9ab54c1d9255a9f82581dbc81"
STANDALONE = (48, 104, 10)


def block(page, case, index, raw, baseline, dimensions, control_moves):
    path = page.kind
    p = page.program
    active = int(case.width > 0)
    moves, widens, corrections = dimensions
    need(
        type(raw) is bytes
        and len(raw) == size(page)
        and type(baseline) is bytes
        and len(baseline) == HEADER.size,
        "unknown work extent",
    )
    *values, mask, late = HEADER.unpack(raw[: HEADER.size])
    *prior, _, delay = HEADER.unpack(baseline)
    old = dict(zip(legacy.COUNTERS, prior, strict=True))
    observed = dict(zip(legacy.COUNTERS, values, strict=True))
    expected = legacy.contract(path, case, index)
    expected["shuffles"] = 4 * control_moves * active
    need(
        not delay and not late and all(old[k] == v for k, v in expected.items()),
        "incomplete predecessor",
    )
    expected["shuffles"] = 4 * moves * active
    expected["multiplies"] += 1024 * corrections * active
    expected.update({k: old[k] for k in earlier.UNCHANGED})
    need(
        set(expected) == set(observed) - {"lanes", "visits"}
        and all(observed[k] == v for k, v in expected.items()),
        "different input, carries, multiplication, or load count",
    )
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
            per = (4, 576, 20, 32) if op in {"Fill", "Panel"} else (4, 1024, 32, 32)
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
        and reduction["Scale"] == (64 + corrections) * 32 * active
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


def fold(page, cases, answers, raw, control, old_size, dimensions, control_moves):
    need(
        type(raw) is type(control) is bytes
        and 0 < len(cases) == len(answers) <= 12
        and type(old_size) is int
        and old_size > HEADER.size,
        "unbound outputs",
    )
    at = prev = mask = 0
    rows = []
    evidence = []
    hashes = []
    stride = size(page)
    for case, answer in zip(cases, answers, strict=True):
        need(
            type(answer) is bytes and len(answer) == 4096 * case.width,
            "invalid reference",
        )
        parts = {
            key: Counter() for key in ("summary", "issues", "reduction", "enabled")
        }
        fingerprints = []
        for i in range(16 if case.width > 8 else 8):
            prior = control[prev : prev + HEADER.size]
            *items, bits = block(
                page, case, i, raw[at : at + stride], prior, dimensions, control_moves
            )
            for dst, group in zip(parts.values(), items, strict=True):
                dst.update(group)
            fingerprints.append(sha(raw[at + HEADER.size : at + stride]))
            mask |= bits
            at += stride
            prev += old_size
        counts = parts["summary"]
        need(
            counts["outputs"] == 512 * case.width
            and parts["issues"].total() == counts["issued"]
            and parts["enabled"].total() == counts["enabled"]
            and parts["reduction"].total() == counts["loop"],
            "workload mismatch",
        )
        need(
            raw[at : at + len(answer)] == answer == control[prev : prev + len(answer)],
            "preactivation mismatch",
        )
        at += len(answer)
        prev += len(answer)
        hashes.append(sha(answer))
        evidence.append(fingerprints)
        rows.append({"sample": case.info(), **{k: dict(v) for k, v in parts.items()}})
    need(len(raw) == at and len(control) == prev, "trailing bytes or extra case")
    return {
        "rows": rows,
        "answers": hashes,
        "sites": evidence,
        "mask": hex(mask),
        "input": sha(raw),
        "bytes": len(raw),
        "measured": False,
    }


def report(page, cases, answers, raw, control, old_size):
    need(
        page.kind == "parent"
        and sha(page.program.code) == PROGRAM
        and tuple(range(1032)) == page.physical
        and len(core.changes(page)["inverse"]) == 10
        and old_size == HEADER.size + 1056 * SITE.size,
        "unknown projection",
    )
    return fold(page, cases, answers, raw, control, old_size, STANDALONE, 48)
