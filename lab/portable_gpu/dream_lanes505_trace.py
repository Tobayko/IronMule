"""Reconcile SM86 replay site counts, including disabled lanes and carries.

The counters describe the instruction interpreter. No device cycles, rates
or timing can be recovered from them.
"""

from collections import Counter

from ironmule._experience_store import sha

from . import dream_lanes505_ir as reader
from . import dream_pairs493_trace as legacy
from .dream_match import need

HEADER = legacy.HEADER
SITE = legacy.SITE
size = legacy.size
COLLECTIVE = {
    "Matrix",
    "Dot",
    "Header",
    "Wait",
    "Fence",
    "Commit",
    "Shuffle",
    "Extract",
}
UNCHANGED = ("carry_x", "carry_y", "carry_ids", "carry_descriptor", "carry_output")


def _cta(page, case, index, raw, baseline=None):
    need(type(raw) is bytes and len(raw) == size(page), "block extent")
    *values, mask, late = HEADER.unpack_from(raw)
    need(
        page.kind in reader.EXCHANGE and page.program.code[:4] == b"IL05",
        "wrong reader",
    )
    need(not late, "late-header")
    moves, widens = reader.EXCHANGE[page.kind]
    totals = dict(zip(legacy.COUNTERS, values, strict=True))
    expected = legacy.contract(page.kind, case, index)
    live = int(case.width > 0)
    expected["shuffles"] = 4 * moves * live
    if baseline is not None:
        need(
            type(baseline) is bytes and len(baseline) == HEADER.size,
            "unbound carry record",
        )
        control = HEADER.unpack(baseline)
        old = dict(zip(legacy.COUNTERS, control[:29], strict=True))
        need(
            control[-1] == 0
            and old["shuffles"] == 128 * live
            and all(
                old[k] == v for k, v in legacy.contract(page.kind, case, index).items()
            ),
            "invalid predecessor",
        )
        expected.update({k: old[k] for k in UNCHANGED})
    need(
        all(totals[k] == n for k, n in expected.items()), "wrong input or output count"
    )
    visits = coverage = 0
    p = page.program
    phases = [0, 0, 0]
    issues, reduction, enabled, lanes = (Counter() for _ in range(4))
    need(0 < p.begin < p.leave < len(p.entries) - 1, "reduction boundary")
    need(
        p.entries.count("Shuffle") == moves and p.entries.count("Extract") == widens,
        "lost transport",
    )
    slots = zip(
        p.entries, page.physical, SITE.iter_unpack(raw[HEADER.size :]), strict=True
    )
    for i, (op, pc, sample) in enumerate(slots):
        turns, n, w, issued = sample
        loop = p.begin <= i <= p.leave + 1
        limit = (4 if loop else 1) if live else int(i < 9)
        need(
            turns <= limit
            and turns <= issued <= 8 * turns
            and w <= issued
            and w <= n <= 32 * w
            and (not turns or pc >= 0)
            and (not n or op != "Halt"),
            "impossible instruction",
        )
        if op in COLLECTIVE or op in {"Copy", "Fill", "Panel"}:
            per = (4, 576, 20, 32) if op in {"Fill", "Panel"} else (4, 1024, 32, 32)
            need(
                loop and sample == (per if live else (0, 0, 0, 0)),
                "different shared transaction",
            )
        if live and loop:
            need(
                (turns, issued) == ((3, 24) if i == p.leave + 1 else (4, 32)),
                "partial reduction",
            )
            if i >= p.leave:
                need(
                    (n, w) == ((256, 8) if i == p.leave else (768, 24)),
                    "invalid back edge",
                )
        if n:
            coverage |= 1 << i
        visits += turns
        phases[1 if loop else 0 if i < p.begin else 2] += issued
        issues[op] += issued
        if loop:
            reduction[op] += issued
        enabled[op] += w
        lanes[op] += n
    need(
        visits == totals["visits"]
        and lanes.total() == totals["lanes"]
        and coverage == int.from_bytes(mask, "little")
        and issues.total() == sum(phases)
        and reduction.total() == phases[1],
        "inconsistent coverage",
    )
    need(
        lanes["Exit"] == 256
        and lanes["Global"] + lanes["Strong"]
        == totals["descriptors"] + totals["id_loads"]
        and lanes["Strong"] == 256 * live * int(case.legacy)
        and lanes["Map"] == totals["id_stores"]
        and lanes["Copy"] == totals["left"]
        and lanes["Fill"] + lanes["Panel"] == totals["right"]
        and lanes["Header"] == totals["headers"]
        and lanes["Fused"] == totals["fmas"]
        and lanes["Scalar"] + 4 * (lanes["Shared4"] + lanes["Matrix"])
        == totals["payload"] + totals["id_reads"]
        and lanes["Scale"] == totals["multiplies"] + 3 * totals["outputs"]
        and all(
            lanes[op] == totals["outputs"]
            for op in ("Store", "Exp", "Denominator", "Reciprocal")
        )
        and lanes["Shuffle"] == totals["shuffles"] * 256
        and lanes["Extract"] == widens * 1024 * live
        and lanes["Dot"] == totals["dots"] * 256,
        "different operands",
    )
    if not live:
        need(
            (visits, lanes.total(), enabled.total(), issues.total())
            == (9, 2304, 72, 72),
            "unexpected empty path",
        )
    volume = totals["left"] + totals["right"]
    need(
        reduction["Shuffle"] == moves * 32 * live
        and reduction["Extract"] == widens * 32 * live,
        "missing traffic",
    )
    result = {
        "global_input": 4 * (totals["descriptors"] + totals["id_loads"])
        + 16 * (volume + totals["headers"] - totals["masked"]),
        "global_output": 4 * totals["outputs"],
        "shared_write": 4 * totals["id_stores"] + 16 * volume,
        "shared_read": 4 * (totals["payload"] + totals["id_reads"]),
        "front": phases[0],
        "loop": phases[1],
        "tail": phases[2],
        "issued": issues.total(),
        "enabled": enabled.total(),
        "lanes": lanes.total(),
        "mma": lanes["Dot"],
        "fp32_fma": totals["fmas"],
        "outputs": totals["outputs"],
    }
    return result, +issues, +reduction, +enabled, coverage


def report(page, cases, answers, raw, control=None, old_size=0):
    """Match both planes byte for byte and optionally bind the parent trace."""
    need(
        type(raw) is bytes and len(cases) == len(answers) and 0 < len(cases) <= 12,
        "missing cases",
    )
    need(
        (control is None and old_size == 0)
        or (
            type(control) is bytes and type(old_size) is int and old_size > HEADER.size
        ),
        "wrong baseline",
    )
    at = prev = mask = 0
    evidence = []
    rows = []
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
            prior = None if control is None else control[prev : prev + HEADER.size]
            *items, bits = _cta(page, case, i, raw[at : at + stride], prior)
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
            raw[at : at + len(answer)] == answer
            and (control is None or control[prev : prev + len(answer)] == answer),
            "preactivation mismatch",
        )
        at += len(answer)
        prev += len(answer)
        hashes.append(sha(answer))
        evidence.append(fingerprints)
        rows.append({"sample": case.info(), **{k: dict(v) for k, v in parts.items()}})
    need(
        len(raw) == at and (control is None or len(control) == prev),
        "unexpected trailing data",
    )
    return {
        "rows": rows,
        "answers": hashes,
        "sites": evidence,
        "mask": hex(mask),
        "input": sha(raw),
        "bytes": len(raw),
        "measured": False,
    }
