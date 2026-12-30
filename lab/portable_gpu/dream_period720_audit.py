"""Audit paired CPU shadow executions, without conferring GPU eligibility."""

from __future__ import annotations

from collections import Counter

from ironmule._experience_store import sha

from . import dream_occupancy649_trace as parent
from . import dream_pairs493_data as group
from . import dream_period719_host as host
from .dream_match import need

HEADER, SITE = parent.HEADER, parent.SITE
COLUMNS = parent.reference.legacy.COUNTERS
CONTROL = {
    "pair": "dbb7180b915ddcddc9ca96861cc789620fe2713ce1db4ea0015bcd1736707a88",
    "single": "d2e1f123fae035269d7011c374f66aee394b3a3ab3fbd24c71d443ec17039528",
    "fold": "a658da62f8351bd95676c39d186fabf674fd28d9ca4a720eb49c85b63d99b0d5",
}


def carries(case, cta):
    """Count low-word wraps independently from the resident address decoder."""
    inherited = parent.carries(case, cta)
    if not case.width or case.e or cta:
        return inherited
    # Only the very first row of expert zero can touch the nonwrapped
    # part. Plane 0 has 32 bytes left (two data packets) and plane 1 has
    # 256 (fourteen data packets and both headers, read by 2 or 4 lanes).
    paired = case.width > 8
    payload = 4096 if paired else 8192
    missing = 16 + 2 * (4 if paired else 2)
    return (2048 + payload - missing, *inherited[1:])


def encode_pair(arm, case, original, packed):
    """Replace precisely one checked input pair, retaining the rank and Y bytes."""
    header = case.header()
    need(
        type(original) is type(packed) is bytes and original.startswith(header),
        "changed descriptor",
    )
    if not case.width:
        need(original == header and not packed, "data for empty group")
        return header
    start, stop = len(header), len(header) + host.PAIR
    need(len(original) == stop + group.QUANTIZED * case.width, "wrong sample length")
    host.bind(arm, original[start:stop], packed, arm.program.layout.fingerprint)
    return header + packed + original[stop:]


def _one(page, case, block, raw, changed):
    program = page.program
    kind = page.kind
    metrics = parent.reference.cost(raw, len(page.physical))
    *values, _, deferred = HEADER.unpack_from(raw)
    actual = dict(zip(COLUMNS, values, strict=True))
    expected = parent.contract(case, block)
    if changed:
        expected.update(zip(COLUMNS[22:27], carries(case, block), strict=True))
    need(
        not deferred
        and set(expected) == set(actual) - {"visits", "lanes"}
        and all(actual[k] == v for k, v in expected.items()),
        "bad traffic, output or carry count",
    )
    issued, active = [0] * 3, 0
    for i, (ins, physical, row) in enumerate(
        zip(
            program.entries,
            page.physical,
            SITE.iter_unpack(raw[HEADER.size :]),
            strict=True,
        )
    ):
        visits, lanes, warps, slots = row
        need(
            visits <= slots <= 8 * visits
            and warps <= slots
            and warps <= lanes <= 32 * warps
            and (not visits or physical >= 0)
            and (not lanes or ins != "Halt"),
            "invalid lane coverage",
        )
        stage = 0 if i < program.begin else 1 if i <= program.leave + 1 else 2
        if stage == 1:
            expected_visits = (3 if i == program.leave + 1 else 4) if case.width else 0
            need(
                (visits, slots) == (expected_visits, 8 * expected_visits),
                "missing or extra issue",
            )
        if kind == "fold" and physical == (2680 if changed else 2683):
            need(
                row == (1, 256 - 64 * case.width, 8 * int(case.width < 4), 8),
                "incorrect compact exit",
            )
        issued[stage] += slots
        if ins == "Dot":
            active += lanes
    need(
        sum(issued) == metrics["issued"] and active == 256 * actual["dots"],
        "wrong MMA work",
    )
    return metrics | {
        "setup": issued[0],
        "body": issued[1],
        "tail": issued[2],
        "mma": active,
        "outputs": actual["outputs"],
        "checked_weights": actual["headers"] + actual["left"],
    }


def measure(page, cases, truths, raw, *, changed):
    need(
        type(changed) is bool
        and type(raw) is bytes
        and type(cases) is tuple
        and 0 < len(cases) <= 12
        and len(cases) == len(truths)
        and all(type(c) is group.Case and page.kind == parent.path(c) for c in cases),
        "different batch",
    )
    stride = HEADER.size + len(page.physical) * SITE.size
    start = 0
    samples = []
    for case, truth in zip(cases, truths, strict=True):
        count = 16 if case.width > 8 else 8
        end = start + count * stride
        need(
            type(truth) is bytes
            and len(truth) == case.width * 4096
            and end + len(truth) <= len(raw)
            and raw[end : end + len(truth)] == truth,
            "truncated batch or incorrect scalar",
        )
        total = Counter()
        for i in range(count):
            at = start + stride * i
            total.update(_one(page, case, i, raw[at : at + stride], changed))
        need(total["outputs"] == 512 * case.width, "incomplete output pairs")
        start = end + len(truth)
        samples.append(dict(total))
    need(start == len(raw), "unexpected response")
    return samples


def evaluate(old, page, cases, truths, control, candidate):
    need(
        old.kind == page.kind
        and page.kind in host.PAGES
        and sha(page.program.code) == host.PAGES[page.kind]
        and sha(old.program.code) == CONTROL[old.kind],
        "unpaired program",
    )
    a = measure(old, cases, truths, control, changed=False)
    b = measure(page, cases, truths, candidate, changed=True)
    records = []
    for case, base, current, truth in zip(cases, a, b, truths, strict=True):
        change = {k: current[k] - v for k, v in base.items()}
        blocks = (16 if case.width > 8 else 8) if case.width else 0
        need(
            change["issued"] == change["enabled"] == change["setup"] == -8 * blocks
            and change["lanes"] == -256 * blocks
            and not any(
                n
                for k, n in change.items()
                if k not in ("issued", "enabled", "setup", "lanes")
            ),
            "unexplained work change",
        )
        records.append(
            {
                "sample": case.info(),
                "reference": sha(truth),
                "words": len(truth) // 4,
                "prior": base,
                "delta": change,
            }
        )
    return {
        "samples": records,
        "control": sha(control),
        "reader": sha(candidate),
        "performance": None,
        **host.reader.full.builder.DENY,
    }
