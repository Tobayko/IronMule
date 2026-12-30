"""Account independently for every warp in the canonical scale replay."""

from collections import Counter

from ironmule._experience_store import sha

from . import dream_period720_audit as control
from . import dream_scale_host as host
from .dream_match import need

parent = control.parent
HEADER, SITE = control.HEADER, control.SITE
COLUMNS = control.COLUMNS
group = control.group
CONTROL = control.CONTROL


def _one(page, case, block, raw, changed):
    program = page.program
    kind = page.kind
    metrics = parent.reference.cost(raw, len(page.physical))
    *values, _, deferred = HEADER.unpack_from(raw)
    actual = dict(zip(COLUMNS, values, strict=True))
    expected = parent.contract(case, block)
    from . import dream_scale_views as views

    selectors = {r[0] for r in views.SITES[kind]} if changed else set()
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
        if i in selectors:
            need(
                ins == "Permute"
                and row == ((4, 1024, 32, 32) if case.width else (0, 0, 0, 0)),
                "inactive or missing coefficient selector",
            )
        if kind == "fold" and physical == (2671 if changed else 2683):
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
            change["issued"] == change["enabled"] == change["body"] == -128 * blocks
            and change["lanes"] == -4096 * blocks
            and not any(
                n
                for k, n in change.items()
                if k not in ("issued", "enabled", "body", "lanes")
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
        "service": False,
        "eligible": False,
        "grant": False,
        "device": False,
    }
