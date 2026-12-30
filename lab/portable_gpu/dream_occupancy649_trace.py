"""Verify the wider policy against its own parent and its registered forecast.

The control counters are taken from the unchanged, narrower interpreter.
The two extended cases change both the carried addresses and the number
of physical instruction sites. Every other case must be byte-identical.
"""

from collections import Counter

from ironmule import expert_dispatch_account as geometry
from ironmule._experience_store import sha

from . import dream_occupancy646_full as full
from .dream_match import need
from .dream_pairs494_counters import same

forecast = full.planner
prior = forecast.stats
reference = prior.prior
ir = prior.ir
codes = prior.codes
size = prior.size
HEADER, SITE = prior.HEADER, prior.SITE
BOUND = geometry.Bound(4, 4)


def path(case):
    case.header()
    return BOUND.mode(case.width, case.legacy)


def catalogue(table, prices, policy):
    need(full.select(policy, table, prices) == BOUND, "unverified width decision")
    result = dict(table)
    for n in (3, 4):
        key = "single", n, 0
        signature, cost = forecast.predict(table, n)
        decision = policy["decision"]["plan"][str(n)]
        same([sha(p) for p in signature], decision["signature"])
        same(cost, decision["counters"])
        result[key] = signature
    need(
        len(result) == 34
        and {k for k in result if table[k] != result[k]}
        == {("single", 3, 0), ("single", 4, 0)},
        "shape escaped",
    )
    return result


def carries(case, block):
    group = geometry.Group(
        case.e,
        case.low,
        case.first,
        case.second if case.width > 8 else None,
        case.labels,
    )
    return geometry.predict(BOUND, case.n, group, block, case.legacy).values()


def expected(table, case, block):
    need(
        type(block) is int and block in range(16 if case.width > 8 else 8),
        "wrong block",
    )
    head, tail = table[case.label(), case.width, block // 8]
    return head + codes.CARRIES.pack(*carries(case, block)) + tail


def contract(case, block):
    # All fields other than the compact transfer, arithmetic and addresses
    # are derived from the unmodified reader interface.
    result = reference.contract(case, block)
    if path(case) == "fold":
        result.update(
            right=576,
            masked=144 * (4 - case.width),
            payload=81920,
            multiplies=43008,
            fmas=65536,
        )
    result.update(
        zip(reference.legacy.COUNTERS[22:27], carries(case, block), strict=True)
    )
    return result


def _check(page, case, block, data, prior_data):
    kind = page.kind
    changed = kind != prior.path(case)
    if not changed:
        need(data == prior_data, "changed retained execution")
    *values, mask, late = HEADER.unpack_from(data)
    expected_header = contract(case, block)
    actual = dict(zip(reference.legacy.COUNTERS, values, strict=True))
    need(
        not late
        and set(expected_header) == set(actual) - {"visits", "lanes"}
        and all(actual[k] == v for k, v in expected_header.items()),
        "wrong physical counter",
    )
    v = reference.cost(data, len(page.physical))
    count = 0
    bound = page.program
    phases = [0, 0, 0]
    for i, (ins, physical, record) in enumerate(
        zip(
            bound.entries,
            page.physical,
            SITE.iter_unpack(data[HEADER.size :]),
            strict=True,
        )
    ):
        visits, lanes, warps, issued = record
        need(
            visits <= issued <= 8 * visits
            and warps <= issued
            and warps <= lanes <= 32 * warps
            and (not visits or physical >= 0)
            and (not lanes or ins != "Halt"),
            "site escaped",
        )
        if ins == "Dot":
            count += lanes
        stage = 0 if i < bound.begin else 1 if i <= bound.leave + 1 else 2
        if stage == 1 and case.width:
            need(
                (visits, issued) == ((3, 24) if i == bound.leave + 1 else (4, 32)),
                "missing slab",
            )
        if kind == "fold" and i == forecast.EXIT:
            need(
                physical == 2683
                and record == (1, 256 - 64 * case.width, 8 * int(case.width < 4), 8),
                "widened exit was mispredicted",
            )
        phases[stage] += issued
    need(
        sum(phases) == v["issued"] and count == actual["dots"] * 256, "different issue"
    )
    return v | {
        "front": phases[0],
        "loop": phases[1],
        "tail": phases[2],
        "mma": count,
        "fp32_fma": actual["fmas"],
        "outputs": actual["outputs"],
    }, int.from_bytes(mask, "little")


def audit(page, case, record, old, table, parent, hashes):
    kind = path(case)
    original = prior.path(case)
    blocks = 16 if kind == "pair" else 8
    stride = size(page)
    earlier = HEADER.size + ir.VIEW[original] * SITE.size
    need(
        page.kind == kind
        and sha(page.program.code) == hashes[kind]
        and type(record) is type(old) is bytes
        and len(record) == stride * blocks
        and len(old) == earlier * blocks,
        "incompatible images",
    )
    bill, control = Counter(), Counter()
    coverage = 0
    observed = {}
    for i in range(blocks):
        before = old[i * earlier : (i + 1) * earlier]
        after = record[i * stride : (i + 1) * stride]
        need(
            before == prior.expected(parent, case, i)
            and after == expected(table, case, i),
            "counter or address differs from precommitment",
        )
        reference.check_header(case, i, before[: HEADER.size], incumbent=False)
        control.update(reference.cost(before, ir.VIEW[original]))
        summary, mask = _check(page, case, i, after, before)
        bill.update(summary)
        coverage |= mask
        signature = after[: codes.START], after[codes.STOP :]
        key = case.label(), case.width, i // 8
        need(observed.setdefault(key, signature) == signature, "unstable counters")
    diff = {k: bill[k] - n for k, n in control.items()}
    active = case.width in (3, 4) and not case.legacy
    need(
        active == (kind != original)
        and bill["outputs"] == 512 * case.width
        and not diff["global_input"]
        and not diff["global_output"]
        and diff["issued"] == (-41280 if active else 0)
        and diff["shared_write"] == (-73728 if active else 0)
        and diff["shared_read"] == (-524288 if active else 0)
        and all(v <= 0 for v in diff.values()),
        "unpredicted cost",
    )
    if kind == "fold":
        need(
            bill["mma"] == 131072
            and bill["fp32_fma"] == 524288
            and bill["loop"] == 131008
            and bill["issued"] == 145024
            and bill["enabled"] == 141200 - 64 * int(case.width == 4),
            "unexpected compact reduction",
        )
    return (
        {"before": dict(control), "current": dict(bill), "change": diff},
        coverage,
        observed,
    )
