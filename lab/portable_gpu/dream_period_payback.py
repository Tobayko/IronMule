"""Cross the paired reader's setup cost with complete request histories.

Rebuild per-width host counts from the synthetic byte trace, then use
only the occupancy and reuse histograms of the frozen operand replay.
Transactions are aligned weight regions counted at each warp instruction.
They model neither cache hits nor elapsed time.
"""

from __future__ import annotations

import json
from collections import Counter

from ironmule import expert_block_period as periodic
from ironmule._experience_store import encode, sha

from . import dream_period680_regions as regions
from . import dream_period725_receipts as journal
from .dream_match import need
from .dream_pairs494_counters import same

panel = journal.pred.panel
form = panel.review.host.FORM
GEOMETRY = "f8c5ca8eaa727c18effe1daf75d89256d7bcbfcc1acb46bc111050f4bfa04679"


def prices(raw):
    """Match both extreme positions of each width without consulting model data."""
    panel.replay(raw)
    doc = json.loads(raw)
    catalog = {}
    for (name, cases), row in zip(panel.fixtures(), doc["batches"], strict=True):
        truths = tuple(panel.oracle.operand(c)[1] if c.width else b"" for c in cases)
        arms = []
        for key in ("control", "reader"):
            trace = panel._trace(doc["threads"][key][name], key, name)
            arms.append(
                panel._recover(trace, row[key], cases, truths, changed=key == "reader")
            )
        for case, before, after in zip(cases, *arms, strict=True):
            if case.legacy:
                continue
            delta = {k: after[k] - v for k, v in before.items()}
            value = (before, delta)
            same(catalog.setdefault(case.width, value), value)
    need(set(catalog) == set(range(17)), "incomplete occupancy prices")
    return catalog


def instructions(counts, catalog):
    """Preserve empty groups, even though they have no numerical output."""
    need(
        type(counts) is list
        and len(counts) == 17
        and all(type(n) is int and 0 <= n <= 512 for n in counts)
        and 0 < sum(counts) <= 512,
        "invalid group histogram",
    )
    totals = [Counter(), Counter()]
    for width, n in enumerate(counts):
        for counter, prices_ in zip(totals, catalog[width], strict=True):
            counter.update({k: n * v for k, v in prices_.items()})
    return {"base": dict(totals[0]), "delta": dict(totals[1])}


def aligned_pairs():
    """Enumerate both plane phases independently, including misalignment controls."""
    old, new = regions.spectrum(periodic.ORIGINAL), regions.spectrum(form)
    need(form in periodic.choices(), "layout not allowed")
    prices_ = {}
    for paired in (False, True):
        for x in range(8):
            for y in range(8):
                table = []
                for item in (old, new):
                    a, b = [item["phases"][int(paired)][i] for i in (x, y)]
                    # The unit prices count two identical planes. The two
                    # actual starting addresses can have different residues.
                    values = [sum(u[m] for u in (*a, *b)) for m in (0, 1)]
                    need(all(q % 2 == 0 for q in values), "fractional plane")
                    table.append(tuple(q // 2 for q in values))
                saved = [u - v for u, v in zip(*table, strict=True)]
                allowed = form.allowed(16 * x) and form.allowed(16 * y)
                need(allowed == (saved == [4096, 1024]), "unsafe phase")
                if allowed:
                    same(prices_.setdefault(paired, table), table)
                else:
                    need(all(s <= 0 for s in saved), "unexpected alignment control")
    return prices_


def _exposure(reuse, units, slots):
    need(type(reuse) is list and 0 < len(reuse) <= slots, "missing reuse histogram")
    touched = verified = last = oracle = profitable = break_even = 0
    for requests, pairs in reuse:
        need(
            type(requests) is type(pairs) is int
            and last < requests <= units
            and 0 < pairs <= slots,
            "invalid reuse count",
        )
        last = requests
        touched += pairs
        verified += pairs * requests
        net = periodic.payback(requests)["net"]
        oracle += pairs * max(0, net)
        profitable += pairs * int(net > 0)
        break_even += pairs * int(net == 0)
    need(verified == units and touched <= slots, "unbalanced exposure")
    return {
        "touched": touched,
        "profitable": profitable,
        "break_even": break_even,
        "hindsight_upper_sectors": oracle,
    }


def traffic(rows, reuse, table, *, slots):
    """Model only aligned weights and ideal full reads and stores for conversion."""
    need(
        type(slots) is int and 0 < slots <= 768 and len(rows) in (3, 111),
        "different conversion scope",
    )
    direct = [0, 0]
    for h in rows:
        direct[0] += sum(h[1:9])
        direct[1] += sum(h[9:])
    pairs = sum(direct)
    exposure = _exposure(reuse, pairs, slots)
    sectors, segments = [
        [
            sum(n * table[bool(i)][arm][unit] for i, n in enumerate(direct))
            for arm in (0, 1)
        ]
        for unit in (0, 1)
    ]
    gross = periodic.payback(pairs)["saved"]
    cold = periodic.payback(0)["conversion"]
    need(
        gross == sectors[0] - sectors[1] == 4 * (segments[0] - segments[1])
        and gross > 0,
        "wrong address accounting",
    )
    return dict(
        **exposure,
        groups=pairs,
        sectors=sectors,
        segments=segments,
        all_net=gross - slots * cold,
        touched_net=gross - exposure["touched"] * cold,
        identical_passes_to_positive=slots * cold // gross + 1,
    )


def project(geometry, catalog, table):
    """Reconstruct counts for each graph before aggregation and conversion."""
    need(sha(encode(geometry)) == GEOMETRY, "changed workload")
    rows = geometry["layers"]
    need(len(rows) == journal.baseline.LAYERS, "incomplete graph set")
    costs = []
    moments = Counter()
    budget = periodic.payback(0)["conversion"] * 768
    first = None
    for i, (call, segment, n, batches, h) in enumerate(rows):
        counters = instructions(h, catalog)
        need(
            sum(j * v for j, v in enumerate(h)) == n * 8
            and counters["base"]["outputs"] == n * 4096,
            "missing expert assignments",
        )
        costs.append(counters)
        # The historical geometry counts two paths. This observer additionally
        # separates widths 1..4. Each path is batched independently.
        single = h[0] + sum(h[5:9])
        folded, paired = sum(h[1:5]), sum(h[9:])
        need(
            batches == (single + folded + 11) // 12 + (paired + 11) // 12,
            "wrong two-path batch count",
        )
        jobs = sum((u + 11) // 12 for u in (single, folded, paired))
        moments.update(
            {
                "jobs": jobs,
                "two_path_batches": batches,
                "groups": sum(h),
                "words": 8192 * n,
                "empty": h[0],
                "blocks": (sum(h) + sum(h[9:])) * 8,
            }
        )
        if i % 3 == 2:
            need(
                all(r[:3] == [call, segment, n] for r in rows[i - 2 : i + 1]),
                "unmatched graphs",
            )
            if first is None and (moments["groups"] - moments["empty"]) * 4096 > budget:
                first = {"graph_count": i // 3 + 1, "request_sets": call + 1}
    batch = journal.baseline
    same(
        [moments[k] for k in ("jobs", "groups", "words", "blocks")],
        [batch.TRIALS, batch.GROUPS, batch.witness.WORDS, batch.WAVES],
    )
    totals = {"counts": dict(moments), "first_positive_full_conversion": first}
    for name, count, which in (("pair55", 3, "first"), ("panel", 111, "reuse")):
        weight = traffic(
            [r[-1] for r in rows[:count]], geometry[which], table, slots=768
        )
        sums = {}
        for arm in ("base", "delta"):
            counter = Counter()
            for item in costs[:count]:
                counter.update(item[arm])
            sums[arm] = dict(counter)
        totals[name] = dict(**sums, weights=weight)
    return costs, totals
