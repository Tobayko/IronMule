"""Give each fused expert a single lane in the even/odd traversal.

An expert owns ceil(end/8)-ceil(start/8) slots plus a tail. This is
at least floor(count/8)+1 >= 2*ceil(count/16)-1. Consecutive live
slots can therefore be separated by one idle position even for a
completely full routing table. The other tested issue orders are
assumptions, not a model of the hardware scheduler.
"""

from __future__ import annotations

from collections import Counter

from ironmule import expert_locality as cache
from ironmule import expert_tiles
from ironmule._experience_store import encode, sha

from . import expert_fold_placement as joint
from .dream_match import need

ARM = "fold_parity"
WIDTHS = (10, 13, 30, 59, 91, 123, 157, 176, 214, 254)
SEEDS = (96821, 96851, 96857, 96893)
EXTRA = (3, 4, 8)
code = joint.code
_WRITE = "{expert, col_low, col_high, /*padding =*/ 0}"
_PAIRED = """{expert, ((col_low - nex_prev) & 8) ? col_high : col_low,
               ((col_low - nex_prev) & 8) ? col_high : min(col_low + 16, nex_prev + n_dumped),
               /*padding =*/ 0}"""
_ORACLE = """
        if (fold && arm) {
            assert(grids[1] == grids[0]);
            Checked compact((m + 15) / 16 + 256);
            int off = 0;
            for (int e = 0; e < 256; ++e) {
                original(compact, {16}, e, off, counts[e], n);
                off += counts[e];
            }
            std::vector<Tile> expected, got;
            for (auto tile: compact.table) if (tile.high > tile.low) expected.push_back(tile);
            std::sort(expected.begin(), expected.end());
            int prev = -1, last = -1;
            for (int k = 0; k < grids[1]; ++k) {
                auto tile = target.table.at(k);
                if (tile.low == tile.high) continue;
                if (tile.expert == prev) assert(k == last + 2);
                last = k;
                prev = tile.expert;
                got.push_back(tile);
            }
            assert(expected == got);
        }
"""


def fresh():
    return list(joint.cross.synthetic(lengths=WIDTHS, seeds=SEEDS))


def _merge(text):
    need(text.count(_WRITE) == 2, "wrong writer count")
    return text.replace(_WRITE, _PAIRED)


def _keep_grid(text):
    return code._once(text, "return fold ? 16 : j;", "(void)fold; return j;")


def source(files, mode, rule):
    need(mode == ARM and rule is None, "parity takes no trained rule")
    text = joint.source(files, "fold_adjacent", None).decode()
    text = _merge(_keep_grid(text))
    text = code._once(text, "args.ntj == 256 + (ne12 + 1) / 2 && im_width == 16",
                      "args.ntj == 256 + ne12 && im_width == 8")
    return text.encode()


def scalar(files, mode, rule):
    need(mode == ARM and rule is None, "parity harness")
    text = _keep_grid(joint.scalar(files, "fold_adjacent", None).decode())
    offset = text.index("static void packed(")
    text = text[:offset] + _merge(text[offset:])
    for key, replacement in (
        ("assert(selected == (fold ? 16 : base));", "assert(selected == base);"),
        ("assert(live <= lanes && lanes <= j);", "assert(live <= lanes && lanes <= (fold && arm ? 16 : j));"),
        ("wide += blocks[1] * selected;", "wide += blocks[1] * (fold ? 16 : selected);"),
        ("        auto &out = outputs[arm];", _ORACLE + "        auto &out = outputs[arm];"),
    ):
        text = code._once(text, key, replacement)
    return text.encode()


def layout(row):
    """Independent model: fill alternate slots by count, without the CUDA formula."""
    n = expert_tiles.size(row)
    width = 8 if n <= 256 else 16
    stock = joint.cross.costs.tiled(row, width)[0]
    if n < 9 or n > 256:
        return stock, stock
    table = cache.slots(row, 8)
    sizes = Counter(e for e, _, _ in table)
    labels = []
    for expert, count in enumerate(row):
        starts = (count + 15) // 16
        length = sizes[expert]
        need(length >= 2 * starts - 1, "not enough vacant slots")
        labels.extend(expert if k % 2 == 0 and k < 2 * starts else None for k in range(length))
    compact = joint.cross.costs.tiled(row, 16)[0]
    need(len(labels) == len(stock) and Counter(x for x in labels if x is not None)
         == Counter(x for x in compact if x is not None), "nonmatching compact histogram")
    return stock, tuple(labels)


def losses(row):
    stock, alternative = layout(row)
    modes = (*cache.SCHEDULES, *EXTRA)
    out = {}
    for mode in modes:
        def issue(labels):
            if mode in EXTRA:
                labels = tuple(t for q in range(mode) for t in labels[q::mode])
                return cache.sequence(labels, "linear")
            return cache.sequence(labels, mode)
        a, b = issue(stock), issue(alternative)
        need(set(a) == set(b) and len(b) <= len(a), "weight inventory")
        values = []
        for cap in cache.CAPACITIES:
            before, after = cache.misses(a, cap), cache.misses(b, cap)
            if mode not in EXTRA and stock != alternative:
                bound = len(b) if mode == "row_first" and cap < cache.ROWS else len(set(b))
                need(after == bound and after <= before, "inconsistent LRU bound")
            values.append(after - before)
        out[str(mode)] = values
    return out


def evaluate(rows):
    results = {}
    for group, row in rows:
        mode_data = results.setdefault(group, {})
        for mode, deltas in losses(row).items():
            counts = mode_data.setdefault(mode, Counter())
            counts["worse"] += sum(d > 0 for d in deltas)
            counts["better"] += sum(d < 0 for d in deltas)
            counts["ties"] += deltas.count(0)
            counts["saved"] -= sum(deltas)
    summary = {}
    for mode in (*cache.SCHEDULES, *EXTRA):
        key = str(mode)
        summary[key] = {k: sum(x[key][k] for x in results.values()) for k in ("worse", "better", "ties", "saved")}
        need(sum(summary[key][k] for k in ("worse", "better", "ties")) == len(rows) * len(cache.CAPACITIES),
             "incomplete parity scenarios")
    return {"maps": len(rows), "inputs": sha(encode(rows)), "by_group": results, "summary": summary}


def report():
    return {
        "captured": evaluate(joint.base.samples()),
        "stress": evaluate(list(joint.cross.synthetic())), "extra": evaluate(fresh()),
        "post_hoc": True, **joint.base.maps.study.DENY,
    }
