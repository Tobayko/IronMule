"""Lower the selected empty-slot rule to a private producer.

No strings from training data are inserted into the program. The only
inputs are a checked integer from a five-element set and two booleans.
"""

from __future__ import annotations

from ironmule import expert_locality as cache
from ironmule._experience_store import encode, sha

from . import expert_order_cuda as code
from . import expert_order_search as search
from .dream_match import need

PLAN = "a70724d53cb8e2f801710ac8cb5ece514838802071867bd685501bd2a483691e"
OUTCOME = "80f2757125b82d50f0c46bd55dd5912ad3e60eddbef56bb766f4f7646cf2c01e"


def select(groups):
    frozen = search.train({k: groups[k] for k in search.TRAIN})
    need(sha(encode(frozen)) == PLAN, "different local rule or training data")
    return cache.Rule(**frozen["selected"])


def change(source, rule):
    """The last slot is empty iff the seam writes cover the whole interval.

    With two seams, row one trades places with the empty descriptor. A
    separate learned predicate can trade row zero for the one-seam case.
    Swaps cannot cross an expert's allocated interval.
    """
    need(type(rule) is cache.Rule, "unverified rule")
    if rule == cache.Rule(None, False):
        return source
    before = "    int col_low  = nex_prev;"
    prefix = """    const int im_first = fastdiv(nex_prev + tile_width.z - 1, tile_width);
    const int im_count = fastdiv(nex_prev + n_dumped + tile_width.z - 1, tile_width) - im_first;
    const bool im_empty = n_dumped <= im_count * int(tile_width.z);
"""
    terms = []
    if rule.pivot is not None:
        terms.append(f"(im_count == 1 && (((expert + im_first) & 1) != int(expert >= {rule.pivot})))")
    if rule.separate:
        terms.append("(im_count == 2)")
    prefix += "    const bool im_swap = im_empty && (" + " || ".join(terms) + ");\n"
    source = code._once(source, before, prefix + before)
    target = "expert + " + code.SEAM
    items = source.split(f"tile_spec[{target}]")
    need(len(items) == 3, "missing or extra descriptor")
    # Only the last occupied seam moves. The old tail writes once into
    # precisely the vacated slot, including on an odd final column count.
    seam = f"tile_spec[{target} + int(im_swap && col_high == nex_prev + n_dumped)]"
    tail = f"tile_spec[{target} - int(im_swap)]"
    return items[0] + seam + items[1] + tail + items[2]


def cuda(producer, host, rule):
    parent = code.generate(producer, host, code.ADJACENT).decode()
    return change(parent, rule).encode()


def harness(program, rule):
    # The independent oracle enumerates complete, already-sorted intervals.
    # It never infers interval occupancy from the generated index formula.
    source = program.decode()
    a = source.index("static void adjacent(")
    b = source.index("\n}", a)
    source = source[:a] + change(source[a:b], rule) + source[b:]
    check = """    auto expected = a;
    for (size_t i = 0; i < a.size();) {
        size_t end = i + 1;
        while (end < a.size() && a[end].expert == a[i].expert) ++end;
        bool empty_tail = a[end-1].low == a[end-1].high;
        bool move = false;
"""
    if rule.separate:
        check += "        move |= end == i + 3;\n"
    if rule.pivot is not None:
        check += f"        move |= end == i + 2 && (i % 2 != unsigned(a[i].expert >= {rule.pivot}));\n"
    check += """        if (empty_tail && move) std::swap(expected[end-1], expected[end-2]);
        i = end;
    }
    assert(expected == b);
    std::sort(b.begin(), b.end());
    assert(a == b);"""
    return code._once(source, "    assert(a == b);", check).encode()


def cases():
    rows = []
    for n in search.WIDTHS:
        width = 8 if n <= 256 else 16
        for seed in search.SEEDS:
            for family in search.FAMILIES:
                counts = search.synthetic(n, seed, family)
                rows.append(f"{width} " + " ".join(map(str, counts)) + "\n")
    return "".join(rows).encode()
