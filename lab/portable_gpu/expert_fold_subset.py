"""Generate a fold which deletes references without moving any survivor.

Use the stock seam loop, including its cursor updates. An expert can lose
a reference only when a single wide tile can hold its entire interval.
This preserves the order of every tag with more than one remaining use.
"""

from __future__ import annotations

from . import expert_fold_parity as parity
from .dream_match import need

joint = parity.joint
code = joint.code
ARM = "fold_subset"
WIDTHS = (12, 21, 43, 61, 93, 138, 158, 194, 215, 248)
SEEDS = (97151, 97157, 97159, 97169)
# The CPU oracle edits a complete, unmodified table by address. It
# neither reuses the generated write formula nor assumes tail positions.
_ORACLE = """
        if (fold && arm) {
            assert(grids[1] == grids[0]);
            Checked reference(grids[0]);
            int off = 0;
            for (int e = 0; e < 256; ++e) {
                original(reference, {8}, e, off, counts[e], n);
                off += counts[e];
            }
            std::array<int,256> first, uses{};
            first.fill(-1);
            for (int k = 0; k < grids[0]; ++k) {
                auto tile = reference.table.at(k);
                if (tile.high == tile.low) continue;
                if (!uses[tile.expert]++) first[tile.expert] = k;
            }
            for (int k = 0; k < grids[0]; ++k) {
                auto expected = reference.table.at(k);
                int e = expected.expert;
                if (uses[e] == 2 && expected.low < expected.high) {
                    if (first[e] == k) expected.high = expected.low + counts[e];
                    else expected.low = expected.high;
                }
                assert(expected == target.table.at(k));
            }
        }
"""


def fresh():
    return list(joint.cross.synthetic(lengths=WIDTHS, seeds=SEEDS))


def program(files):
    """Emit the least restrictive nontrivial collapse for the two available widths."""
    original = code.loop(files[code.PRODUCER], code.STOCK)
    narrow, wide = 8, 16
    permitted = [c for c in range(1, 257) if (c + narrow - 1) // narrow > 1 and c <= wide]
    lo, hi = min(permitted), max(permitted)
    need(permitted == list(range(lo, hi + 1)), "noncontiguous collapse rule")
    predicate = f"    const bool im_single = n_dumped >= {lo} && n_dumped <= {hi};\n"
    body = """{expert, im_single && col_low != nex_prev ? col_high : col_low,
               im_single ? nex_prev + n_dumped : col_high, /*padding =*/ 0}"""
    need(original.count(parity._WRITE) == 2, "wrong stock descriptor writers")
    return predicate + original.replace(parity._WRITE, body)


def _specialize(text, files):
    adjacent = code.loop(files[code.PRODUCER], code.ADJACENT)
    return code._once(parity._keep_grid(text), adjacent, program(files))


def source(files, mode, rule):
    need(mode == ARM and rule is None, "foreign subset policy")
    text = _specialize(joint.source(files, "fold_adjacent", None).decode(), files)
    return code._once(text, "args.ntj == 256 + (ne12 + 1) / 2 && im_width == 16",
                      "args.ntj == 256 + ne12 && im_width == 8").encode()


def scalar(files, mode, rule):
    need(mode == ARM and rule is None, "foreign subset harness")
    text = _specialize(joint.scalar(files, "fold_adjacent", None).decode(), files)
    for key, replacement in (
        ("assert(selected == (fold ? 16 : base));", "assert(selected == base);"),
        ("assert(live <= lanes && lanes <= j);", "assert(live <= lanes && lanes <= (fold && arm ? 16 : j));"),
        ("wide += blocks[1] * selected;", "wide += blocks[1] * (fold ? 16 : selected);"),
        ("        auto &out = outputs[arm];", _ORACLE + "        auto &out = outputs[arm];"),
    ):
        text = code._once(text, key, replacement)
    return text.encode()
