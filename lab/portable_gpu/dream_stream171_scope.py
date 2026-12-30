"""Stop a synthetic reuse observation from becoming a duplicate GGML proposal."""

from ironmule._experience_store import encode, sha

from . import dream_expert110_memory as past
from . import dream_expert110_split as original
from . import dream_stream169 as test
from .dream_match import need

HISTORY = {
    k: past.PINS[k]
    for k in (
        "stock.json",
        "reference.json",
        "split.json",
        "routed.json",
        "assessment.json",
    )
}
ANCHORS = (
    "for (int cur_a = 0; cur_a < n_as; ++cur_a) {",
    "const int64_t cne1 = matrix_row_counts[cur_a];",
    "const int64_t nr1 = cne1;",
    "for (int ir1 = 0; ir1 < nr1; ir1++) {",
    "struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1);",
    "gemv<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(",
    "src0_cur + src0_cur_start * nb01, src1_col, 1, src0_cur_end - src0_cur_start);",
)


def inspect(raw):
    """Run on the private pinned source. Only retain anchor locations and digests."""
    build = original.build
    instrumented = original.inject(raw)
    src = instrumented.decode()
    begin = src.index(build.ENTRY)
    op = src[begin : src.index(build.END, begin)]
    need(all(op.count(a) == 1 for a in ANCHORS), "ambiguous access order")
    offsets = [op.index(a) for a in ANCHORS]
    need(offsets == sorted(offsets), "changed loop nesting")
    return {
        "source": sha(raw),
        "instrumented": sha(instrumented),
        "operator": sha(op.encode()),
        "anchors": sha(encode(ANCHORS)),
        "locations": offsets,
    }


def locality(widths):
    """A run of r visits has r−1 adjacent equal-expert transitions."""
    occupied = sum(f for n, f in widths if n)
    visits = sum(n * f for n, f in widths)
    adjacent = sum((n - 1) * f for n, f in widths if n)
    four = sum(4 * f for n, f in widths if n == 4)
    need(
        occupied and visits - adjacent == occupied and visits >= four,
        "routing mismatch",
    )
    return {
        "occupied": occupied,
        "visits": visits,
        "adjacent": adjacent,
        "potential_extra_adjacent": visits - occupied - adjacent,
        "in_four_visit_runs": four,
        "peak": max(n for n, f in widths if f),
    }


def bridge(raw, binding):
    need({k: sha(raw[k]) for k in HISTORY} == HISTORY, "unbound model excerpt")
    docs = {k[:-5]: past.source.PARSE(raw[k]) for k in HISTORY}
    ident = docs["stock"]["identity"]
    need(
        binding["instrumented"] == docs["split"]["source"]
        and binding["source"] == original.build.PIN
        and binding["anchors"] == sha(encode(ANCHORS))
        and len(binding["locations"]) == len(ANCHORS)
        and binding["locations"] == sorted(set(binding["locations"]))
        and docs["split"]["objects"] == test.old.hook.native.OBJ_HASH
        and ident["native"]["libggml-cpu"] == test.old.hook.native.LIBS["ggml-cpu"]
        and ident["blocks"] == 4
        and ident["gpu"] is False
        and ident["threads"] == 2,
        "foreign path",
    )
    report = past.check.assess(docs)
    need(encode(report) == encode(docs["assessment"]), "historical clock mismatch")
    cases = []
    for record, row in zip(docs["routed"]["records"], report["cases"], strict=True):
        ops = [locality(op["widths"]) for op in record["ops"][:6]]
        combined = locality(row["widths"])
        need(
            all(sum(o[k] for o in ops) == v for k, v in combined.items() if k != "peak")
            and combined["visits"] == row["routed"],
            "histogram mismatch",
        )
        cases.append(
            {
                "case": row["case"],
                "ops": ops,
                "combined": combined,
                "matrix_ns": row["matrix_ns"],
                "excerpt_ns": row["span_ns"],
            }
        )
    return {
        "cases": cases,
        "existing_path": "expert_outer_row_inner",
        "additional_grouping": False,
        "real_speedup": None,
        "transfer": False,
        "adoption": False,
    }
