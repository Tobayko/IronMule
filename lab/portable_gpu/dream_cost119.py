"""Sensitivity to an operation boundary, using the original V77 GPU marker budget."""

import re
from collections import Counter
from io import BytesIO
from zipfile import ZipFile

from ironmule._experience_store import sha

from . import dream_spacing118 as prior
from .dream_match import need

WIDTHS = {
    26: 6,
    27: 6,
    30: 6,
    31: 8,
    35: 6,
    52: 4,
    55: 8,
    60: 3,
    62: 11,
    110: 12,
    298: 6,
}
CATS = ("q4", "q5", "dense", "fixup", "convert", "other", "uncovered")
SYMBOL = re.compile(
    r"void mul_mat_q(_stream_k_fixup)?<\(ggml_type\)(8|12|13), (\d+), (true|false), \(ggml_prec\)30(, (?:true|false), false)?>\("
)


def tag(symbol):
    name, grid, block = symbol
    if name.startswith(("quantize_q8_1(", "void quantize_mmq_q8_1<")):
        return "convert", None
    if not name.startswith("void mul_mat_q"):
        return "other", None
    m = SYMBOL.match(name)
    need(
        m is not None
        and len(grid) == 3
        and all(type(n) is int and n > 0 for n in grid),
        "unknown kernel",
    )
    fix, dtype, tile, fallback, fusion = m.groups()
    need(bool(fix) == (fusion is None) and block == [32, 4 if fix else 8, 1], "bad MMQ")
    if dtype in ("12", "13"):
        need(not fix and grid[2] == 1, "foreign projection")
        return ("q4" if dtype == "12" else "q5"), None
    need(grid[1:] == ([4, 1] if fix else [1, 1]), "dense geometry")
    return "fixup" if fix else "dense", f"{grid[0]}/{tile}/{fallback}"


def account(batch, symbols):
    width = batch["prompt"]
    need(
        width in WIDTHS and batch["decode"] == 0 and batch["logits"] in (1, 2),
        "unexpected prefill",
    )
    totals = Counter(dict.fromkeys(CATS, 0))
    inner = totals.copy()
    count = Counter()
    shapes = {}
    pending = None
    last = 0
    span = batch["span_ns"]
    for start, length, idx in batch["events"]:
        need(
            all(type(v) is int for v in (start, length, idx))
            and last <= start < start + length <= span
            and 0 <= idx < len(symbols),
            "non-exclusive events",
        )
        kind, config = tag(symbols[idx])
        # Every matching fixup follows its matrix launch directly here.
        if pending is not None:
            need(kind == "fixup" and config == pending, "unmatched fixup")
            pending = None
        elif kind == "fixup":
            raise ValueError("orphaned reduction")
        if kind == "dense":
            pending = config
        if config is not None:
            slot = shapes.setdefault(config, {"count": 0, "dense": 0, "fixup": 0})
            slot[kind] += length
            slot["count"] += int(kind == "dense")
        totals[kind] += length
        totals["uncovered"] += start - last
        if 0 < count["q4"] < 39:
            inner["uncovered"] += start - last
            if kind != "q4":
                inner[kind] += length
        count[kind] += 1
        last = start + length
    totals["uncovered"] += span - last
    need(
        pending is None
        and count["q4"] == count["q5"] == 39
        and count["dense"] == count["fixup"] == 307
        and totals.total() == span
        and 0 < inner.total() < span
        and inner["q5"] > 0,
        "census",
    )
    return {
        "width": width,
        "outputs": batch["logits"],
        "span": span,
        "clocks": dict(totals),
        "interior": dict(inner),
        "events": dict(count),
        "configs": shapes,
    }


def summarize(rows):
    need(rows, "missing width")
    span = sum(r["span"] for r in rows)
    out = {"count": len(rows), "marker_ns": span}
    for key in ("clocks", "interior"):
        total = {k: sum(r[key][k] for r in rows) for k in CATS}
        counts = Counter()
        for row in rows:
            costs = row[key]
            core = costs["dense"]
            full = core + costs["fixup"]
            q5 = costs["q5"]
            counts["dense_above_q5"] += int(core > q5)
            counts["including_fixup_above_q5"] += int(full > q5)
            counts["reversed"] += int(core < q5 < full)
        out[key] = {
            "ns": total,
            **counts,
            "fraction_if_halved": {
                k: total[k] / (2 * span) for k in ("q4", "q5", "dense", "fixup")
            },
        }
    return out


def audit(raw, reference):
    need(sha(raw) == prior.CAPTURE, "unmatched archive")
    rows = []
    check = {(r["seed"], r["wave"], r["ordinal"]): r for r in reference["rows"]}
    skipped = Counter()
    with ZipFile(BytesIO(raw)) as archive:
        for name in sorted(archive.namelist()):
            if name == "scope.json":
                continue
            seed, wave = name[:-5].split("-", 1)
            seed = int(seed)
            data = prior.device.gpu.history._json(archive.read(name))
            for ordinal, batch in enumerate(data["batches"]):
                if batch["decode"] != 0:
                    skipped["decode" if not batch["prompt"] else "mixed"] += 1
                    continue
                row = account(batch, data["symbols"])
                if row["width"] == 110:
                    ref = check.pop((seed, wave, ordinal))
                    for key, source in (
                        ("clocks", "total_ns"),
                        ("interior", "interior_ns"),
                    ):
                        prev = ref[source]
                        expected = {
                            k: v
                            for k, v in prev.items()
                            if k not in prior.DENSE and k != "overlap"
                        }
                        expected["dense"] = sum(prev[k] for k in prior.DENSE)
                        need(row[key] == expected, "primary comparison drift")
                rows.append({"seed": seed, "wave": wave, "ordinal": ordinal, **row})
    need(
        not check
        and len(reference["rows"]) == 12
        and Counter(r["width"] for r in rows) == WIDTHS
        and Counter(r["seed"] for r in rows) == {seed: 38 for seed in prior.SEEDS}
        and skipped.total() == 76,
        "unbalanced replay",
    )

    def partitions(selected):
        return {
            str(w): summarize([r for r in selected if r["width"] == w])
            for w in sorted({r["width"] for r in selected})
        }

    extra = [r for r in rows if r["width"] != 110]
    return {
        "rows": rows,
        "omitted": dict(skipped),
        "widths": partitions(rows),
        "seeds": {
            str(seed): partitions([r for r in rows if r["seed"] == seed])
            for seed in prior.SEEDS
        },
        "other_widths": summarize(extra),
        "all": summarize(rows),
        "source": prior.CAPTURE,
        "sensitivity_only": True,
        "paired_http": False,
        "service_transfer": None,
        "cause_confirmed": False,
        "next": "pause",
        **prior.device.parent.p.plan.DENY,
    }
