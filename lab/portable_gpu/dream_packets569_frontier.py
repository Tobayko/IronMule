"""Replay both matched readers and actively seek a synthetic counterexample."""

from collections import Counter
from dataclasses import asdict

from ironmule import expert_tiles
from ironmule._experience_store import encode, sha
from ironmule.expert_frontier import ZERO, Frontier, Work

from . import dream_address552_residual as solver
from .dream_match import need
from .dream_pairs494_counters import get, same


def learn(widths, recent):
    for i, (row, old) in enumerate(zip(widths, recent, strict=True)):
        need(row["width"] == i and type(row["width"]) is int, "incorrect routing slice")
        b = row["trial"]["summary"]
        a = row["parent"]["summary"]
        delta = Work.from_counts(b, a)
        for k, v in zip(
            ("issued", "enabled", "global_input"), delta.values(), strict=True
        ):
            same(row["difference"]["summary"].get(k, 0), v)
            same(
                old["summary"].get(k, 0),
                (-2048 if 0 < i <= 8 and k != "global_input" else 0),
            )
    return Frontier.fit(
        tuple(
            Work.from_counts(r["trial"]["summary"], r["parent"]["summary"])
            for r in widths
        )
    )


def account(row, rule, h):
    n = expert_tiles.size(h)
    f = rule.project(h)
    need(
        row["map"] == sha(encode(list(h)))
        and row["n"] == n
        and row["groups"] == f.pairs,
        "changed workload",
    )

    def work(part, ref):
        return Work.from_counts(row[part]["x_pg9"], row[part][ref])

    w = work("producer", "x_sg6")
    current = f.with_writer(w)
    recent = Work(-2048, -2048, 0)
    need(
        work("consumer", "x_sg6") == f.reader
        and w.requested == 0
        and work("total", "x_sg6") == current
        and work("producer", "v552") == ZERO
        and work("consumer", "v552")
        == work("total", "v552")
        == ZERO.combine(recent, f.singles),
        "unbalanced producer or consumer",
    )
    return {
        "boundary": asdict(f),
        "signed_producer_delta": asdict(w),
        "signed_total_delta": asdict(current),
        "sites": f.sites(w),
        "writer_ceiling_for_fewer_issues": f.writer_ceiling().issued,
        "writer_margin": f.writer_ceiling().issued - w.issued,
    }


def adverse(rule):
    reports = {}
    for stride in (0, 1, 2, 4, 8):
        result = []
        frequency = Counter()
        for n in range(2, 257):
            ids = bytes(
                (8 * i + j) % 256 if stride and i % stride == 0 else j
                for i in range(n)
                for j in range(8)
            )
            h = expert_tiles.from_ranks(ids)
            f = rule.project(h)
            frequency[
                "issued_"
                + (
                    "up"
                    if f.reader.issued > 0
                    else "down"
                    if f.reader.issued < 0
                    else "same"
                )
            ] += 1
            frequency["no_pair"] += int(not f.pairs)
            frequency["no_single"] += int(not f.singles)
            frequency["tradeoff"] += int(f.reader.issued > 0 and f.reader.requested < 0)
            result.append(dict(n=n, map=sha(encode(list(h))), **asdict(f)))
        reports[str(stride)] = {
            "frequency": dict(frequency),
            "worst": max(result, key=lambda r: r["reader"]["issued"]),
            "cases": len(result),
            "digest": sha(encode(result)),
            "at16": result[14],
        }
    hot = reports["0"]["at16"]
    need(
        hot["singles"] == 0
        and hot["pairs"] == 8
        and hot["reader"]["issued"] > 0
        and hot["reader"]["requested"] < 0,
        "missing negative control",
    )
    return reports


def assess(view, inputs, workloads):
    residual = solver.isolate(view, inputs, workloads)
    rule = learn(view["widths"], view["against552"])
    rows = [
        account(rec, rule, h) for rec, h in zip(view["records"], workloads, strict=True)
    ]
    need(
        len(rows) == 87 and sha(encode(view["records"])) == view["maps"], "lost inputs"
    )
    previous = residual["all"]
    need(
        sum(r["signed_total_delta"]["issued"] for r in rows) == previous["issued"]
        and sum(r["writer_margin"] < -1 for r in rows) == previous["over"],
        "unmatched residual",
    )
    return {
        "calibration": residual,
        "coefficients": asdict(rule),
        "archive": rows,
        "artificial": adverse(rule),
        "gross_margin": min(r["writer_margin"] for r in rows),
        "same_archive": True,
        "synthetic_writer": None,
        "service": False,
        "device": False,
        "g2": False,
        "grant": False,
        "ttft": None,
        "throughput": None,
    }


def replay(raw):
    workloads = [
        tuple(h) for v in get(raw, "maps481") for block in v["blocks"] for h in block
    ]
    result = assess(
        get(raw, "census568"), get(raw, "success511")["responses"], workloads
    )
    same(result, get(raw, "frontier569"))
    return result
