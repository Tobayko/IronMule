"""Audit aggregate 35B GPU clocks and replay the fitted MoE timing model on a CPU.

Only anonymous durations and marginal counts enter. The model uses the first seed
without the two novel shapes. Neither the held timings nor the forecast errors
are arguments to the fit. No policy change can result from this replay.
"""

from collections import Counter
import json
from pathlib import Path

from ironmule._experience_store import encode, sha
from ironmule.critical_path import amdahl
from ironmule_product import hardware_profile

from . import dream_moe704_grade as grade
from . import dream_moe704_predict as study
from . import dream_performance684 as profile
from .dream_match import need

DATA = Path(__file__).parent / "results" / "rtx-a6000-moe-clock-20261221.json"
DIGEST = "1966688c81c424c29062daff3f11bb8d7ab2b9b632528ca8b36dedf8ad787ac3"
CENSUS = "109eceb17df452cf17d7a26a521fccdd8cd7baa81ddc971de88c66a72a54daf7"
FORECAST = "0a861267547b0f3ab0499cc4c2c8f8aae0a5a2f1b2aeb43e82aace395144e09e"
RESULTS = "9c3c30ff7219c3b6a7a67a7d2c602655e5b8c32308d553931391e17979008576"
DEVICE = sha(encode(["RTX A6000", "20261221", 1]))
CLOCK = sha(encode(["synchronized-markers", "20261221"]))


def _windows(raw):
    need(sha(raw) == DIGEST, "changed aggregate clock archive")
    doc = json.loads(raw)
    need(doc["schema"] == "ironmule.moe-clock/1" and doc["scope"] == "RTX A6000"
         and doc["model"] == "Qwen3.5-35B-A3B Q4_K_M"
         and tuple(doc["columns"]) == (*profile.FIELDS, "longest_uncovered_ns"), "different study")
    rows = []
    order = Counter()
    for wave, i, phase, tokens, logits, totals, families in doc["markers"]:
        seed, case = wave.split("-", 1)
        need(int(seed) in (study.WARM, study.HELD)
             and case in ("copy2", "copy4", "mixed16", "tail2", "7+9", "2+14")
             and i == order[wave] and phase in ("prefill", "decode"), "marker order")
        order[wave] += 1
        counts, work = {}, {}
        for k, (calls, cost, covered, exclusive) in families.items():
            need(calls > 0 and 0 <= exclusive <= covered <= cost, "impossible family")
            counts[k] = calls
            work[k] = dict(work_ns=cost, covered_ns=covered, exclusive_ns=exclusive)
        timing = dict(zip(doc["columns"], totals, strict=True))
        timing["families"] = work
        need(sum(v["work_ns"] for v in work.values()) == timing["work_ns"]
             and 0 <= timing["longest_uncovered_ns"] <= timing["uncovered_ns"]
             and 0 <= timing["parallel_families_ns"] <= timing["concurrent_ns"] <= timing["union_ns"],
             "inconsistent overlap")
        row = dict(index=i, seed=int(seed), wave=wave, tokens=tokens, logits=logits,
                   phase=phase, observations=sha(encode([CLOCK, wave, i])),
                   counts=counts, timing=timing)
        profile.summarize([row])  # Check each wall, union, duplicate and exclusive sum before pooling.
        rows.append(row)
    need(len(order) == 12 and len(rows) == 152 and sha(encode(profile.summarize(rows))) == CENSUS,
         "clock mismatch")
    return rows, doc["routes"], doc["shape"]


def _partition(rows):
    marks, train, held = [], {}, {}
    for row in rows:
        counts = row["counts"]
        if "q4_j8" not in counts:
            need(row["phase"] == "decode" or row["tokens"] == 298 and counts["q4_j16"] == 39,
                 "unaccounted prefill marker")
            continue
        need(row["phase"] == "prefill" and counts["q4_j8"] == 39
             and row["timing"]["duplicate_ns"] == 0, "wrong family or concurrent work")
        m = study.Marker(row["observations"], row["seed"], row["tokens"], row["logits"], DEVICE, CLOCK)
        marks.append(m)
        (train if m.training else held)[m.key] = row["timing"]["families"]["q4_j8"]["exclusive_ns"]
    need(len(train) == 25 and len(held) == 45 and train.keys().isdisjoint(held), "time leakage")
    return tuple(marks), train, held


def _routes(source):
    library, labels = [], [sha(encode(["cpu-graph", i])) for i in range(70)]
    visits = Counter()
    for layer, n, active, tiles in source["layers"]:
        need(0 <= layer < 3 and visits[layer] < len(labels) and n not in study.NOVEL
             and 8 <= active <= min(8 * n, 256) and active <= tiles <= 8 * n, "invalid routing examples")
        library.append((labels[visits[layer]], layer, n, active, tiles))
        visits[layer] += 1
    need(list(visits.values()) == [70] * 3 and all(
        sum(n for _, i, n, _, _ in library if i == layer) == source["tokens"] for layer in visits),
        "incomplete routing training")
    # Only the histogram of the total per-expert counts enters the marginal model.
    # Sorting those counts removes the original expert numbering.
    priors = tuple(study.routes.Marginals(study.qwen.MODEL, study.EXCERPT, i, "prefill",
                   tuple(labels), source["tokens"], tuple(counts), 8)
                   for i, counts in enumerate(source["counts"]))
    return priors, library


def _fit(marks, train, routes, bandwidth):
    priors, library = _routes(routes)
    estimate = study.predict(marks, train, priors, library, bandwidth)
    checked = grade._verify_fit(marks, train, estimate)
    need(sha(encode([checked[m.key] for m in marks])) == FORECAST, "forecast drift")
    return checked, {k: v["features"] for k, v in estimate["shape"].items()}


def _score(marks, predictions, held):
    need(held.keys() == {m.key for m in marks if not m.training}, "unmatched observations")

    def group(part):
        errors = {k: grade._error([predictions[m.key][k] - held[m.key] for m in part])
                  for k in predictions[part[0].key]}
        return dict(actual_ns=sum(held[m.key] for m in part), errors_ns=errors,
                    shapes={str(k): v for k, v in Counter(m.tokens for m in part).items()})

    test = [m for m in marks if m.seed == study.HELD]
    results = dict(held=group(test), novel=group([m for m in test if m.tokens in study.NOVEL]),
                   excluded_first=group([m for m in marks if m.seed == study.WARM and not m.training]))
    results.update({str(q): group([m for m in test if m.tokens == q]) for q in sorted({m.tokens for m in test})})
    need(sha(encode(results)) == RESULTS, "disagreement with the original timing audit")
    return results


def replay():
    rows, routes, shapes = _windows(DATA.read_bytes())
    bandwidth = hardware_profile.bandwidth_gb_s("NVIDIA RTX A6000") * 1_000_000_000
    need(bandwidth == 768_000_000_000, "changed nominal bandwidth")
    marks, train, held = _partition(rows)
    predictions, estimated = _fit(marks, train, routes, int(bandwidth))
    need(encode(estimated) == encode(shapes), "inconsistent aggregate features")
    errors = _score(marks, predictions, held)
    choices = {}
    for phase in ("prefill", "decode"):
        subset = [r for r in rows if r["phase"] == phase]
        proposal = profile.discover([r for r in subset if r["seed"] == study.WARM])
        choices[phase] = profile.evaluate([r for r in subset if r["seed"] == study.HELD], proposal)
    pair = [r for r in rows if r["phase"] == "prefill" and r["tokens"] == 110]
    clock = profile.summarize(pair)
    scenario = amdahl(clock["totals"]["wall_ns"], clock["exclusive_ns"]["q4_j8"])
    capacity = profile.estimate(pair, study.qwen.MODEL, DEVICE, int(bandwidth),
                                sha(encode(["nominal", "RTX A6000", int(bandwidth)])))
    return dict(census=profile.summarize(rows), selection=choices, pair=clock, half_duration=scenario,
                conditional_roofline=capacity, timing_errors=errors, http_gain=None,
                actual_critical_path=None, hardware_maximum=False, **profile.DENY)


if __name__ == "__main__":
    print(json.dumps(replay(), sort_keys=True, indent=2, allow_nan=False))
