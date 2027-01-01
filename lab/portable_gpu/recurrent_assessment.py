"""Audit complete two-order CPU records without conferring a service vote."""

from __future__ import annotations

from itertools import chain

from ironmule import performance_metrics as pm
from ironmule._experience_store import encode, sha

from . import recurrent_panel as p

HIGH = p.paired.HIGHER
LOW = (*p.paired.LOWER, "ttft_max_ms", "latency_max_ms")
ORDINARY = ("A", "B", "AA")


def accounting(raw):
    """The sum of native calls and their complement is the full wall interval.

    Include deferred native work in the next call that executes it. Individual
    clients overlap. Never add their request clocks to the worker interval.
    """
    categories = {"prefix": 0, "prefill": 0, "decode": 0}
    for start, end, size, outputs in raw["calls"]:
        family = "prefix" if not outputs else "decode" if size == outputs else "prefill"
        categories[family] += end - start
    rest = raw["elapsed"] - sum(categories.values())
    p.require(rest >= 0, "overlapping work")
    return {**categories, "other": rest}


def wave(raw):
    return {
        "elapsed_s": raw["elapsed"] / 1e9,
        "width": len(raw["rows"]),
        "requests": [{"ttft_ms": (r["first"] - r["arrival"]) / 1e6,
                      "latency_ms": (r["stop"] - r["arrival"]) / 1e6,
                      "completion_tokens": len(r["tokens"]) - int(r["reason"] == "eos"),
                      "correct": r["correct"]} for r in raw["rows"]],
    }


def metrics(observations):
    """Identical request-level metrics and percentile semantics to the service.

    Count visible tokens. Keep native IDs including EOS for exact equivalence.
    The isolated panel does not measure HTTP, energy, private GPU memory or fees.
    """
    waves = [wave(raw) for raw in observations]
    measured = pm.measure(waves)
    reference = p.paired._metrics(waves)
    p.require(all(measured[k] == v for k, v in reference.items()), "metric semantics")
    return {k: v for k, v in measured.items() if v is not None}


def margins(candidate, control):
    """Positive gains always favor the candidate."""
    return {
        **{k: candidate[k] / control[k] - 1 for k in HIGH},
        **{k: 1 - candidate[k] / control[k] for k in LOW},
    }


def identity(record):
    return sha(encode([[r["prompt"], r["key"], r["tokens"], r["reason"]] for r in record["rows"]]))


def comparison(ex):
    arms = [k for k in (*ORDINARY, "C", "D") if k in ex]
    arms_data = {}
    for key in arms:
        raw = ex[key]
        m = metrics([raw])
        arms_data[key] = {
            "metrics": m, "identity": identity(raw),
            "calls": len(raw["calls"]), "input_rows": sum(rows for _, _, rows, _ in raw["calls"]),
            "time_ns": accounting(raw), **raw["verification"],
            **ex.get("resources", {}).get(key, {}),
        }
    identities = {arms_data[k]["identity"] for k in ORDINARY}
    reasons = []
    if len(identities) != 1:
        reasons.append("token-or-stop")
    if any(arms_data[k]["metrics"]["accuracy"] < 1 for k in ORDINARY):
        reasons.append("quality")
    result = {}
    for key in ("A", "AA"):
        result[key] = margins(arms_data["B"]["metrics"], arms_data[key]["metrics"])
        reasons.extend(key + "/" + metric for metric, x in result[key].items() if x < 0)
    if not (arms_data["B"]["proposed"] or arms_data["B"].get("prefix")):
        reasons.append("no-intervention")
    out = {"order": ex["order"], "load": ex["name"], "lead": ex["lead"],
           "lengths": list(map(len, ex["inputs"])), "arms": arms_data,
           "identical": len(identities) == 1, "reject": reasons, "margins": result}
    if "D" in arms:
        # Distinguish a changed cut or workload from a changed cost.
        def regions(k):
            return [[row[t] for t in ("source", "width", "prefix", "prompt")] for row in arms_data[k]["prefix"]]
        p.require(regions("B") == regions("D") and not regions("C"), "ablation boundaries")
        out["ablation"] = {
            "shared_prefix_executed": bool(regions("B")),
            "all_identical": len({arms_data[k]["identity"] for k in arms}) == 1,
            "all_correct": all(arms_data[k]["metrics"]["accuracy"] == 1 for k in arms),
            **{name: margins(arms_data[left]["metrics"], arms_data[right]["metrics"])
               for name, left, right in (("sharing_vs_repeat", "B", "D"), ("sharing_vs_cursor", "B", "C"),
                                        ("cut_vs_cursor", "D", "C"), ("cursor_vs_stock", "C", "A"),
                                        ("cursor_vs_repeat_control", "C", "AA"))},
        }
    return out


def evaluate(examples):
    comparisons = [comparison(x) for x in examples]
    groups = []
    for i in range(2):
        subset = [x for x in examples if x["order"] == i and x["name"].startswith("copy_")]
        p.require(bool(subset), "missing order")
        panel = {k: metrics([x[k] for x in subset]) for k in ORDINARY}
        groups.append({"order": i, "arms": panel, "margins": {k: margins(panel["B"], panel[k])
                                                               for k in ("A", "AA")}})
    arms = list(chain.from_iterable(c["arms"].values() for c in comparisons))
    return {"schema": "hybrid-audit/1", "comparisons": comparisons, "copy": groups,
            "waves": len(arms), "observations": sum(a["metrics"]["requests"] for a in arms),
            "correct": sum(a["metrics"]["correct"] for a in arms),
            "identical": sum(w["identical"] for w in comparisons),
            "all_three_correct": sum("quality" not in w["reject"] for w in comparisons),
            "clean_diagnostics": sum(not w["reject"] for w in comparisons),
            "max_state_bytes": max((a.get("state_bound", 0) for a in arms), default=0) or None,
            "next": "pause", "service_observations": 0, "cause_confirmed": False, **p.DENY}
