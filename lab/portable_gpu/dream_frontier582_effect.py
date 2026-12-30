"""Compare the bounded packed offsets and keep all matched outcomes."""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_frontier579_effect as prior
from . import dream_frontier580_cuda as code
from . import dream_packets556_effect as old
from .dream_match import need
from .dream_pairs494_counters import same

inspect = prior.inspect
image = prior.image
panel = prior.panel


def worker_name(tag):
    need(
        type(tag) is str and len(tag) == 6 and tag[0] in "0123",
        "unexpected variant",
    )
    return "sass581" + tag[0] + panel.cert.monitor.name(tag[1:]).removeprefix("sass517")


def bind(a, meta, src, receipt, stream, ptx):
    if not src.startswith("581"):
        return prior.bind(a, meta, src, receipt, stream, ptx)
    step = receipt["step"]
    original = receipt["image"]
    need(
        sha(encode(step)) == receipt["seal"]
        and meta["unit"] == a.key
        and original["unit"] == src[4:]
        and all(meta[k] == original[k] for k in ("bytes", "code", "stack", "frame"))
        and step["tag"] == worker_name(src[3:])
        and type(step["status"]) is int
        and step["status"] == 0
        and step["stderr"] == sha(b"")
        and step["stdout"] == sha(stream)
        and step["children"] == []
        and sha(ptx) == meta["entry"]
        and meta["section"] == image.section(a),
        "incorrect instruction receipt",
    )
    return image.listing(meta, stream)


def interactions(plan, rows, labels, both, neither, passed):
    out = {}
    saves = 0
    early = [0, 0]
    for corner, view in plan["corners"].items():
        keys = [
            str(plan["variants"].index([corner[0], stage])) + corner[1:]
            for stage in range(2)
        ]
        base = neither[view["parent"]]
        combined = both[corner]
        values = [labels[k] for k in keys]
        distances = [code.leads(rows[k]) for k in keys]
        metrics = base["metrics"]
        counts = [value["metrics"] for value in values]
        deltas = [{k: row[k] - v for k, v in metrics.items()} for row in counts]
        residual = {
            k: combined["metrics"][k] + v - sum(t[k] for t in counts)
            for k, v in metrics.items()
        }
        for i, row in enumerate(deltas):
            saves += -6 <= row["pair_sites"] <= -4
            early[i] += distances[i][0] >= plan["baseline"]["pair_lead"]
        out[corner] = {
            "keys": keys,
            "before": base["image"],
            "after": combined["image"],
            "delta": deltas,
            "interaction": residual,
            "distances": distances,
        }
    predicted = [row["keys"][1] for key, row in out.items() if key in plan["forecast"]]
    return out, {
        "near_five": saves,
        "sites_supported": saves >= 24,
        "first_preserved": early,
        "lead_supported": early[1] > early[0],
        "predicted": predicted,
        "focus_supported": any(k in passed for k in predicted),
    }


def summary(data, plan, first, source, details, labels):
    same(code.proposal(*data), plan)
    need(
        sha(encode(first) + b"\n") == code.before.first.origin.mix.PINS[0]
        and sha(encode(source) + b"\n") == code.before.first.origin.mix.PINS[1],
        "changed frontier",
    )
    baseline = source["by_cell"]["0" + old.control.WINNER[1:]]["metrics"]
    initial = data[2]["by_cell"]
    order = [str(i) + arm for i in range(len(plan["variants"])) for arm in plan["arms"]]
    need(
        len(order) == 32 and set(order) == set(details) == set(labels),
        "incomplete offset comparison",
    )
    scores = {}
    reasons = Counter()
    supplementary = Counter()
    passed = []
    controls = {
        r["image"] for corner in (initial, data[7]["by_cell"]) for r in corner.values()
    }
    for tag in order:
        label = labels[tag]
        row = details[tag]
        metrics = panel.measures(row, label)
        need(
            label.action.key == tag[1:]
            and label.code == row["body"]["code"]
            and set(metrics) == set(baseline),
            "mismatched label",
        )
        veto = old.additional(metrics, baseline, first["plan"]["threshold"])
        record = {
            "image": label.code,
            "metrics": metrics,
            "label": label.record(),
            "extra": row["unknown"],
            "additional": veto,
        }
        strict = prior.prior.additional(
            metrics, plan["baseline"], plan["target"]["sites"]
        )
        if label.code in controls:
            strict.append("control")
        scores[tag] = record | {"strict": strict}
        reasons.update(label.veto)
        supplementary.update(veto + strict)
        if not label.veto and not veto and not strict and not row["unknown"]:
            passed.append(tag)
    contrasts_, prediction = interactions(
        plan, details, scores, initial, data[7]["by_cell"], passed
    )
    eligible = sorted(passed, key=lambda key: (prior.prior.rank(scores[key]), key))
    distinct = {}
    for tag in eligible:
        distinct.setdefault(scores[tag]["image"], tag)
    return {
        "by_cell": scores,
        "order": order,
        "veto": dict(reasons),
        "supplement": dict(supplementary),
        "contrasts": contrasts_,
        "predict": prediction,
        "eligible": eligible,
        "unique_passes": list(distinct.values()),
        "winner": eligible[0] if eligible else None,
        "distinct": len({v.code for v in labels.values()}),
        "device": False,
        "grant": False,
        "service": False,
        "g2": False,
        "ttft": None,
    }
