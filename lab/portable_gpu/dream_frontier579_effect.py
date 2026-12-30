"""Compare the bounded packed offsets and keep all matched outcomes."""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_frontier576_effect as prior
from . import dream_frontier577_cuda as code
from . import dream_packets556_effect as old
from .dream_match import need
from .dream_pairs494_counters import same

inspect = prior.inspect
image = prior.image
panel = prior.panel


def worker_name(tag):
    need(
        type(tag) is str and len(tag) == 6 and tag[0] in "01",
        "unexpected variant",
    )
    return "sass578" + tag[0] + panel.cert.monitor.name(tag[1:]).removeprefix("sass517")


def bind(a, meta, src, receipt, stream, ptx):
    if not src.startswith("578"):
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


def contrasts(plan, scores, initial):
    changes = {}
    counts = Counter()
    for tag, option in scores.items():
        sibling = plan["variants"][int(tag[0])] + tag[1:]
        before = initial[sibling]
        delta = {k: v - before["metrics"][k] for k, v in option["metrics"].items()}
        late = "late_pair" in option["label"]["veto"]
        counts[tag[0]] += late
        counts["depth"] += delta["pair_sites"] <= -4
        changes[tag] = {
            "source": sibling,
            "delta": delta,
            "parent": before["image"],
            "late": late,
        }
    focus = any(
        tag[1:] == "x_pg3"
        and not any(
            (row["extra"], row["additional"], row["strict"], row["label"]["veto"])
        )
        for tag, row in scores.items()
    )
    return changes, {
        "saved_four": counts["depth"],
        "supported": counts["depth"] >= 8,
        "signed_late": counts["0"],
        "unsigned_late": counts["1"],
        "lead_supported": counts["1"] <= counts["0"],
        "focus_supported": focus,
    }


def summary(data, plan, first, source, details, labels):
    same(code.proposal(*data), plan)
    need(
        sha(encode(first) + b"\n") == code.first.origin.mix.PINS[0]
        and sha(encode(source) + b"\n") == code.first.origin.mix.PINS[1],
        "changed frontier",
    )
    baseline = source["by_cell"]["0" + old.control.WINNER[1:]]["metrics"]
    initial = data[2]["by_cell"]
    order = [str(i) + arm for i in range(len(plan["variants"])) for arm in plan["arms"]]
    need(
        len(order) == 16 and set(order) == set(details) == set(labels),
        "incomplete offset comparison",
    )
    scores = {}
    reasons = Counter()
    supplementary = Counter()
    passed = []
    controls = {r["image"] for r in initial.values()}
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
        strict = prior.additional(metrics, plan["baseline"], plan["target"]["sites"])
        if label.code in controls:
            strict.append("control")
        scores[tag] = record | {"strict": strict}
        reasons.update(label.veto)
        supplementary.update(veto + strict)
        if not label.veto and not veto and not strict and not row["unknown"]:
            passed.append(tag)
    contrasts_, prediction = contrasts(plan, scores, initial)
    eligible = sorted(passed, key=lambda key: (prior.rank(scores[key]), key))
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
