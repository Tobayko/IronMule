"""Bind isolated address changes to inspected code and test both counterfactuals."""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_packets559_effect as prior
from . import dream_packets560_cuda as code
from .dream_match import need
from .dream_pairs494_counters import same

inspect = prior.inspect
image = prior.image
panel = prior.panel


def worker_name(tag):
    need(
        type(tag) is str and len(tag) == 6 and tag[0] in "01234567",
        "unexpected variant",
    )
    return "sass561" + tag[0] + panel.cert.monitor.name(tag[1:]).removeprefix("sass517")


def bind(a, meta, src, receipt, stream, ptx):
    if not src.startswith("561"):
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


def contrast(plan, records, previous):
    changes = {}
    outcome = {op: Counter() for op in ("+", "|")}
    for tag, rec in records.items():
        choice = plan["variants"][int(tag[0])]
        before = previous[choice["source"] + tag[1:]]
        need(before["extra"] == {"IADD3.X": 1}, "unmatched carry")
        table = outcome[choice["operator"]]
        table["total"] += 1
        table["clean"] += not rec["extra"]
        table["removed"] += not rec["extra"].get("IADD3.X", 0)
        table["retained"] += not rec["additional"]
        table["passed"] += not rec["label"]["veto"] and not rec["additional"]
        delta = prior.subtract(rec["metrics"], before["metrics"])
        changes[tag] = {
            "delta": delta,
            "parent": before["image"],
            "before": before["extra"],
            "after": rec["extra"],
        }
    return changes, {
        "groups": {k: dict(v) for k, v in outcome.items()},
        "insertion": outcome["|"]["removed"] > outcome["+"]["removed"],
        "combined": any(v["passed"] for v in outcome.values()),
    }


def summary(
    design,
    measurements,
    original,
    trace,
    protocol,
    plan,
    first,
    source,
    details,
    labels,
):
    same(code.proposal(design, measurements, original, trace, protocol), plan)
    need(
        sha(encode(first) + b"\n") == code.mix.PINS[0]
        and sha(encode(source) + b"\n") == code.mix.PINS[1],
        "changed frontier",
    )
    order = [str(i) + arm for i in range(len(plan["variants"])) for arm in plan["arms"]]
    need(
        len(order) == 64 and set(order) == set(details) == set(labels),
        "incomplete carry panel",
    )
    scores = {}
    reasons = Counter()
    supplementary = Counter()
    passed = []
    baseline = source["by_cell"]["0" + prior.prior.control.WINNER[1:]]["metrics"]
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
        veto = prior.prior.additional(metrics, baseline, first["plan"]["threshold"])
        scores[tag] = {
            "image": label.code,
            "metrics": metrics,
            "label": label.record(),
            "extra": row["unknown"],
            "additional": veto,
        }
        reasons.update(label.veto)
        supplementary.update(veto)
        if not label.veto and not veto:
            passed.append(tag)
    contrasts, prediction = contrast(plan, scores, original["by_cell"])
    eligible = sorted(
        passed, key=lambda k: (labels[k].rank[:-1], -min(labels[k].lead), k)
    )
    need(bool(eligible) == prediction["combined"], "wrong viability forecast")
    return {
        "by_cell": scores,
        "changes": contrasts,
        "order": order,
        "veto": dict(reasons),
        "supplement": dict(supplementary),
        "predict": prediction,
        "eligible": eligible,
        "winner": eligible[0] if eligible else None,
        "distinct": len({v.code for v in labels.values()}),
        "device": False,
        "grant": False,
        "service": False,
        "g2": False,
        "ttft": None,
    }
