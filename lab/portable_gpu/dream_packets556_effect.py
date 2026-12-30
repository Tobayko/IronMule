"""Replay each address intervention, including matched failures and aliases."""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_address542_effect as prior
from . import dream_address543_full as control
from . import dream_packets554_cuda as code
from .dream_match import need
from .dream_pairs494_counters import same

panel = prior.panel
gate = prior.gate
image = prior.image


def worker_name(tag):
    need(
        type(tag) is str and len(tag) == 6 and tag[0] in "01234567", "unexpected factor"
    )
    return "sass555" + tag[0] + panel.cert.monitor.name(tag[1:]).removeprefix("sass517")


def bind(a, meta, src, receipt, stream, ptx):
    if not src.startswith("555"):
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


def inspect(a, meta, dec, ptx, refs):
    row, score = prior.inspect(a, meta, dec, ptx, refs)
    offsets = {}
    for path in ("single", "pair"):
        loop = row["body"]["loops"][path]
        # All Y copies are predicated by the lane group. X copies are not.
        copies = [
            words[1]
            for pred, op, words in dec[loop["start"] : loop["end"] + 1]
            if not pred and op == gate.screen.COPY and len(words) == 2
        ]
        need(len(copies) == (8 if path == "single" else 4), "unrecognized copy mask")
        offsets[path] = copies
    return row | {"weights": offsets}, score


def additional(metrics, baseline, targets):
    gap = {
        q: baseline[q + "_sites"] - metrics[q + "_sites"] for q in ("single", "pair")
    }
    veto = []
    if metrics["pressure"] > baseline["pressure"]:
        veto.append("registers")
    for path, saved in gap.items():
        if metrics[path + "_lead"] < baseline[path + "_lead"]:
            veto.append(path + "_distance")
        if saved < 0:
            veto.append(path + "_increase")
    if gap["single"] < targets[0] and min(gap.values()) < targets[1]:
        veto.append("residual")
    return sorted(veto)


def forecasts(records, arms, minimum):
    def metrics(v, k):
        return records[str(v) + k]["metrics"]

    counts = Counter()
    for arm in arms:
        for i in (0, 4):
            ref = metrics(i, arm)
            counts["groups"] += 1
            for key, delta in (("depth", 2), ("depth_and_row", 3)):
                result = metrics(i + delta, arm)
                counts[key] += ref["single_sites"] - result["single_sites"] >= minimum
                counts[key + "_register_drop"] += result["pressure"] < ref["pressure"]
        for i in range(4):
            counts["paired_gap_loss"] += (
                metrics(i + 4, arm)["pair_lead"] < metrics(i, arm)["pair_lead"]
            )
    return dict(counts) | {
        "more": counts["depth_and_row"] > counts["depth"],
        "lower": counts["depth_and_row_register_drop"] > 0,
    }


def summary(original, diagnosis, family, protocol, plan, details, labels):
    same(code.proposal(diagnosis, family, protocol), plan)
    need(
        sha(encode(original) + b"\n") == control.SELECTION
        and original["winner"] == control.WINNER,
        "unrecognized parent",
    )
    baseline = original["by_cell"][control.WINNER]["metrics"]
    order = [i + arm for i in "01234567" for arm in plan["arms"]]
    need(
        len(order) == 64 and set(order) == set(details) == set(labels),
        "incomplete factorial",
    )
    scores = {}
    reasons = Counter()
    supplementary = Counter()
    passed = []
    for tag in order:
        name = tag[1:]
        label = labels[tag]
        row = details[tag]
        metrics = panel.measures(row, label)
        need(
            label.action.key == name
            and label.code == row["body"]["code"]
            and set(metrics) == set(baseline),
            "mismatched label",
        )
        record = {
            "image": label.code,
            "metrics": metrics,
            "label": label.record(),
            "extra": row["unknown"],
        }
        if tag[0] == "0":
            same(record, original["by_cell"]["4" + name])
        veto = additional(metrics, baseline, plan["threshold"])
        scores[tag] = record | {"additional": veto}
        reasons.update(label.veto)
        supplementary.update(veto)
        if tag[0] != "0" and not label.veto and not veto:
            passed.append(tag)
    eligible = sorted(
        passed, key=lambda k: (labels[k].rank[:-1], -min(labels[k].lead), k)
    )
    return {
        "factorial": panel.contrast(scores, plan["arms"]),
        "by_cell": scores,
        "order": order,
        "veto": dict(reasons),
        "supplement": dict(supplementary),
        "predict": forecasts(scores, plan["arms"], plan["threshold"][0]),
        "eligible": eligible,
        "winner": eligible[0] if eligible else None,
        "distinct": len({v.code for v in labels.values()}),
        "device": False,
        "grant": False,
        "service": False,
        "g2": False,
        "ttft": None,
    }
