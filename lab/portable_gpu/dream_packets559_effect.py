"""Bind cut addresses to inspected code and test both counterfactuals."""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_packets556_effect as prior
from . import dream_packets557_cuda as code
from .dream_match import need
from .dream_pairs494_counters import same

inspect = prior.inspect
image = prior.image
panel = prior.panel


def worker_name(tag):
    need(
        type(tag) is str and len(tag) == 6 and tag[0] in "0123456789",
        "unexpected variant",
    )
    return "sass558" + tag[0] + panel.cert.monitor.name(tag[1:]).removeprefix("sass517")


def bind(a, meta, src, receipt, stream, ptx):
    if not src.startswith("558"):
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


def features(metrics, record):
    steps = record["schedule"]["single"]["steps"]
    need(
        len(steps) == 2
        and metrics["single_lead"] == min(s["delta"] for s in steps)
        and all(s["delta"] == s["wait"] - s["header"] for s in steps),
        "incomplete header observation",
    )
    return metrics | {
        "first": steps[0]["delta"],
        "second": steps[1]["delta"],
        "prior": int(steps[1]["header"] < steps[1]["commit"]),
    }


def subtract(a, b):
    need(set(a) == set(b), "unmatched metrics")
    return {k: x - b[k] for k, x in a.items()}


def interactions(plan, records, details, old, measurements):
    results = {}
    outcomes = Counter()
    for arm in plan["arms"]:
        book = {}
        for slot, h in enumerate(plan["variants"]):
            k = str(slot) + arm
            book[tuple(h)] = features(records[k]["metrics"], details[k])
        for i, h in zip(("0", "2"), plan["prior"], strict=True):
            k = i + arm
            book[tuple(h)] = features(old[k]["metrics"], measurements[k])
        need(len(book) == 12, "incomplete link design")
        base = book[False, 15]
        full = book[False, 0]
        effects = {}
        outcomes["header_helps"] += book[True, 0]["second"] > full["second"]
        for mask in (0, 1, 2, 4, 8, 15):
            pure = book[False, mask]
            combined = book[True, mask]
            header = subtract(combined, pure)
            difference = subtract(pure, full)
            interaction = subtract(header, subtract(book[True, 0], full))
            effects[str(mask)] = {
                "header": header,
                "link": difference,
                "interaction": interaction,
            }
            if mask in (0, 15):
                continue
            for key, trial in (("plain", pure), ("packed", combined)):
                shortened = (
                    base["single_sites"] - trial["single_sites"] >= plan["threshold"]
                )
                retained = trial["single_lead"] >= 25
                outcomes[key + "_works"] += shortened and retained
                outcomes[key + "_gap"] += retained
                outcomes[key + "_shorter"] += shortened
        results[arm] = effects
    return results, dict(outcomes) | {
        "ablation": outcomes["plain_works"] > 0,
        "header": 2 * outcomes["header_helps"] > len(plan["arms"]),
    }


def summary(design, original, measurements, protocol, plan, details, labels):
    same(code.proposal(design, original, measurements, protocol), plan)
    order = [str(i) + arm for i in range(len(plan["variants"])) for arm in plan["arms"]]
    need(
        len(order) == 80 and set(order) == set(details) == set(labels),
        "incomplete ablation",
    )
    scores = {}
    reasons = Counter()
    supplementary = Counter()
    passed = []
    old = original["by_cell"]
    baseline = old["0" + prior.control.WINNER[1:]]["metrics"]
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
        veto = prior.additional(metrics, baseline, design["plan"]["threshold"])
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
    contrasts, prediction = interactions(plan, scores, details, old, measurements)
    eligible = sorted(
        passed, key=lambda k: (labels[k].rank[:-1], -min(labels[k].lead), k)
    )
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
