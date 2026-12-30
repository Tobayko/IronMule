"""Compare the bounded packed offsets and keep all matched outcomes."""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_frontier574_cuda as code
from . import dream_packets556_effect as old
from . import dream_packets562_effect as prior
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
    return "sass575" + tag[0] + panel.cert.monitor.name(tag[1:]).removeprefix("sass517")


def bind(a, meta, src, receipt, stream, ptx):
    if not src.startswith("575"):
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


def additional(metrics, base, count):
    fields = ("pressure", "single_sites", "pair_sites", "single_lead", "pair_lead")
    need(
        type(count) is int
        and count > 0
        and all(type(row[k]) is int for k in fields for row in (metrics, base)),
        "nonintegral gate",
    )
    veto = []
    for field in fields:
        margin = count if field == "pair_sites" else 0
        if field.endswith("_lead"):
            reject = metrics[field] < base[field]
        else:
            reject = metrics[field] + margin > base[field]
        if reject:
            veto.append(field)
    return sorted(veto)


def contrasts(plan, scores):
    arms = plan["arms"]
    target = plan["target"]["sites"]
    lead = plan["baseline"]["pair_lead"]
    outcomes = []

    def record(group, arm):
        return scores[str(group) + arm]

    def match(i, j, name):
        changes = {}
        for arm in arms:
            control = record(i, arm)
            option = record(j, arm)
            delta = {k: v - control["metrics"][k] for k, v in option["metrics"].items()}
            changes[arm] = {
                "same": option["image"] == control["image"],
                "delta": delta,
                "gain": -delta["pair_sites"] >= target,
                "recovers": option["metrics"]["pair_lead"]
                >= lead
                > control["metrics"]["pair_lead"],
                "loses": control["metrics"]["pair_lead"]
                >= lead
                > option["metrics"]["pair_lead"],
            }
        outcomes.append(
            {
                "treatment": name,
                "from": i,
                "to": j,
                "changes": changes,
                "counts": {
                    k: sum(v[k] for v in changes.values())
                    for k in ("gain", "same", "recovers", "loses")
                },
            }
        )

    for j in range(1, 8):
        match(0, j, "depth")
    for j in range(1, 4):
        match(j, j + 3, "unsigned")
    for j in (1, 4):
        match(j, j + 2, "pack")
    match(6, 7, "lane")
    one = outcomes[0]["counts"]["gain"]
    distance = sum(
        row["counts"]["recovers"] - row["counts"]["loses"]
        for row in outcomes
        if row["treatment"] == "pack"
    )
    return outcomes, {
        "signed_one_saved_target": one,
        "signed_supported": one >= 4,
        "pack_distance_recoveries_net": distance,
        "pack_supported": distance > 0,
        "lane": outcomes[-1]["counts"],
    }


def rank(row):
    m = row["metrics"]
    return (
        m["pair_sites"],
        m["single_sites"],
        m["pressure"],
        -min(m["pair_lead"] - 20, m["single_lead"] - 25),
    )


def summary(data, plan, first, source, details, labels):
    same(code.proposal(*data), plan)
    need(
        sha(encode(first) + b"\n") == code.origin.mix.PINS[0]
        and sha(encode(source) + b"\n") == code.origin.mix.PINS[1],
        "changed frontier",
    )
    baseline = source["by_cell"]["0" + old.control.WINNER[1:]]["metrics"]
    initial = data[1]["by_cell"]
    order = [str(i) + arm for i in range(len(plan["variants"])) for arm in plan["arms"]]
    need(
        len(order) == 64 and set(order) == set(details) == set(labels),
        "incomplete offset comparison",
    )
    scores = {}
    reasons = Counter()
    supplementary = Counter()
    passed = []
    controls = {initial[k]["image"] for k in order[:8]}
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
        if tag[0] == "0":
            same(record, initial[tag])
        strict = additional(metrics, plan["baseline"], plan["target"]["sites"])
        if label.code in controls:
            strict.append("control")
        scores[tag] = record | {"strict": strict}
        reasons.update(label.veto)
        supplementary.update(veto + strict)
        if not label.veto and not veto and not strict and not row["unknown"]:
            passed.append(tag)
    contrasts_, prediction = contrasts(plan, scores)
    eligible = sorted(passed, key=lambda key: (rank(scores[key]), key))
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
