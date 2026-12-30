"""Audit index folding and compare opcode changes against the matched arm."""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_address536_effect as panel
from . import dream_address539_effect as earlier
from . import dream_address540_cuda as generation
from .dream_match import need
from .dream_pairs494_counters import same

gate = panel.gate
image = panel.cert.image


def worker_name(tag):
    need(len(tag) == 6 and tag[0] in "012345", "unexpected payload tag")
    return "sass541" + tag[0] + panel.cert.monitor.name(tag[1:]).removeprefix("sass517")


def bind(a, meta, src, receipt, stream, ptx):
    if not src.startswith("541"):
        return earlier.bind(a, meta, src, receipt, stream, ptx)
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
        "incorrect matched receipt",
    )
    return image.listing(meta, stream)


def inspect(a, meta, dec, ptx, refs):
    row, score = panel.inspect(a, meta, dec, ptx, refs)
    before = refs["ec"]["body"]["all_ops"]
    extra = set(row["body"]["all_ops"]) - set(before) - {gate.HIGH}
    row["unknown"] = {k: row["body"]["all_ops"][k] for k in sorted(extra)}
    body = row["body"]["loops"]["pair"]
    reads = [
        words
        for _, op, words in dec[body["start"] : body["end"] + 1]
        if op == gate.screen.COPY and len(words) == 2
    ]
    row["payload"] = [words[1] for words in reads]
    need(bool(extra) == ("opcode" in score.veto), "opcode accounting")
    return row, score


def summary(original, challenge, plan, details, labels):
    same(generation.proposal(original, challenge), plan)
    order = [str(j) + k for j in range(len(plan["hypotheses"])) for k in plan["arms"]]
    need(
        len(order) == 48 and set(order) == set(details) == set(labels), "partial panel"
    )
    records = {}
    frequencies = Counter()
    changed = {}
    for tag in order:
        label = labels[tag]
        row = details[tag]
        old = original["by_cell"][plan["parent"] + tag[1:]]
        metrics = panel.measures(row, label)
        need(
            label.action.key == tag[1:]
            and row["body"]["code"] == label.code
            and set(old["metrics"]) == set(metrics),
            "different treatment",
        )
        frequencies.update(label.veto)
        changed[tag] = {
            "removed": sorted(set(old["label"]["veto"]) - set(label.veto)),
            "added": sorted(set(label.veto) - set(old["label"]["veto"])),
            "delta": {k: v - old["metrics"][k] for k, v in metrics.items()},
            "reference": old["image"],
        }
        records[tag] = {
            "image": label.code,
            "metrics": metrics,
            "label": label.record(),
            "extra": row["unknown"],
        }
    # Matched changes in each layout separately. No averaging of
    # instruction aliases or comparisons across different parent arms.
    evidence = {}
    for i, op in enumerate(("+", "|")):
        stats = Counter()
        interactions = {}
        for name in plan["arms"]:
            cells = [str(i * 3 + j) + name for j in range(3)]
            before = original["by_cell"][plan["parent"] + name]
            for j, key in enumerate(cells, 1):
                cell = records[key]
                stats[f"no_carry_{j}"] += "IADD3.X" not in cell["extra"]
                stats[f"gap_ok_{j}"] += cell["label"]["lead"][1] >= 0
                stats[f"survived_{j}"] += not cell["label"]["veto"]
            partial, header, both = (records[k]["metrics"] for k in cells)
            interactions[name] = {
                k: both[k] - partial[k] - header[k] + before["metrics"][k] for k in both
            }
        evidence[op] = {"stats": dict(stats), "interactions": interactions}
    eligible = sorted(
        (k for k in order if not labels[k].veto),
        key=lambda k: (labels[k].rank[:-1], -min(labels[k].lead), k),
    )
    winner = eligible[0] if eligible else None
    return {
        "factorial": evidence,
        "by_cell": records,
        "veto": dict(frequencies),
        "changes": changed,
        "order": order,
        "eligible": eligible,
        "winner": winner,
        "distinct": len({v.code for v in labels.values()}),
        "device": False,
        "service": False,
        "grant": False,
        "g2": False,
        "ttft": None,
    }
