"""Translate all verified trials to the bounded Dream replay format."""

from ironmule import native_study as product
from ironmule._experience_store import encode, sha

from . import dream_ledger452_profile as reader
from .dream_match import need

study = reader.study
same = study.same


def _entry(row):
    x = row["clock"]
    n = len(study.CASES[row["case"]])
    intervals = []
    if row["graph"]:
        for call, task in zip(row["calls"], row["graph"], strict=True):
            if call["prefill"]:
                other = task["detail_ns"]["other"].copy()
                intervals.append(
                    {
                        "begin": call["enter"],
                        "end": call["leave"],
                        "slots": call["slots"],
                        "residual": task["families_ns"]["other"],
                        "barriers": other.pop("barriers", 0),
                        "gaps": other.pop("uncovered", 0),
                        "work": other,
                    }
                )
    return {
        "start": row["start"],
        "end": row["end"],
        "wall": x["wall"],
        "first": [x[f"first{j}"] for j in range(n)],
        "finish": [x[f"finish{j}"] for j in range(n)],
        "regions": intervals,
        "observed": bool(intervals),
    }


def transfer(raw, qualification, samples):
    same(qualification, study.load(raw, "qualified451")["qualification"])
    refs = {}
    for i, ids in enumerate(study.PARTS):
        doc = study.tech.unpack(raw[f"wave451-stock-{i}.z"])
        for j, data in zip(ids, doc["panels"], strict=True):
            same(data["case"], j)
            refs[j] = [p["prompt"] for p in data["inputs"]]
    tasks = [
        {
            "split": "discovery" if i in study.DISCOVERY else "heldout",
            "lengths": list(lengths),
            "prompts": refs[i],
            "blocks": [],
        }
        for i, lengths in enumerate(study.CASES)
    ]
    for pos in range(0, len(samples), 6):
        group = samples[pos : pos + 6]
        header = group[0]
        i = header["case"]
        runs = []
        for j, row in enumerate(group):
            same(
                [row[k] for k in ("case", "arm", "cycle", "position")],
                [i, header["arm"], header["cycle"], (pos + j) % 12],
            )
            runs.append(_entry(row))
        tasks[i]["blocks"].append(
            {"cycle": header["cycle"], "arm": header["arm"], "runs": runs}
        )
    need(len(samples) == 384, "missing runs")
    machine = study.tech.unpack(raw["wave451-timed-0.z"])["identity"]
    identity = {
        "hardware": sha(
            encode({k: machine[k] for k in ("cpu", "affinity", "threads", "gpu")})
        ),
        "model": machine["model"],
        "observer": study.BINARY["timed"],
        "parent": study.BINARY["baseline"],
        "stock": study.BINARY["stock"],
        "protocol": study.PLAN,
        "verification": sha(encode(qualification)),
        "observations": sha(encode(samples)),
    }
    body = {
        "schema": product.FORMAT,
        "identity": identity,
        "tasks": tasks,
        "orders": list(product.ORDERS),
        "arms": list(product.ARMS),
    }
    return encode(body) + b"\n"


def compare(payload, selection, report, samples):
    """Two separate aggregations of the controls and held-out exposures must agree."""
    result = product.report(payload, sha(payload))
    same(sorted(result["views"]), ["55+55", "pooled"])
    same(result["identity"]["observations"], sha(encode(samples)))
    same(report["selected"], sha(encode(selection)))
    for label, local in (("pooled", "pooled"), ("55+55", "55_pair")):
        task = result["views"][label]
        before = selection["views"][local]
        after = report["holdout"][local]
        same(task["discovery"], before["ranking"])
        same(task["heldout"], after["ranking"])
        same(task["family"], after["family"])
        same(task["supports_isolation"], after["further_isolation_only"])
        for arm, value in task["evidence"].items():
            same(
                value,
                {
                    "discovery": before["targets"][arm],
                    "heldout": after["observed"][arm],
                    "share_error": after["share_error"][arm],
                },
            )
    pairs = reader.pairs(samples)
    same(sha(encode(pairs)), report["comparisons"])
    for arm, summary in result["observer_wall_change"].items():
        for key, k in (
            ("vs_a", "change_vs_a"),
            ("vs_aa", "change_vs_aa"),
            ("vs_faster_control", "change_vs_best"),
            ("control_spread", "control_spread"),
        ):
            expected = reader._robust(
                [cell[k]["wall"] for cell in pairs if cell["arm"] == arm]
            )
            expected.pop("min")
            same(summary[key], expected)
    need(
        not result["can_launch"]
        and not result["can_promote"]
        and result["measured_speedup"] is None,
        "unexpected decision",
    )
    return result
