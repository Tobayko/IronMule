"""Reconcile the two-worker CPU trace against uninstrumented calls."""

from collections import Counter

from ironmule._experience_store import DIGEST, encode, sha


def need(ok):
    if not ok:
        raise ValueError("unverified split-wave profile")


def measure(node):
    need(len(node) == 9 and all(type(x) is int and x >= 0 for x in node))
    count, wall, common, tail, skew, a, b, _ca, _cb = node
    need(count > 0 and min(a, b) > 0 and max(a, b) <= wall)
    need(0 <= common <= min(a, b) and common + max(tail, skew) <= wall)
    # May have disjoint worker windows. Their union fits in the envelope.
    need(a + b - common <= wall and a + b + tail + skew == 2 * wall)
    return wall


def phases(row, reference):
    for k in ("case", "inputs", "events", "sequences", "prompts"):
        need(encode(row[k]) == encode(reference[k]))
    for k in ("events", "sequences"):
        need(DIGEST.fullmatch(row[k]))
    need(sha(encode(row["prompts"])) == row["inputs"])
    need(len(row["calls"]) == len(reference["calls"]) == 24)
    width, initial = row["case"][1:]
    idx = {10: 7, 7: 6, 2: 5}[initial]
    split = {10: 7, 7: 5, 2: 2}[initial]
    for v in (row, reference):
        need(v["arm"] == "stock" and v["logits"] is None and v["pair"]["workers"] == [])
        need(v["pair"]["ordinal"] == idx and len(v["requests"]) == 16)
        need(0 < v["release_ns"] < v["wave_ns"] and v["pair"]["ns"] > 0)
        prefix = sum(x[3] for x in v["calls"][:split])
        need(
            prefix
            < v["release_ns"]
            < v["wave_ns"] - sum(x[3] for x in v["calls"][split:])
        )
        need(sum(x[3] for x in v["calls"]) < v["wave_ns"])
        need(v["pair"]["ns"] >= v["calls"][idx][3])
        for i, (first, last) in enumerate(v["requests"]):
            if i < initial:
                need(0 < first < v["release_ns"] < last < v["wave_ns"])
            else:
                need(0 < first < last < v["wave_ns"] - v["release_ns"])
    calls = row["calls"]
    need(calls[idx][:3] == [width * 2, True, [14, 15]])
    need(sorted(i for call in calls[:split] for i in call[2]) == list(range(initial)))
    need(
        sorted(i for call in calls[split:12] for i in call[2])
        == list(range(initial, 16))
    )
    need(sum(c[0] for c in calls[:12]) == sum(p["length"] for p in row["prompts"]))
    need(
        [c[2] for c in calls[12:]]
        == [list(range(initial))] + [list(range(16))] * 10 + [list(range(initial, 16))]
    )
    work = {k: Counter() for k in ("early", "target", "other", "decode")}
    clocks = Counter()
    workers = {}
    for i, (current, baseline) in enumerate(
        zip(calls, reference["calls"], strict=True)
    ):
        n, prefill, slots, ns, families = current
        need(
            current[:3] == baseline[:3]
            and type(ns) is int
            and ns > 0
            and baseline[3] > 0
        )
        need(prefill is (i < 12) and families and baseline[4] == {})
        need(n == len(slots) if i >= 12 else n > len(slots))
        key = (
            "early"
            if i < split
            else "target"
            if i == idx
            else "other"
            if i < 12
            else "decode"
        )
        clocks[key] += ns
        cost = 0
        for name, metrics in families.items():
            value = measure(metrics)
            cost += value
            work[key][name] += value
            prior = workers.setdefault(name, [0] * 9)
            workers[name] = [a + b for a, b in zip(prior, metrics, strict=True)]
        need(0 < cost <= ns)
    clocks["outside"] = row["wave_ns"] - sum(clocks.values())
    ranked = sorted(((v[1], k) for k, v in workers.items()), reverse=True)
    total = row["wave_ns"]
    expert = sum(ns for ns, k in ranked if k.startswith("MUL_MAT_ID/"))
    envelopes = sum(ns for ns, k in ranked)
    need(0 < expert < envelopes <= total and clocks["outside"] >= 0)
    return {
        "case": row["case"],
        "wave_ns": total,
        "control_ns": reference["wave_ns"],
        "phases": dict(clocks),
        "families": {k: dict(v) for k, v in work.items()},
        "workers": workers,
        "outside_envelopes": total - envelopes,
        "leader": ranked[0][1] if ranked[0][0] > ranked[1][0] else None,
        "expert_share": expert / total,
    }


def diagnose(trace, stock, inputs, identity, binary, original):
    cases = [[10661, 55, 10], [10667, 55, 7], [10669, 59, 2]]
    for doc, lib in ((trace, binary), (stock, original)):
        need(
            doc["identity"]
            == {**identity, "native": {**identity["native"], "libggml-cpu": lib}}
        )
        need(
            [r["case"] for r in doc["records"]] == cases
            and [r["prompts"] for r in doc["records"]] == inputs
        )
        need(0 < doc["rss_kib"] <= 12 * 1024 * 1024)
    panels = [
        phases(x, y) for x, y in zip(trace["records"], stock["records"], strict=True)
    ]
    first = panels[0]["leader"]
    recurrent = first and all(
        p["leader"] == first
        and all(p["families"][part].get(first, 0) > 0 for part in ("early", "decode"))
        for p in panels
    )
    if recurrent:
        for panel in panels:
            share = panel["workers"][first][1] / panel["wave_ns"]
            panel.update(fixed_other_work_limit=share, twice_as_fast_scenario=share / 2)
    return {
        "panels": panels,
        "isolated_probe": first if recurrent else None,
        "next": "isolate_shared_operator"
        if recurrent
        else "investigate_heterogeneous_profiles",
        "measured_gain": None,
        "cause_confirmed": False,
        "adopt": False,
        "g2": False,
        "gpu_effect": None,
    }
