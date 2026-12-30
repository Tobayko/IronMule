"""Descriptive decomposition after native replay. Never sum across requests."""

from statistics import median

from . import dream_ready as p

need = p.need


def classify(calls):
    seen = set()
    spans = []
    prev = 0
    for _, a, b, _, keys, _ in calls:
        need(
            prev < a < b and keys and len(set(keys)) == len(keys), "nonserial timeline"
        )
        cold = set(keys) - seen
        phase = (
            "decode" if not cold else "prefill" if len(cold) == len(keys) else "mixed"
        )
        spans.append((a, b, cold, phase))
        seen.update(keys)
        prev = b
    return spans


def breakdown(key, j, c, spans):
    pieces = {}
    windows = (
        ("queue", j["queued"], j["dispatch"]),
        ("transport", j["dispatch"], j["admit"]),
        ("engine", j["admit"], j["first"]),
    )
    own = 0
    for label, start, stop in windows:
        need(start <= stop, "inverted interval")
        detail = dict.fromkeys(("own", "prefill", "decode", "mixed"), 0)
        for a, b, cold, phase in spans:
            if key in cold:
                need(j["admit"] <= a < b <= j["first"], "native outside own stage")
            part = max(0, min(stop, b) - max(start, a))
            if part:
                if key in cold:
                    own += 1
                    detail["own"] += part
                else:
                    detail[phase] += part
        residual = stop - start - sum(detail.values())
        need(residual >= 0, "overlap")
        pieces[label] = {**detail, "outside": residual}
    before = j["queued"] - c["sent"]
    after = c["first"] - j["first"]
    ttft = c["first"] - c["sent"]
    need(
        own == 1
        and min(before, after) >= 0
        and ttft == before + after + sum(sum(d.values()) for d in pieces.values()),
        "unbalanced latency",
    )
    peer = sum(d["prefill"] for d in pieces.values())
    return {
        "ttft": ttft,
        "before": before,
        "after": after,
        "stages": pieces,
        "peer_prefill_share": peer / ttft,
        "own_batch_share": pieces["engine"]["own"] / ttft,
    }


def analyze(data, report):
    need(
        not report["stopped"] and len(data["waves"]) == len(report["reports"]),
        "incomplete native replay",
    )
    rows = []
    for wave, summary in zip(data["waves"], report["reports"], strict=True):
        if not wave["full"] or wave["load"] == "pair":
            continue
        spans = classify(wave["calls"])
        need(
            sum(b - a for a, b, _, _ in spans) == summary["native"]["native_ns"],
            "call partition",
        )
        subset = [
            c["key"] for c in summary["clocks"] if c["late"] or wave["load"] == "all"
        ]
        profiles = {
            k: breakdown(k, wave["jobs"][k], wave["clients"][k], spans) for k in subset
        }
        last = max(profiles, key=lambda k: profiles[k]["ttft"])
        rows.append(
            {
                "load": wave["load"],
                "direction": wave["direction"],
                "arm": wave["arm"],
                "n": len(subset),
                "last": last,
                "critical": profiles[last],
                "median_peer_fraction": median(
                    r["peer_prefill_share"] for r in profiles.values()
                ),
                "median_own_fraction": median(
                    r["own_batch_share"] for r in profiles.values()
                ),
            }
        )
    followers = [row for row in rows if row["load"] == "late" and row["arm"] == "F"]
    need(len(followers) == 2 and all(r["n"] == 9 for r in followers), "follower panel")
    overlap = all(
        r["critical"]["peer_prefill_share"] > 0.5 and r["median_peer_fraction"] > 0.5
        for r in followers
    )
    return {
        "rows": rows,
        "post_hoc": True,
        "overlap_is_causation": False,
        "majority_peer_overlap": overlap,
        "next_question": "earlier_admission_during_prefills"
        if overlap
        else "disambiguate_non_native_wait",
        **p.DENY,
    }
