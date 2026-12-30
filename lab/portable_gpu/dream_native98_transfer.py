"""Post-study scope check. Do not refit, re-score or relax the paired worker gate."""

from . import dream_native98_memory as m
from . import dream_parent_replay as history

LATEST = "c132b32e7b872befaf906cc05dc0605f41f420016be55235a1daca9ec745625f"


def beforehand(block, choice):
    """Count first-token losses already observable at the first changed call."""
    arms = {r["arm"]: r for r in block}
    trial = arms[choice]
    at = next(i for i, event in enumerate(trial["events"]) if event[0] != "A")

    def firsts(r):
        wave = r["wave"]
        return {k: j["worker"][0][0] for k, j in wave["jobs"].items()}

    def earlier(r):
        when = r["wave"]["calls"][at][1]
        return {k for k, t in firsts(r).items() if t <= when}

    keys = earlier(trial)
    times = firsts(trial)
    result = {}
    for k in ("A", "X"):
        ref = arms[k]
        m.need(
            earlier(ref) == keys
            and ref["wave"]["route"] == trial["wave"]["route"]
            and all(step[0] == "A" for step in ref["events"]),
            "incomparable onset",
        )
        baseline = firsts(ref)
        slower = {key for key, v in times.items() if v > baseline[key]}
        result[k] = [len(slower & keys), len(slower - keys)]
    return {
        "arm": choice,
        "first_changed_call": at,
        "visible": len(keys),
        "first_losses_before_after": result,
    }


def transfer(folder):
    _, data, result, _ = m.reconcile(m.read(folder))
    onset = [
        beforehand(block, row["picks"]["dream"])
        for block, row in zip(data["held"], result["score"]["blocks"], strict=True)
    ]
    original = history.load()
    findings = history.replay()
    latest = next(r for r in original if r["observation"] == LATEST)
    m.need(
        latest["watcher"] == "veto" and latest["answers"] == 636,
        "changed parent status",
    )
    counts = {"absent": 0, "wrong_width": 0, "within_width": 0}
    arms = m.review.fit.ARMS
    # The 35B trace stores aggregate grouped-prefill deltas. Only the
    # two-client equal-width cohort lets us infer the exact row count.
    for study in original:
        for record in study["rounds"]:
            for event in record["pairs"]["B"]:
                calls, prompts, n = event["prefill_delta"]
                if [calls, prompts, n] == [0, 0, 0]:
                    counts["absent"] += 1
                else:
                    m.need(
                        (calls, prompts) == (1, 2) and n == 298, "unknown prompt shape"
                    )
                    active = any(m.review.worker.mode_for(k, n) != "A" for k in arms)
                    counts["within_width" if active else "wrong_width"] += 1
    isolated = [
        {
            "observation": row["observation"],
            "order": row["order"],
            "waves": row["ungrouped"],
        }
        for row in findings["cases"]
        if row["localized"]
    ]
    return {
        "source": m.PINS["experiment.json"],
        "posthoc": True,
        "beforehand": onset,
        "history": history.DIGEST,
        "studies": len(original),
        "devices": findings["devices"],
        "counts": counts,
        "localized": isolated,
        "latest": LATEST,
        "mixed_55_then_26_ms": [r["tail_55_26_ttft_ms"] for r in latest["rounds"]],
        "mixed_pair_exposure_known": False,
        "new_gpu_runs": 0,
        "advisory_only": True,
        "causal_proof": False,
        **m.p.plan.DENY,
    }
