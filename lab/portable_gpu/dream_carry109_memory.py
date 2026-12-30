"""Reconcile an advisory two-factor CPU diagnostic with the signed parent."""

from ironmule._experience_store import encode, sha

from . import dream_carry109_check as check
from . import dream_head108_phases as split
from . import dream_order104_study as source
from . import dream_wave106_check as profile
from .dream_match import need

prior = split.prior
p = prior.p
PINS = {
    **prior.PINS,
    "lesson108.json": "22bb719d83678c360b8eadfe70d2b38ef0813c15880ba4538f14497b262832dc",
    "phases108.json": "064ec1f8b762053e73cddb4de1b464aba6bfd653440cb2260070480a53847fce",
    "claim109.json": "83121abf8526459d430061c723537bef8225afbeae07153cc3880da79acda2cf",
    "inputs109.json": "70131662799c6f146dd6cdb7865774c1ae20a52a60df82c024fd679deceb2f5e",
    "crossover.md": "f22e59dbe13ece7fa0a7d3758b51cffa6ba25484501033eefe5d9aeed3cea2da",
    "independent109.py": "a8a5f517c7da53253aec588e9138aadeed0b8026907f0e93eac76f43844c5a64",
    "stock109.json": "5d26b638e90023959b1a17c3f5e2edae0022f1958dd5e80719406db6c868a4a4",
    "checked109.json": "6e7b779226620dbb1d0a954d48f157174d345951f4c54c4f2e9125a5f4891e99",
    "exact109.json": "9b6d786cc839cfe7eff560ef45e13c12dd57354ada969633f609b911f00cbfd8",
    "timed109.json": "9cbf90160aa807ecd1f0d4718ff9870d54c02374a8e38233b64a7c0821d2a317",
    "comparison109.json": "42b8169dcbba18c2408dc6e7df3700786fe64ce93486850d3527e5084f1c2215",
    "feedback109.json": "5f2d863ab808480a83f81c6008d941775d67da4aee6035711ea262285a1b3b8f",
}


def read(folder):
    return {k: source.pinned(folder / k, digest) for k, digest in PINS.items()}


def reconcile(files):
    need({k: sha(v) for k, v in files.items()} == PINS, "unbound crossover")
    data = prior.reconcile({k: files[k] for k in prior.PINS})
    data.update(
        {
            k[:-5]: source.PARSE(v)
            for k, v in files.items()
            if k.endswith(".json") and k not in prior.PINS
        }
    )
    claim = data["claim109"]
    need(
        encode(prior.diagnose(data)) == encode(data["lesson108"])
        and encode(split.report(data)) == encode(data["phases108"])
        and claim["source"] == split.PARENT
        and claim["probe"] == data["phases108"]["next"]
        and claim["max_trials"] == 1
        and claim["bins"] == check.BINS,
        "broken diagnostic link",
    )
    for k, h in claim["files"].items():
        need(PINS[k] == h, "unbound input")
    for k, h in claim["scope"].items():
        need(sha((p.ROOT.parent.parent / k).read_bytes()) == h, "changed experiment")
    census = data["inputs109"]
    old = {x["prompt"] for row in data["inputs"] + data["inputs108"] for x in row}
    old.update(
        x["prompt"] for row in data["wide_trace"]["records"] for x in row["prompts"]
    )
    need(
        not old.intersection(x["prompt"] for row in census for x in row),
        "duplicated input",
    )
    for stage in check.BINS:
        check.validate(
            data[stage + "109"],
            stage,
            data["timed108"]["identity"],
            census,
            None if stage == "stock" else data["stock109"],
        )
    rows = check.compare(data["timed109"]["records"])
    need(
        encode(rows) == encode(data["comparison109"])
        and encode(check.inspect(rows)) == encode(data["feedback109"]),
        "changed ablation",
    )
    return data


def exposure(row):
    """Fixed-other-cost ceilings from a different, operator-instrumented panel."""
    calls = row["calls"]
    idx = row["pair"]["ordinal"]
    initial = row["case"][2]
    first = {10: 7, 7: 5, 2: 2}[initial]
    need(
        len(calls) == 24 and first <= idx < 12 and calls[idx][2] == [14, 15],
        "ambiguous panel",
    )
    by_type = {}
    for typ in ("MUL_MAT_ID/q4_K", "MUL_MAT_ID/q5_K"):
        by_type[typ] = [profile.measure(c[4][typ]) for c in calls]
    costs = [a + b for a, b in zip(*by_type.values(), strict=True)]
    need(
        all(
            0 < value <= c[3] and c[1] is (i < 12)
            for i, (value, c) in enumerate(zip(costs, calls, strict=True))
        ),
        "expert double count",
    )
    need(sum(c[3] for c in calls) <= row["wave_ns"], "wave overlap")
    prefix = sum(costs[first : idx + 1])
    targets = [row["requests"][j][0] for j in (13, 15)]
    need(prefix <= min(targets), "impossible TTFT share")
    return {
        "case": row["case"],
        "wave_ns": row["wave_ns"],
        "pair_call_ns": calls[idx][3],
        "pair_by_type_ns": {k: v[idx] for k, v in by_type.items()},
        "pair_share": costs[idx] / calls[idx][3],
        "pair_only_wave_share": costs[idx] / row["wave_ns"],
        "target_ttft_shares": [prefix / t for t in targets],
        "prefill_ns": sum(costs[:12]),
        "decode_ns": sum(costs[12:]),
        "prefill_wave_share": sum(costs[:12]) / row["wave_ns"],
        "all_wave_share": sum(costs) / row["wave_ns"],
    }


def frontier(data):
    cases = [exposure(r) for r in data["wide_trace"]["records"]]
    need(
        len(cases) == 3 and {c["case"][2] for c in cases} == {10, 7, 2}, "missing phase"
    )
    ranks = [max(cs["pair_by_type_ns"], key=cs["pair_by_type_ns"].get) for cs in cases]
    common = (
        ranks[0]
        if len(set(ranks)) == 1
        and all(len(set(cs["pair_by_type_ns"].values())) == 2 for cs in cases)
        else None
    )
    return {
        "source": PINS["wide_trace.json"],
        "evidence": "earlier_CPU_operators_only",
        "panels": cases,
        "leading_expert_in_pair": common,
        "fixed_other_times": True,
        "if_half_prefill_wave_saving": [c["prefill_wave_share"] / 2 for c in cases],
        "next_family": common
        if data["feedback109"]["next"] == "isolate_expert_matrix_cost"
        else None,
        "cause_confirmed": False,
        "service_prediction": None,
        "transfer": None,
    }


def diagnose(data):
    record = data["feedback109"]
    forecast = data["claim109"]["forecast"]
    names = {"10": "earlier", "01": "target", "11": "both"}
    judged = []
    for metric, changes in forecast.items():
        for mask, prediction in changes.items():
            spans = [
                block[names[mask]] for block in record["factors"][metric]["blocks"]
            ]
            correct = sum(
                hi < 0 if prediction == "faster" else lo > 0 for lo, hi in spans
            )
            opposite = sum(
                lo > 0 if prediction == "faster" else hi < 0 for lo, hi in spans
            )
            judged.append(
                {
                    "metric": metric,
                    "mask": mask,
                    "expected": prediction,
                    "matched": correct,
                    "opposite": opposite,
                    "uncertain": len(spans) - correct - opposite,
                    "all": correct == len(spans),
                }
            )
    return {
        "prior": split.PARENT,
        "source": PINS["timed109.json"],
        "identity": sha(encode(data["timed109"]["identity"])),
        "candidate": PINS["candidate.cpp"],
        "hypotheses": judged,
        "exposure": frontier(data),
        "model": data["timed109"]["identity"]["model"],
        "scope": "7+9_CPU_four_blocks",
        "checked_values": sum(
            c[3][3] for r in data["checked109"]["records"] for c in r["calls"] if c[3]
        ),
        "peak_kib": {s: data[s + "109"]["rss_kib"] for s in check.BINS},
        "direction_by_metric": {
            k: x["directions"] for k, x in record["factors"].items()
        },
        "passing_masks": record["clock_pass_masks"],
        "losses": [r["losses"] for r in data["comparison109"]],
        "evidence": "controlled_cpu_observation",
        "cause_confirmed": False,
        "service_gain": None,
        "gpu_effect": None,
        "transfer": None,
        "max_proposals": 1,
        "retire_original_trial": True,
        "usd": 0,
        "advisory_only": True,
        "next": record["next"],
        **p.plan.DENY,
    }


def remember(store, folder):
    blobs = read(folder)
    data = reconcile(blobs)
    summary = diagnose(data)
    scope = p.scope(
        "carry109_check",
        "carry109_memory",
        "carry109_worker",
        "head108_phases",
        "head108_memory",
    )
    with p.locked(store) as db:
        parent = p.plan.record(db, "head108_lesson")
        registration = p.plan.record(db, "carry109_claim")
        need(
            parent
            and sha(encode(parent["payload"])) == split.PARENT
            and registration
            and registration["dependencies"] == [parent["id"]]
            and encode(registration["payload"]) == encode(data["claim109"])
            and registration["scope"] == data["claim109"]["scope"],
            "missing registration",
        )
        tip = registration
        for key in ("carry109_evidence", "carry109_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        deps = [registration["id"], parent["id"]]
        eid = p.plan.save(
            db,
            "carry109_evidence",
            scope,
            {"pins": PINS, "trial_waves": 36, **p.plan.DENY},
            deps,
            {k: v for k, v in blobs.items() if k not in prior.PINS},
        )
        p.plan.save(db, "carry109_lesson", scope, summary, [eid, *deps])
    return summary


def next_probe(store, folder, identity, source_digest):
    need(
        source_digest == PINS["timed109.json"]
        and encode(identity)
        == encode(source.PARSE(read(folder)["timed109.json"])["identity"]),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "family": tip["exposure"]["next_family"],
        "observe": tip["next"],
        "avoid": source_digest,
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": 1,
        **p.plan.DENY,
    }
