"""A different intervention on ten recorded CPU prompt pairs, without refitting."""

from statistics import fmean

from ironmule._experience_store import encode, sha

from . import dream_coupled_boundary as prior
from . import dream_selective_meta as source
from . import training_history

p, need = prior.p, prior.need
PARENT = "69141d4ed969f0a9c0b15fb48c83dbaf80915fb5beac6df192d637c89c67a12d"
PLAN = "96bf914b80cd9dcf68bc806dc14bb5bef29dac8b915f997fdd8e3592dd6fe431"


def endpoint(run, lead, tokens):
    tracks = run["calls"]
    need(
        len(tracks) == len(tokens) == 2
        and lead in (0, 1)
        and encode(run["tokens"]) == encode(tokens)
        and all(len(t) == len(y) >= 2 for t, y in zip(tracks, tokens, strict=True))
        and run["decode_hits"] == 0,
        "response or route drift",
    )
    last = 0
    for step in range(max(map(len, tracks))):
        group = [tracks[i][step] for i in (lead, 1 - lead) if len(tracks[i]) > step]
        need(
            all(
                type(a) is type(b) is int and last < a < b < run["ns"] for a, b in group
            ),
            "step barrier",
        )
        if not step:
            need(group[0][1] < group[1][0], "not serial")
        else:
            need(group[0] == group[-1], "joint decode changed")
        last = group[-1][1]
    return {
        "own_first": tracks[lead][0][1],
        "common": tracks[1 - lead][0][1],
        "end": tracks[lead][-1][1],
        "zero": 0,
    }


def error(first, second):
    delta = first["end"] - second["end"]
    return {
        k: abs(delta - (first[k] - second[k])) for k in ("own_first", "common", "zero")
    }


def cases():
    path = p.ROOT / "results/epyc-selective-20261226.json"
    raw = prior.memory.prior.bounds.inputs._pinned(path, source.PIN)
    data = training_history._json(raw)
    references = {}
    for row, (seed, lead, order) in zip(
        data["reference"]["rows"], source.trial.schedule(True), strict=True
    ):
        (run,) = row["runs"]
        need(
            (row["seed"], row["lead"], row["order"]) == (seed, lead, order)
            and run["arm"] == "R",
            "reference order",
        )
        references[seed, lead] = row["prompts"], run["tokens"]
    result = []
    for row, (seed, lead, order) in zip(
        data["candidate"]["rows"], source.trial.schedule(), strict=True
    ):
        ids, tokens = references[seed, lead]
        need(
            (row["seed"], row["lead"], row["order"]) == (seed, lead, order)
            and "".join(r["arm"] for r in row["runs"]) == order
            and row["prompts"] == ids,
            "enrollment",
        )
        clocks = {r["arm"]: endpoint(r, lead, tokens) for r in row["runs"]}
        arms = {k: [error(clocks[k], clocks[a]) for a in "AX"] for k in "SLB"}
        result.append(
            {
                "seed": seed,
                "lead": lead,
                **arms,
                "placebo": [error(clocks["A"], clocks["X"])],
            }
        )
    need(len(result) == 40 and len(references) == 20, "task count")
    return result


def compare(rows, arm):
    mae = {
        k: fmean(fmean(v[k] for v in r[arm]) for r in rows)
        for k in ("own_first", "common", "zero")
    }
    return {"mae_ns": mae, "better": mae["common"] < min(mae["own_first"], mae["zero"])}


def analyze():
    trials = cases()
    scores = []
    for i in (0, 1):
        group = [row for row in trials if row["lead"] == i]
        need(
            all(
                sum(row["seed"] == s for row in group) == 2 for s in source.trial.SEEDS
            ),
            "missing reversal",
        )
        for arm in ("S", "L", "B", "placebo"):
            omitted = [
                compare([r for r in group if r["seed"] != s], arm)["better"]
                for s in source.trial.SEEDS
            ]
            scores.append(
                {
                    "lead": source.trial.WIDTHS[i],
                    "arm": arm,
                    **compare(group, arm),
                    "omit_successes": sum(omitted),
                }
            )
    success = all(
        v["better"] and v["omit_successes"] == 10
        for v in scores
        if v["arm"] != "placebo"
    )
    return {
        "scores": scores,
        "survives": success,
        "source": source.PIN,
        "retrospective": True,
        "forecast_before_inference": False,
        "causal_proof": False,
        **p.plan.DENY,
    }


def remember(store, folder):
    with p.locked(store) as db:
        prior.memory.parent(db)
        boundary, lesson, proof, claim = [
            p.plan.record(db, "coupled_" + k)
            for k in ("boundary", "lesson", "evidence", "claim")
        ]
        need(
            sha(encode(boundary["payload"])) == PARENT
            and boundary["dependencies"] == [x["id"] for x in (lesson, proof, claim)]
            and sha(encode(lesson["payload"])) == prior.PARENT
            and lesson["payload"]["retire"]
            and sha(db.read_artifact(boundary["id"], "boundary.json"))
            == boundary["payload"]["diagnostic"]
            and encode(prior.memory.plan()) == encode(claim["payload"]),
            "boundary parent",
        )
        plan = prior.memory.prior.bounds.inputs._pinned(
            folder / "transfer-plan.md", PLAN
        )
        report = analyze()
        raw = encode(report) + b"\n"
        payload = {
            "parent": PARENT,
            "diagnostic": sha(raw),
            "matched": report["survives"],
            "scope": "leading_native_pick_conditioned_on_both_returns",
            "selection_prior": None,
            "causal_proof": False,
            "keep_dispatch_checks": lesson["payload"]["keep_dispatch_checks"],
            **p.plan.DENY,
        }
        p.plan.save(
            db,
            "coupled_transfer",
            p.scope("coupled_transfer", "coupled_boundary", "selective_meta"),
            payload,
            [boundary["id"], lesson["id"]],
            {"transfer.json": raw, "transfer-plan.md": plan},
        )
        return report, payload
