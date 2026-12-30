"""Constrain what Dream may infer from the four-block companion study."""

import json
from pathlib import Path

from ironmule._experience_store import encode

from . import dream_route_companion as cohort
from .dream_match import need

p, c = cohort.p, cohort.c
memory = cohort.recovery.diagnosis.trial.memory
PINS = {
    "pair.md": cohort.RULE,
    "pair-plan.json": "93346c416fffecee51ecb4eff1cbbc0178e5b5f5afa36050965c1cb8fe74b3a9",
    "flash.json": "ce8f2f0c48c2f0f3de482d764078905749ffcd72ae68ba9e9421a2184f66dd07",
    "standard.json": "ce8f2f0c48c2f0f3de482d764078905749ffcd72ae68ba9e9421a2184f66dd07",
    "attention.log": "63598f3bded5d49b471e9b7173d7067e4a78d95a6448610c6fe19ea865c00223",
}


def grade(rows, index):
    series = cohort.CELLS + cohort.CELLS[::-1]
    expected = [
        (seed, step, i, cell)
        for seed in c.data.SEEDS
        for i, cell in enumerate(series)
        for step in (0, 1)
    ]
    need(
        [(r["seed"], r["step"], r["placement"], r["condition"]) for r in rows]
        == expected,
        "counterbalance",
    )
    evidence = []
    for key in [(s, i) for s in c.data.SEEDS for i in range(2)]:
        ordered = [r for r in rows if (r["seed"], r["step"]) == key]
        need(
            all(
                {k: v for k, v in a.items() if k != "placement"}
                == {k: v for k, v in b.items() if k != "placement"}
                for a, b in zip(ordered[:4], ordered[:3:-1], strict=True)
            ),
            "unstable repeated control",
        )
        base, prompt, tokens, both = ordered[:4]
        need(
            base["points"]["logits"]["sha256"] == index[key]["logits"][0]
            and base["ids"] == [layer["ids"][0] for layer in index[key]["layers"]],
            "original not reproduced",
        )
        names = (*cohort.POINTS, "logits")
        for r in ordered:
            for name in names:
                v = r["points"][name]
                need(
                    0 <= v["changed"] <= (248320 if name == "logits" else 2048)
                    and v["max_abs"] >= 0
                    and (v["changed"] == 0)
                    == (v["sha256"] == base["points"][name]["sha256"]),
                    "unbound difference",
                )
        first = next((k for k in names if prompt["points"][k]["changed"]), None)
        evidence.append(
            {
                "seed": key[0],
                "step": key[1],
                "first_observed": first,
                "prompt_matches_joint": prompt["points"] == both["points"],
                "token_only_equal": tokens["points"] == base["points"],
                "all_ranks_equal": all(v["ids"] == base["ids"] for v in ordered),
                "argmax_agrees": all(v["argmax_same"] for v in ordered),
                "max_logit_abs": prompt["points"]["logits"]["max_abs"],
            }
        )
    return evidence


def analyze(folder, index):
    files = {k: c.host.old.prior.artifact(folder / k, v) for k, v in PINS.items()}
    modes = [
        grade(json.loads(files[k + ".json"]), index) for k in ("flash", "standard")
    ]
    pattern = all(
        r["prompt_matches_joint"]
        and r["token_only_equal"]
        and r["first_observed"] == "attn_residual-3"
        for records in modes
        for r in records
    )
    next_probe = None
    if pattern:
        next_probe = {
            "target": "separate_joint_prefill_from_the_first_attention_cache",
            "controls": [
                "same_first_sequence",
                "serial_prefill",
                "joint_prefill",
                "fixed_decode",
            ],
            "max_plans": 1,
            "allow_payment": False,
            "execute": False,
        }
    decision = {
        "observations": modes,
        "same_recorded_values_across_settings": files["flash.json"]
        == files["standard.json"],
        "source": PINS,
        "prompt_associated": pattern,
        "followup": next_probe,
        "quality_measured": False,
        "cpu_prefix_only": True,
        "cause_known": False,
        "cuda_routing_observed": False,
        "timing_eligible": False,
        "service_change": False,
        **p.plan.DENY,
    }
    return decision, files


def remember(store, folder, *, restore=False):
    with p.locked(store) as db:
        parents, fixed, index = cohort.plan(db)
        need(restore or p.plan.record(db, "companion_claim"), "no companion claim")
        result, files = analyze(folder, index)
        need(
            encode(fixed) + b"\n" == files["pair-plan.json"],
            "different companion protocol",
        )
        claim = p.plan.save(db, "companion_claim", fixed["scope"], fixed, parents)
        p.plan.save(
            db,
            "companion_lesson",
            p.scope("route_lesson"),
            result,
            [claim, *parents],
            files,
        )
    return result


def verify(folder, profile):
    _, report, files = memory.analyze(folder, profile)
    rows = json.loads(files["observe.json"])
    diagnosis = cohort.recovery.diagnosis
    for extra in (diagnosis.PINS, cohort.recovery.PINS):
        files.update(
            {k: c.host.old.prior.artifact(folder / k, v) for k, v in extra.items()}
        )
    veto = diagnosis.experiment.score(json.loads(files["timings.json"]), rows)
    need(
        encode(veto) + b"\n" == files["score.json"]
        and not veto["eligible"]
        and diagnosis.select(veto, files["layout.log"].decode()),
        "native veto",
    )
    correction = cohort.recovery.audit(json.loads(files["repacked.json"]), rows)
    index = {(r["seed"], r["step"]): r for r in rows if r["wave"] == "copy2"}
    lesson, extra = analyze(folder, index)
    return {
        "route": report,
        "native": veto,
        "repack": correction,
        "companion": lesson,
    }, {**files, **extra}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("profile", type=Path)
    args = parser.parse_args()
    print(encode(verify(args.folder, args.profile)[0]).decode())
