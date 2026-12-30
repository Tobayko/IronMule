"""Reproduce the matched admissions without inference or a live provider."""

import json

from ironmule._experience_store import encode, sha

from . import dream_match_review as review

plan, p, need, collect = review.plan, review.p, review.need, review.collect
PIN = "34fd1ed01df36f75e93a1d710d6f55923152a0c77452a38800183b0e54de0507"


def read():
    raw = (p.ROOT / "results/epyc-match-20261226.json").read_bytes()
    need(sha(raw) == PIN, "changed matched worker capture")
    value = json.loads(raw)
    need(encode(value) + b"\n" == raw, "noncanonical data")
    return value


def design():
    report = plan.prior.study.replay()
    raw = plan.prior.study.read("http")
    lesson = plan.prior.analyze(report, raw)
    from . import epyc_parent

    fixed = {**plan.proposal(lesson, report, raw["waves"]), "scope": collect.scope()}
    if read()["plan"] != sha(encode(fixed)):
        fixed["scope"] = epyc_parent.scope(fixed["scope"])
    need(read()["plan"] == sha(encode(fixed)), "changed matched design")
    return fixed


def assess(data, fixed):
    raw = plan.prior.study.read("http")
    serial = plan.prior.study.read("serial")
    inputs = plan.prior.study.read("inputs")
    waves = data["waves"]
    need(
        data["plan"] == sha(encode(fixed))
        and data["cpu"] == serial["cpu"]
        and len(waves) == fixed["max_waves"] == 42
        and len(fixed["cells"]) == 14,
        "changed scope or partial trial",
    )
    panels = []
    for i, cell in enumerate(fixed["cells"]):
        tasks = p.tasks(cell["seed"], cell["case"])
        ids = {t.key: inputs[p.identity(t)] for t in tasks}
        old = plan.source(cell, raw["waves"])
        block = waves[i * 3 : i * 3 + 3]
        metrics = {
            arm: review.examine(w, cell, arm, old, tasks, ids, serial["rows"])
            for arm, w in zip(cell["order"], block, strict=True)
        }
        against = {k: review.compare(metrics["B"], metrics[k]) for k in "AX"}
        panels.append({**cell, "metrics": metrics, "against": against})
    families = {
        kind: review.summarize([r for r in panels if r["type"] == kind])
        for kind in ("invert", "split")
    }
    return {
        "panels": panels,
        "evidence": {
            "waves": len(waves),
            "answers": 2 * len(waves),
            "tokens_with_eos": sum(
                len(j["tokens"]) for w in waves for j in w["jobs"].values()
            ),
            "native_calls": sum(len(w["calls"]) for w in waves),
            "sha256": PIN,
            "plan": data["plan"],
        },
        "decision": {
            "families": families,
            "retire": [k for k, v in families.items() if not v["all_cells"]],
            "scope": "epyc.0_8b.fixed_admission.worker",
            "http_evidence": False,
            "cross_device": False,
            **p.plan.DENY,
        },
    }


def replay():
    return assess(read(), design())


def remember(store, *, restore=False):
    with p.locked(store) as db:
        deps, fixed = collect.entry(db)
        code = p.scope("match_review", "match_study")
        data = read()
        result = assess(data, fixed)
        need(restore or p.plan.record(db, "match_claim"), "no dispatch")
        claim = p.plan.save(db, "match_claim", collect.scope(), fixed, deps)
        evidence = p.plan.save(
            db,
            "match_evidence",
            code,
            result["evidence"],
            [claim],
            {"worker.json": encode(data) + b"\n"},
        )
        p.plan.save(
            db,
            "match_decision",
            code,
            result["decision"],
            [evidence],
            {"panels.json": encode(result["panels"]) + b"\n"},
        )
    return result


if __name__ == "__main__":
    print(encode(replay()).decode())
