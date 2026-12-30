"""Preserve forecast errors and failed transfer without updating service weights."""

from ironmule._experience_store import encode, sha

from . import dream_credit_race as race

p, need = race.p, race.need
# The first recorded result used a recorder with an unused import. Its exact
# source is retained as data. Bind the independent replay to today's code too.
RECORDER = "6e2a54b1ef2be437c193c95b02854b1aadf97b279bcd3cba6465b7a0e50a1179"
PINS = {
    "race-plan.md": race.PLAN,
    "race_oracle.py": race.ORACLE,
    "race.json": "1a3048465c2c558c5f352a7852164bbb83a045ac58a24e23f9cc3b923135d013",
    "race-verdict.json": "8b534955fef42078bb0f0393348f24fe718b4f751f64e236a3c100489ae42ebf",
    "race-verified.json": "fe348ea86b8c31df3720923a3878b61775054c489c43b667eb0e875302b3dd7b",
}


def evaluate(folder):
    proof = race.study.prior.memory.proof
    blobs = {k: proof.pinned(folder, k, v) for k, v in PINS.items()}
    report, verdict = race.run()
    for name, value in (("race", report), ("race-verdict", verdict)):
        need(encode(value) + b"\n" == blobs[name + ".json"], "changed outer fold")
    check = proof.training_history._json(blobs["race-verified.json"])
    need(set(check) == set(report), "missing independent cohort")
    for cohort, values in check.items():
        scores = verdict["cohorts"][cohort]["regret"]
        need(
            set(values) == set(scores)
            and all(
                abs(x - y) <= 1e-12
                for k, v in values.items()
                for x, y in zip(v, scores[k], strict=True)
            ),
            "independent score changed",
        )
    return blobs, verdict


def remember(store, folder, *, restore=False):
    blobs, verdict = evaluate(folder)
    race.memory.remember(store, folder)
    raw = race.study.prior.memory.proof.pinned(folder, "recorder.py", RECORDER)
    replay = p.scope("credit_race", "credit_memory", "credit_result")
    scope = {**replay, "lab/portable_gpu/dream_credit_result.py": sha(raw)}
    with p.locked(store) as db:
        need(
            restore or p.plan.record(db, "credit_race_claim") is not None,
            "missing race plan",
        )
        claim = race.commit(db, folder, restore=True)
        proof = p.plan.save(
            db,
            "credit_race_fit",
            scope,
            {"pins": PINS, "fold": "device", "previous": race.LESSON, **p.plan.DENY},
            [claim],
            blobs,
        )
        lesson = p.plan.save(db, "credit_race_lesson", scope, verdict, [proof, claim])
        p.plan.save(
            db,
            "credit_race_replay",
            replay,
            {"recorder": RECORDER, "lesson": sha(encode(verdict)), **p.plan.DENY},
            [lesson, proof],
            {"recorder.py": raw},
        )
    return verdict
