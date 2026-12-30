"""Replay the eight-host A6000 choice experiment from public numerical timings only.

The first four hosts train the CPU predictors. Only charged forward probes may
influence a selection. The mirrored traces are an offline test of the ranking.
The cards share an architecture. This says nothing about a new GPU family.
"""

from pathlib import Path
import json

from ironmule._experience_store import encode, sha

from . import dream_performance_race as race
from . import dream_performance_regret as regret
from . import dream_replay
from . import training_history

DATA = Path(__file__).parent / "results" / "rtx-a6000-dream-race-20261229.json"
DIGEST = "5b17606d150cdc7a853c23fe4f6ed98c7d9db3f56cc44fbcd775eb0e1c787020"
DESIGN = "68b1db56b61b7d92e244de6769ab52e4774be1e3c8653dd64f8a78b07c4b9d1d"
SCORES = "73079acad024609ce5b4782f5df32860c66f8c615b302cf2f03cfd88bff875ab"
REPORT = "e1192887124fc1a07811be74dc0739e75c2e997ed0399dc98a7f0bd70a3a7949"
ATTRIBUTION = "81cca12b258902154e7055fcf775dd0ec4033c750694925a5b97d521cf31e547"
TEST = ("tail", "early", "odd", "width")


def _require(rule, reason):
    if not rule:
        raise ValueError(reason)


def _split(raw):
    _require(sha(raw) == DIGEST, "changed timing archive")
    document = json.loads(raw)
    hosts = document["hosts"]
    _require(document["schema"] == "ironmule.direct-race/1" and document["lock"] == race.LOCK
             and len(hosts) == 8 and all(len(h) == 3 for h in hosts), "wrong study design")
    previous = dream_replay.DATA.read_bytes()
    _require(sha(previous) == dream_replay.DIGEST, "changed earlier controls")
    reference = json.loads(previous)
    pairs = [[[b["forward"], b["reverse"]] for b in host] for host in hosts]
    _require(pairs[:7] == reference["training"] + reference["test"], "inconsistent earlier controls")
    training_history.repeat_learning._prepare(pairs, set())
    # Stable anonymous membership labels replace private machine identifiers.
    train = [dict(blocks=h, device=sha(encode(["device", i])), study=sha(encode(h)))
             for i, h in enumerate(hosts[:4])]

    def project(keys):
        return {name: [{key: b[key] for key in keys} for b in host]
                for name, host in zip(TEST, hosts[4:], strict=True)}

    return train, project(("forward", "cost")), project(("reverse", "validation_ms"))


def _plan(train, offers):
    models = race.train(train)
    plans = {mode: {name: [race.plan(models, offer, mode) for offer in offers[name]]
                    for name in TEST} for mode in race.MODES}
    # This digest includes the exact nominations, ordering, forecasts, spend and timeouts
    # for all policies, including every random permutation. Check it before grading.
    _require(sha(encode(plans)) == DESIGN, "the archived pre-score decisions did not reproduce")
    crosses = {mode: {name: [regret.cross(models, offer, plan) for offer, plan in
                            zip(offers[name], group[name], strict=True)] for name in TEST}
               for mode, group in plans.items()}
    return plans, crosses


def _grade(plans, crosses, held):
    results, scores, effects = {}, {}, {}
    for mode, candidates in plans.items():
        scores[mode] = [[race.score(p, h) for p, h in zip(candidates[name], held[name], strict=True)]
                        for name in TEST]
        results[mode] = race.aggregate(scores[mode])
        witnesses = [[regret.attribution(p, c, h) for p, c, h in
                      zip(candidates[name], crosses[mode][name], held[name], strict=True)] for name in TEST]
        effects[mode] = regret.diagnose(witnesses, results[mode])
    _require(sha(encode(scores)) == SCORES and sha(encode(results)) == REPORT
             and sha(encode(effects)) == ATTRIBUTION, "different mirrored scores or attribution")
    return results, effects


def replay():
    train, offers, held = _split(DATA.read_bytes())
    plans, crosses = _plan(train, offers)
    results, effects = _grade(plans, crosses, held)
    return dict(training_hosts=len(train), evaluation_hosts=len(held), input_sha256=DIGEST,
                decision_sha256=DESIGN, score_sha256=SCORES, results=results, attribution=effects,
                replace_existing=False, **race.DENY)


if __name__ == "__main__":
    print(json.dumps(replay(), sort_keys=True, allow_nan=False, indent=2))
