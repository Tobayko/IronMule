"""Recompute the expert lesson and tie its follow-up to the addressing countercheck."""

import json

from ironmule._experience_store import encode, sha

from . import dream_expert_alias as alias
from .dream_match import need

study, p = alias.study, alias.p
EXTRA = "56c500fe504a587e8d0e5c1722e5189bedb2cf9fd347a556fd01b2a04c7820d7"
CHECK = "f553afa81f6c27ff728ef047c2a1caf1dff5b6534f04f44b38aa0e3d4426836e"


def read(key, pin):
    return json.loads(
        study.build.prior.artifact(p.ROOT / "results" / (key + "-20261226.json"), pin)
    )


def decision():
    samples = read("a6000-expert-gaps", study.transfer.GAPS)
    extra = read("a6000-expert-extra", EXTRA)
    report, _ = study.diagnose(samples, extra)
    need(sha(encode(report)) == alias.PARENT, "changed diagnosis")
    return report


def review(data):
    proof = read("epyc-expert-alias", CHECK)
    need(
        data == alias.expected()
        and set(proof) == set(study.collect.cuda.ARMS)
        and all(d["result"] == sha(data) for d in proof.values()),
        "upper ID alias",
    )
    return {
        "proof": CHECK,
        "frames": sha(data),
        "high_slots_changed": [8, 4, 0, 0],
        "host_only": True,
        "proposal": decision()["proposal"],
        "device_addressing_tested": False,
        **p.plan.DENY,
    }


def remember(store, data, *, restore=False):
    with p.locked(store) as db:
        last, scope, fixed = alias.plan(db)
        need(restore or p.plan.record(db, "alias_claim"), "no countercheck claim")
        result = review(data)
        claim = p.plan.save(db, "alias_claim", scope, fixed, [last])
        code = p.scope("expert_memory", "expert_alias")
        p.plan.save(
            db,
            "alias_result",
            code,
            result,
            [claim],
            {
                "address.bin": data,
                "alias.json": encode(read("epyc-expert-alias", CHECK)) + b"\n",
            },
        )
    return result


if __name__ == "__main__":
    print(encode(decision()).decode())
