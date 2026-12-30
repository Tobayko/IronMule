"""Replay a pinned Dream lesson from a local journal, without a loose study folder.

The caller supplies the approved study module and an independent external
checkpoint. Only a complete, local, advisory tip can supply experiment inputs.
The original modules and their recorded source hashes stay unchanged.
"""

from pathlib import Path

from ironmule._experience_store import DB, KEY, encode, sha
from ironmule.experience_recovery import recover_interrupted

from .dream_match import need


def _local(rows, stages):
    chosen = []
    for stage in stages:
        matches = [r for r in rows if r["kind"] == "cold." + stage]
        need(
            len(matches) == 1 and not matches[0]["imported"],
            "foreign or ambiguous study",
        )
        chosen.append(matches[0])
    need(rows[-len(chosen) :] == chosen, "stale or reordered study")
    return chosen


def _evidence(db, row, pins):
    need(row["artifacts"] == pins, "changed artifact manifest")
    raw = db.read_artifacts(row["id"], list(pins))
    need({k: sha(v) for k, v in raw.items()} == pins, "wrong study artifacts")
    return raw


def _advice(study, raw, expected):
    result = study.diagnose(study.reconcile(raw))
    need(
        sha(encode(result)) == expected
        and result["prior"] == study.PARENT
        and result["identity"] == sha(encode(study.INPUTS))
        and result["trial"] == study.PINS[study.TRIAL]
        and result["advisory_only"] is True
        and result["measurement_qualified"] is False
        and result["next"] == "pause"
        and type(result["max_proposals"]) is int
        and result["max_proposals"] == 0
        and all(result[k] is False for k in study.p.plan.DENY),
        "unverified or actionable lesson",
    )
    return result


def _prove(db, study, rows, expected):
    prior, parent, proof, tip = _local(
        rows,
        (
            study.FROM + "_evidence",
            study.FROM + "_lesson",
            study.NAME + "_evidence",
            study.NAME + "_lesson",
        ),
    )
    scope = study.p.scope(*study.MODULES) | study.OTHER
    links = [parent["id"], prior["id"]]
    need(
        parent["dependencies"][:1] == [prior["id"]]
        and sha(encode(parent["payload"])) == study.PARENT
        and prior["payload"]["pins"] == study.prior.PINS
        and prior["artifacts"] == study.prior.PINS | study.prior.INPUTS
        and proof["dependencies"] == links
        and tip["dependencies"] == [proof["id"], *links]
        and proof["scope"] == tip["scope"] == scope
        and not tip["artifacts"]
        and encode(proof["payload"])
        == encode({"pins": study.PINS, "inputs": study.INPUTS, **study.p.plan.DENY}),
        "broken study link or source scope",
    )
    raw = _evidence(db, proof, study.PINS | study.INPUTS)
    inherited = db.read_artifacts(prior["id"], list(study.INPUTS))
    need(
        inherited == {k: raw[k] for k in study.INPUTS}
        and raw[study.PREDECESSOR] == encode(parent["payload"]) + b"\n",
        "different predecessor bytes",
    )
    result = _advice(study, raw, expected)
    need(encode(tip["payload"]) == encode(result), "different advice")
    return raw, result


def recall(study, store: Path, *, checkpoint: dict, lesson: str, database_sha256=None):
    """Replay the committed tip. Only a verified hot-log rollback can write."""
    root = store / "experience"
    need(all((root / k).is_file() for k in (KEY, DB)), "missing saved journal")
    recover_interrupted(root, checkpoint, database_sha256=database_sha256)
    with study.p.locked(store) as db:
        need(encode(db.verify()) == encode(checkpoint), "unexpected local checkpoint")
        result = _prove(db, study, list(db.entries()), lesson)
        need(encode(db.verify()) == encode(checkpoint), "journal changed during replay")
    return result
