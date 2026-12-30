"""Import isolated CPU evidence as linked, non-local research observations.

The source is a public archive. Even on a host with a matching CPU name,
replaying a clock record cannot identify the original machine or confer
permission to execute, schedule, deploy or change a generation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ironmule import _experience_store as db
from ironmule.experience import Memory

from . import dream_column_replay as replay

need = replay.need
KIND = "dream.cross-column/1"
SOURCE = db.sha(db.encode([KIND, replay.PIN]))
DENY = {
    "local_qualification": False,
    "advisory_only": True,
    "cause_confirmed": False,
    "next": "pause",
    "max_proposals": 0,
    **replay.audit.NOT_RUN,
}


def nodes(data):
    """Build the dependency graph only after reconstructing the measures."""
    rows, scores = replay.review(data)
    study = replay.audit.strict(data)
    scope = {
        "study": replay.PIN,
        "backend": "isolated-vnni",
        "model": study["weights"],
        "cpu": study["processor"],
        "compiler": study["compiler"],
        "clock_source": "imported",
        "manifest": replay.audit.binding.MANIFEST,
        "workload": "synthetic DS4, full layer-zero Q4_K gate and up",
    }
    out = []

    def add(role, payload, dependencies, files=None):
        blobs = files or {}
        artifact_ids = {k: db.sha(raw) for k, raw in blobs.items()}
        record = db.body(
            SOURCE,
            KIND,
            scope,
            {"role": role, **payload, **DENY},
            artifact_ids,
            dependencies,
        )
        raw = db.encode(record)
        key = db.sha(raw)
        out.append((key, raw, {artifact_ids[k]: v for k, v in blobs.items()}))
        return key

    root = add(
        "arithmetic",
        {
            "evidence": study["train"]["evidence"],
            "binary": study["preflight"]["build"]["binary"],
            "native": study["train"]["build"]["binary"],
            "source": study["train"]["build"]["source"],
            "rejected_missing_partner": study["preflight"]["control"]["rejected"],
            "predecessor": "legacy eight-column host projection",
            "hypothesis": "Combine two half owners and reuse one packed tile.",
            "evidence_level": "isolated observation",
        },
        [],
        {"study.json": data},
    )

    def observed(row, ancestor, split):
        j = row["panel"]
        return add(
            split,
            {
                "i": j,
                "tokens": replay.audit.d.LENGTHS[j],
                "signed_results": row,
                "policies": list(replay.audit.actions),
                "veto": "No joint gain when any required median, p95 or maximum fails.",
                "evidence_level": "isolated observation",
            },
            [ancestor],
        )

    training = [observed(r, root, "training") for r in rows[:8]]
    frozen = add(
        "forecast",
        {
            "coefficients": study["forecast"]["coefficients"],
            "targets": [p["panel"] for p in study["forecast"]["predictions"]],
            "forecast_sha": scores["prediction"],
            "evidence_level": "hypothesis",
        },
        training,
        {"forecast.json": replay.materialize(study["forecast"])},
    )
    held = [observed(r, frozen, "holdout") for r in rows[8:]]
    last = add(
        "decision",
        {
            "mean_absolute_errors": scores["mae"],
            "first_choice_and_two_choices": scores["metrics"],
            "subset_with_choices": scores["choice_metrics"],
            "learning_advantage": scores["evidence_of_advantage"],
            "independent_hardware": False,
            "transfer_verified": False,
            "required": "Fresh real inputs and independent on-device qualification.",
            "evidence_level": "isolated observation",
        },
        [root, frozen, *held],
        {"errors.json": replay.materialize(scores["signed_errors"])},
    )
    need(
        out[-1][0] == last and len(out) == len({r[0] for r in out}) == 19,
        "missing dependency",
    )
    return out


def _match(existing, expected):
    by_key = {key: raw for key, raw, _ in expected}
    selected = [r for r in existing if r["origin"] == SOURCE or r["id"] in by_key]
    if selected:
        need([r["id"] for r in selected] == list(by_key), "partial or different study")
        for r in selected:
            need(
                r["imported"] is True
                and db.encode(
                    {k: v for k, v in r.items() if k not in ("id", "imported")}
                )
                == by_key[r["id"]],
                "changed research observation",
            )
    return len(selected)


def remember(store, data):
    """Add the entire verified graph in one transaction. Never repair in place."""
    expected = nodes(data)
    with db.session(store.root, write=True) as (conn, origin):
        count = _match(db.scan(conn, origin), expected)
        if not count:
            for key, raw, files in expected:
                need(
                    db.put(conn, raw, files, imported=True) == key, "unexpected record"
                )
        db.check(conn, origin)
        need(
            _match(db.scan(conn, origin), expected) == len(expected),
            "incomplete receipt",
        )
    return expected[-1][0]


def recall(store, *, explain=False):
    """Recover the registered observation. No authorization path."""
    need(
        (store.root / db.DB).is_file() and (store.root / db.KEY).is_file(), "no journal"
    )
    with db.session(store.root) as (conn, origin):
        db.check(conn, origin)
        rows = db.scan(conn, origin)
        archive = db.blob(conn, replay.PIN)
        expected = nodes(archive)
        need(_match(rows, expected) == len(expected), "unrecognized research graph")
        document = db.decode(expected[-1][1])
        return replay.explain(archive) if explain else document["payload"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path)
    parser.add_argument("--import-archive", action="store_true")
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Report vetoes and tied predictions in the verified journal.",
    )
    args = parser.parse_args()
    store = Memory(args.journal)
    if args.import_archive:
        record = Path(__file__).parent / "results/q4k-host-race-20261230.json"
        remember(store, record.read_bytes())
    if args.explain:
        print(json.dumps(recall(store, explain=True), sort_keys=True, allow_nan=False))
        return
    doc = recall(store)
    print(
        json.dumps(
            {
                k: doc[k]
                for k in (
                    "next",
                    "max_proposals",
                    "learning_advantage",
                    "local_qualification",
                    "transfer_verified",
                    "g2",
                )
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
