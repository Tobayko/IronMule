"""Audit a frozen training-only ranker on the V67 acquisition paths.

This replay can reject a hypothesis. No result can update the frozen fit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import (
    dream_clock,
    dream_rank,
    dream_regret,
    dream_replay,
    dream_session,
    generation_bundle,
)
from . import dream_learning as learn
from . import training_history as history

# Committed before revealing reverse measurements to the scoring procedure.
PATHS = "14714a3924361a7936a6d3c94762f7a6a22358863a073789ff69a73d62777838"
BUDGETS = ("equal_count", "elapsed")


def _commit(model, first, times):
    baseline = dream_regret._commit(model["incumbent"], first, times)
    additions = {}
    for budget in BUDGETS:
        ((order, old),) = baseline[budget]["dream"]
        opened = learn._open(first, order)
        picks = {
            "selected": dream_rank.choose(model, opened),
            "raw_ablation": dream_rank.challenger(model, opened),
        }
        learn.require(
            all(type(i) is int and i in opened for i in picks.values()),
            "unpaid rank choice",
        )
        if model["report"]["choice"] == "incumbent":
            learn.require(picks["selected"] == old, "failed rank gate")
        additions[budget] = {k: [(order, v)] for k, v in picks.items()}
    return baseline, additions


def _decisions(model, observed, costs):
    return [
        [_commit(model, first, times) for first, times in zip(host, clock, strict=True)]
        for host, clock in zip(observed, costs, strict=True)
    ]


def _score(decisions, targets):
    report = {}
    for budget in BUDGETS:
        cards = []
        changes = []
        for i, (host, actual) in enumerate(zip(decisions, targets, strict=True)):
            scores = []
            for j, ((baseline, new), reverse) in enumerate(
                zip(host, actual, strict=True)
            ):
                plans = {**baseline[budget], **new[budget]}
                ((order, _),) = plans["dream"]
                learn.require(
                    all(plans[k][0][0] == order for k in new[budget]),
                    "different acquisition",
                )
                values = dream_regret._score(plans, reverse)
                logs = learn._logs(reverse)
                for name, variants in plans.items():
                    values[name]["worse_than_anchor"] = sum(
                        int(max(logs[pick]) > 0) for _, pick in variants
                    ) / len(variants)
                scores.append(values)
                rec = {"host": i, "block": j, "order": order}
                for name in ("dream", "selected", "raw_ablation"):
                    rec[name] = {"choice": plans[name][0][1], **values[name]}
                changes.append(rec)
            cards.append(dream_regret._average(scores))
        report[budget] = {
            "hosts": cards,
            "overall": dream_regret._average(cards),
            "blocks": changes,
        }
    return report


def _record(memory, kind, scope, payload, dependencies):
    previous = list(memory.entries(kind=kind, scope=scope))
    if not previous:
        memory.append(kind, scope, payload, dependencies=dependencies)
    (entry,) = memory.entries(kind=kind, scope=scope)
    learn.require(
        not entry["imported"]
        and entry["dependencies"] == dependencies
        and encode(entry["payload"]) == encode(payload),
        "changed or foreign ranking",
    )
    return entry["id"]


def replay(path=dream_replay.DATA, *, journal=None):
    raw = generation_bundle._read(Path(path).absolute(), 65536)
    learn.require(sha(raw) == dream_replay.DIGEST, "historical split drift")
    source = history._json(raw)
    learn.require(
        source["index"] == dream_clock.INDEX
        and encode(source["actions"]) == encode(learn.ACTIONS)
        and source["metrics"] == list(learn.METRICS)
        and dream_session.BUDGET == dream_clock.MULTIPLIER == 4,
        "comparison protocol",
    )
    model = dream_rank.fit(source["training"])
    test = source["test"]
    commitments = _decisions(
        model, [[x for x, _ in host] for host in test], source["cost_ms"]
    )
    baseline = sha(encode([[old for old, _ in card] for card in commitments]))
    learn.require(baseline == PATHS, "different V67 search paths or choices")
    pinned = sha(encode(commitments))
    if journal is not None:
        memory = Memory(journal)
        memory.verify()
        scope = {
            "protocol": dream_rank.VERSION,
            "inputs": dream_replay.DIGEST,
            "paths": PATHS,
        }
        fit_id = _record(memory, "dream.rank.fit", scope, model, [])
        proposal = _record(
            memory,
            "dream.rank.choices",
            scope,
            {"digest": pinned, **dream_rank.DENY},
            [fit_id],
        )
    learn.mirror._prepare(source["training"] + test, set())
    report = {
        "scope": "retrospective ranking ablation, previously observed devices",
        "model_sha256": model["sha256"],
        "training_only": model["report"],
        "original_paths": baseline,
        "decisions": pinned,
        "equal_billed_cost_verified": False,
        "direct_costs_include_setup": False,
        **_score(commitments, [[y for _, y in host] for host in test]),
        **dream_rank.DENY,
    }
    if journal is not None:
        _record(memory, "dream.rank.score", scope, report, [proposal])
        memory.verify()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", type=Path)
    print(encode(replay(journal=parser.parse_args().journal)).decode())
