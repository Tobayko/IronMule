"""Reproducible, device-disjoint Dream training, reverse-order evaluation and HTTP follow-up."""

from __future__ import annotations

import argparse
from pathlib import Path

from ironmule import experience
from ironmule._experience_store import DB, KEY, encode, locked, sha

from . import (
    dream_clock,
    dream_g2,
    dream_session,
    dream_transfer,
    generation_bundle,
    kernel_prior,
    paired_watch,
)
from . import dream_learning as learn
from . import training_history as history

INDEX = dream_clock.INDEX
BUDGET = dream_session.BUDGET
require = learn.require


def load(root):
    root = Path(root)
    raw = generation_bundle._read(root / "mixed-training" / "inputs.json", 8192)
    require(sha(raw) == INDEX, "different calibration index")
    pins = history._json(raw)
    names = history.TRAIN + history.TEST
    require(set(pins) == set(names) and len(set(pins.values())) == len(names), "index")
    rows = [
        history._read_study(
            root / f"mixed-{name}" / "analysis",
            pins[name],
            direct=name in history.DIRECT,
        )
        for name in names
    ]
    (grids, holdout), (training, test) = history._split(rows)
    kernel_prior._observations(grids + holdout, set())
    learn.mirror._prepare(training + test, set())
    require(len(training) == 4 and len(test) == 3, "unexpected host coverage")
    return training, test


class Journal:
    """Compare every record with the replay from pinned inputs, including all dependencies."""

    def __init__(self, path, *, restart):
        self.scope = {
            "protocol": learn.VERSION,
            "model": paired_watch.MODEL_SHA256,
            "inputs": INDEX,
        }
        self.memory = experience.Memory(path)
        keys = [self.memory.root / name for name in (DB, KEY)]
        if restart:
            require(all(p.is_file() for p in keys), "missing journal")
        else:
            require(not self.memory.root.exists(), "study already started")
        self.memory.verify()
        self.rows = list(self.memory.entries()) if restart else None
        self.index = 0

    def append(self, kind, value, parents=()):
        payload = dict(value, **learn.DENY)
        tag = "dream.study." + kind
        deps = list(parents)
        if self.rows is None:
            key = self.memory.append(tag, self.scope, payload, dependencies=deps)
        else:
            require(self.index < len(self.rows), "truncated experiment")
            row = self.rows[self.index]
            require(
                not row["imported"]
                and row["kind"] == tag
                and row["scope"] == self.scope
                and not row["artifacts"]
                and encode(row["payload"]) == encode(payload)
                and row["dependencies"] == deps,
                "replay mismatch",
            )
            key = row["id"]
        self.index += 1
        return key

    def finish(self):
        require(self.memory.verify()["entries"] == self.index, "extra experiment")


def _calibration(journal, training):
    chain = []
    # Ensure the outcome of a training host is downstream of its own forecast.
    for i, host in enumerate(training):
        prior = learn.fit(training[:i])
        origins = []
        for j, (x, y) in enumerate(host):
            opened = dict(enumerate(x))
            pred = learn.forecast(prior, opened)
            proposal = journal.append(
                "predict",
                {"host": i, "block": j, "first": x, "prediction": pred},
                chain[-1:],
            )
            checked = learn.check(prior, opened, pred, dict(enumerate(y)))
            origins.append(
                journal.append("error", {"reverse": y, "analysis": checked}, [proposal])
            )
        fitted = learn.fit(training[: i + 1])
        chain.append(journal.append("update", {"fit": fitted}, origins))
    return chain


def _evaluate(journal, model, origin, test, k):
    committed = []
    # Seal all choices on all hosts before revealing even the first reverse sweep.
    for i, host in enumerate(test):
        for j, (first, _) in enumerate(host):
            choices = learn.searches(model, first, k)
            for proposals in choices.values():
                for p in proposals:
                    require(
                        len(p["order"]) == len(set(p["order"])) == k
                        and p["order"][0] == 0
                        and p["forecast"]["choice"] in p["order"],
                        "unequal investigation",
                    )
            payload = {
                "host": i,
                "block": j,
                "budget": k,
                "first": first,
                "choices": choices,
            }
            key = journal.append("commit", payload, [origin] if origin else [])
            committed.append((i, j, key, choices))
    evidence = []
    scores = [[] for _ in test]
    for i, j, key, choices in committed:
        first, reverse = test[i][j]
        (picked,) = choices["dream"]
        order = picked["order"]
        audit = learn.check(
            model,
            learn._open(first, order),
            picked["forecast"],
            learn._open(reverse, order),
        )
        score = learn.score(choices, reverse)
        scores[i].append(score)
        evidence.append(
            journal.append(
                "verify", {"reverse": reverse, "audit": audit, "scores": score}, [key]
            )
        )
    summary = learn.summarize(scores)
    key = journal.append(
        "result",
        {"budget": k, "training": model["hosts"], "summary": summary},
        evidence,
    )
    return key, summary


def _clock_and_transfer(journal, root, state, model, test, source):
    decisions, ids = [], []

    def verify(name, block, study, screen, pair):
        ticket = None
        if journal.rows is not None:
            require(journal.index < len(journal.rows), "truncated session")
            ticket = journal.rows[journal.index]["payload"]["ticket"]
            require(type(ticket) is str and len(ticket) == 64, "missing probe ticket")
        outcome = dream_transfer.compare(
            state / f"{name}-{block}",
            name,
            block,
            study,
            screen,
            pair,
            model,
            ticket=ticket,
        )
        ids.append(journal.append("transfer", outcome, [source]))
        decisions.append({k: v for k, v in outcome.items() if k != "ticket"})

    sensitivity = dream_clock.compare(root, model, test, on_block=verify)
    require(len(decisions) == len(test) * 3, "missing matched screen")
    transfer = dict(
        blocks=decisions,
        matched=sum(d["exact_plan_match"] for d in decisions),
        scope="Archived samples looked up in proposed order. No new timing or counterfactual service result.",
        **learn.DENY,
    )
    key = journal.append("clock", sensitivity, ids)
    return sensitivity, transfer, key


def _follow_up(journal, source):
    http = dream_g2.run()
    events = {}
    prior = []
    for pos, study in enumerate(http["studies"]):
        predictions = {
            group: stats["curve"][pos]
            for group, stats in http["learning"]["groups"].items()
        }
        parent = journal.append(
            "source", {k: v for k, v in study.items() if k != "trials"}, prior
        )
        parent = journal.append(
            "risk", {g: row["predictions"] for g, row in predictions.items()}, [parent]
        )
        cohort = []
        for i, trial in enumerate(study["trials"]):
            key = journal.append("watch", trial, [parent])
            events[trial["id"]] = key
            cohort.append(key)
            if i == 0:
                parent = key
        prior = [
            journal.append(
                "calibration",
                {g: row["brier"] for g, row in predictions.items()},
                cohort,
            )
        ]
    contrasts = journal.append(
        "ablate",
        {"ablations": http["ablations"], "forecast_check": http["forecast_check"]},
        [*events.values(), *prior],
    )
    tasks = []
    for proposal in http["proposals"]:
        tasks.append(
            journal.append(
                "counterexperiment",
                proposal,
                [contrasts, source, *[events[t] for t in proposal["trials"]]],
            )
        )
    return http, tasks


def run(root, state, *, tip=None):
    """Build once or require exact audited replay with an externally retained tip."""
    training, test = load(root)
    state = Path(state).absolute()
    require(state == state.resolve(), "redirected journal")
    if tip is not None:
        require(state.is_dir(), "missing prior study")
    with locked(state):
        journal = Journal(state / "experience", restart=tip is not None)
        fits = _calibration(journal, training)
        curve = []
        results = []
        for count in range(len(training) + 1):
            evidence = learn.fit(training[:count])
            key, summary = _evaluate(
                journal, evidence, fits[count - 1] if count else None, test, BUDGET
            )
            results.append(key)
            curve.append(summary)
        # Expose every prefix. No fitting, early stopping or model selection from held-out scores.
        clock, transfer, receipt = _clock_and_transfer(
            journal, root, state, evidence, test, results[-1]
        )
        http, tasks = _follow_up(journal, receipt)
        report = dict(
            version=learn.VERSION,
            index=INDEX,
            actions=learn.ACTIONS,
            metrics=learn.METRICS,
            scope="retrospective A6000 mirrored direct 35B probes",
            training_hosts=4,
            test_hosts=3,
            blocks_per_host=3,
            search_actions=BUDGET,
            common_reverse_actions=6,
            historical_training_actions=4 * 3 * 2 * 6,
            random_subsets=10,
            equal_wall_time_verified=False,
            extra_gpu_runs=0,
            selection_from_holdout=False,
            curve=curve,
            primary=curve[-1],
            clock=clock,
            transfer=transfer,
            http=http,
            performance_evidence=False,
            **learn.DENY,
        )
        final = journal.append(
            "review", {"digest": sha(encode(report))}, [*results, *tasks]
        )
        journal.finish()
        require(tip is None or final == tip, "stale supervisor tip")
        return {**report, "tip": final, "entries": journal.index}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument(
        "--tip", help="Require immutable replay of the supplied terminal ID"
    )
    args = parser.parse_args()
    print(encode(run(args.root, args.state, tip=args.tip)).decode())


if __name__ == "__main__":
    main()
