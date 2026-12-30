"""Recompute the advisory benchmark from compact checked-in timings. No private state or GPU required."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_clock, dream_g2, dream_session, generation_bundle
from . import dream_learning as learn
from . import training_history as history

DATA = Path(__file__).parent / "results" / "rtx-a6000-dream-inputs-20261226.json"
DIGEST = "7382e5042d50fc26f41896289b44130ead2f075d32ad63efa2d9f3210489a4d4"
require = learn.require


def _prefix(model, test):
    plans = [
        [learn.searches(model, x, dream_session.BUDGET) for x, _ in host]
        for host in test
    ]
    scores = [
        [
            learn.score(proposal, pair[1])
            for proposal, pair in zip(group, host, strict=True)
        ]
        for group, host in zip(plans, test, strict=True)
    ]
    return learn.summarize(scores)


def _diagnose(model, test):
    rows = []
    for host, blocks in enumerate(test):
        for j, (first, reverse) in enumerate(blocks):
            (picked,) = learn.searches(model, first, dream_session.BUDGET)["dream"]
            order = picked["order"]
            audit = learn.check(
                model,
                learn._open(first, order),
                picked["forecast"],
                learn._open(reverse, order),
            )
            (interaction,) = audit["interactions"]
            rows.append(
                {
                    "host": host,
                    "block": j,
                    "order": order,
                    "choice": audit["choice"],
                    "largest_error_metric": audit["largest_error_metric"],
                    "worse_than_anchor": audit["worse_than_anchor"],
                    "contrasts": [
                        {
                            k: edge[k]
                            for k in (
                                "factor",
                                "control",
                                "treatment",
                                "directions",
                                "wrong_sign",
                            )
                        }
                        for edge in audit["edges"]
                    ],
                    "interaction": interaction,
                }
            )
    return rows


def replay(path=DATA):
    raw = generation_bundle._read(Path(path).absolute(), 65536)
    require(sha(raw) == DIGEST, "compact data digest")
    source = history._json(raw)
    require(
        source["index"] == dream_clock.INDEX
        and encode(source["actions"]) == encode(learn.ACTIONS)
        and source["metrics"] == list(learn.METRICS),
        "changed scope",
    )
    train, test, costs = source["training"], source["test"], source["cost_ms"]
    learn.mirror._prepare(train + test, set())
    require(len(train) == 4 and len(test) == len(costs) == 3, "host count")
    curve = [_prefix(learn.fit(train[:n]), test) for n in range(len(train) + 1)]
    model = learn.fit(train)
    timed = []
    for i, host in enumerate(test):
        for j, (first, _) in enumerate(host):
            times = tuple(map(Decimal, costs[i][j]))
            timed.append((i, j, times, dream_clock._plans(model, first, times)))
    clock = dream_clock._summarize(timed, test)
    http = dream_g2.run()
    return dict(
        version=learn.VERSION,
        data_sha256=DIGEST,
        source_index=dream_clock.INDEX,
        scope="Retrospective replay. Direct costs are not an HTTP score. The full qualification trials were already run.",
        training_hosts=len(train),
        test_hosts=len(test),
        blocks_per_host=3,
        search_actions=dream_session.BUDGET,
        reverse_evaluation_actions=len(learn.ACTIONS),
        random_subsets=10,
        metrics=learn.METRICS,
        primary="Mean excess worst-axis log cost in reverse, lower is better. Ties are not improvements.",
        curve=curve,
        clock=clock,
        diagnosis=_diagnose(model, test),
        http={
            "summary": http["summary"],
            "learning": {
                k: {field: v[field] for field in ("mean_brier", "warm_brier")}
                for k, v in http["learning"]["groups"].items()
            },
            "sources": [s["evidence_sha256"] for s in http["studies"]],
            "matched_contrasts": len(http["ablations"]),
            "proposals": http["proposals"],
            "limitations": http["limitations"] + http["learning"]["limitations"],
        },
        new_gpu_runs=0,
        performance_evidence=False,
        **learn.DENY,
    )


if __name__ == "__main__":
    print(encode(replay()).decode())
