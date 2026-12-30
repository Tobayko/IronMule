"""Translate the independent projection ledger into portable CPU replay data.

Only call after full archive verification. Values come from physical
invocations, not the derived response table. The two scoring paths must
agree before exporting or writing a replay.
"""

from dataclasses import asdict

from ironmule._experience_store import encode, sha
from ironmule.trial_evidence import Pair, Panel, Response, Study
from ironmule.trial_replay import METHODS, replay

from . import dream_vocab_archive as archive
from . import dream_vocab_learn as contest
from .dream_match import need

audit = archive.audit
same = audit.same


def _panel(i, values, labels, programs, control_ids, origin):
    cell = contest.study.task(i)
    order = audit.schedule("timed", i)
    same([v["arm"] for v in values], order)
    collected = {a: {} for a in contest.ARMS}
    for pos in range(0, len(order), 6):
        group = values[pos : pos + 6]
        ref, arm = order[pos : pos + 2]
        same([v["arm"] for v in group], [ref, arm, ref, arm, ref, ref])
        need(ref not in collected[arm], "duplicate operand")
        collected[arm][ref] = group
    answers = []
    for arm, table in collected.items():
        same(sorted(table), sorted(audit.controls(i)))
        rows = [table[k] for k in audit.controls(i)]
        response = Response(
            programs[arm - 1],
            sha(encode([origin, i, rows])),
            tuple(
                Pair(
                    control_ids[ref],
                    tuple(v["elapsed"] for v in group),
                    tuple(v["full_envelope_ns"] for v in group),
                )
                for ref, group in zip(audit.controls(i), rows, strict=True)
            ),
        )
        same(asdict(response.label()), asdict(labels[(*cell, arm)]))
        answers.append(response)
    return Panel(contest.Load(*cell).task, tuple(answers))


def dataset(raw, phases):
    hardware, design = archive.identities(raw)
    programs = tuple(
        sha(encode([design, a, s])) for a, s in enumerate(audit.PROGRAMS, 1)
    )
    refs = {0: audit.check.STOCK, -1: sha(encode([design, audit.PARENT]))}
    partitions = []
    seals = []
    for version, case_ids in ((369, range(16)), (371, range(16, 32))):
        score = archive.load(raw, f"attest{version}")
        labels = contest.study.response(score)
        values = phases[version]
        same(sorted(values), list(case_ids))
        seal = sha(
            encode(
                [
                    sha(raw[f"{k}{version}.json"])
                    for k in ("plan", "qualified", "receipts", "attest")
                ]
            )
        )
        seals.append(seal)
        partitions.append(
            tuple(
                _panel(i, values[i], labels, programs, refs, seal)
                for i in sorted(case_ids, key=contest.study.task)
            )
        )
    return Study(
        hardware,
        design,
        audit.check.MODEL,
        audit.check.RELEASE,
        sha(encode(seals)),
        *partitions,
    )


def compare(data, expected, forward, paths, freeze):
    study = Study.restore(data, expected)
    result, tasks = replay(study)
    need(
        result["history_sha256"] == freeze["history"]
        and result["attempt_limit"] == freeze["maximum_proposals"]
        and result["fixed_arm"] == freeze["fixed"]
        and not result["activation_allowed"]
        and not result["g2"],
        "inconsistent training",
    )
    properties = (
        "hits",
        "hit_rate",
        "timeouts",
        "first_trials",
        "first_ns",
        "censored_ns",
        "spent_ns",
        "total_per_hit_ns",
        "strict_regret",
        "strict_reward",
        "predictions",
        "brier",
        "mae",
        "worst_mae",
        "cost_mae",
    )
    for method in METHODS:
        oracle = forward["pooled"]["stats"][method]
        current = result["metrics"][method]
        same(
            [current["paths"], current["attempts"]],
            [oracle["cases"], oracle["actions"]],
        )
        same([current[k] for k in properties], [oracle[k] for k in properties])
    completed = 0
    timed_out = 0
    for new, old in zip(tasks, paths, strict=True):
        task = contest.Load(old["case"], old["kind"]).task
        same(new["sample"], task.sample)
        for method, path in new["paths"].items():
            (previous,) = old["methods"][method]
            same(
                [path[k] for k in ("first", "spent_ns", "cap_ns", "reward", "regret")],
                [
                    previous[k]
                    for k in ("first", "spent", "cap", "strict", "strict_regret")
                ],
            )
            for new_step, old_step in zip(
                path["choices"], previous["actions"], strict=True
            ):
                same(
                    [new_step[k] for k in ("arm", "forecast", "remaining_ns")],
                    [old_step[k] for k in ("arm", "forecast", "remaining")],
                )
                if old_step.get("timeout"):
                    need(
                        new_step["timeout"] and "result" not in new_step,
                        "timeout disclosed",
                    )
                    timed_out += 1
                else:
                    same(
                        new_step["result"],
                        {
                            k: old_step[k]
                            for k in ("elapsed", "worst", "saving", "success")
                        },
                    )
                    completed += 1
    return {
        "dataset": expected,
        "size": len(data),
        "traces": result["traces_sha256"],
        "completed_actions": completed,
        "timeouts": timed_out,
        "decisions": sum(result["metrics"][k]["paths"] for k in METHODS),
        "methods": list(METHODS),
        "checked": list(properties),
        "labels": 256,
        "activation_allowed": False,
        "g2": False,
        "usd": 0,
    }
