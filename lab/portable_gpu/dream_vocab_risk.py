"""Separate, non-voting projection-order forecast with sealed targets."""

from ironmule import trial_risk as risk
from ironmule._experience_store import encode, sha

from . import dream_vocab_book as book
from .dream_match import need

archive = book.archive
contest = book.contest
same = book.same


def identity(raw):
    hardware, design = archive.identities(raw)
    programs = tuple(
        sha(encode([design, a, s])) for a, s in enumerate(book.audit.PROGRAMS, 1)
    )
    refs = {0: book.audit.check.STOCK, -1: sha(encode([design, book.audit.PARENT]))}
    return hardware, design, programs, refs


def freeze(raw, values):
    hardware, design, programs, refs = identity(raw)
    labels = contest.study.response(archive.load(raw, "attest369"))
    seal = sha(
        encode(
            [
                sha(raw[f"{k}369.json"])
                for k in ("plan", "qualified", "receipts", "attest")
            ]
        )
    )
    training = tuple(
        book._panel(i, values[i], labels, programs, refs, seal)
        for i in sorted(range(16), key=contest.study.task)
    )
    pending = tuple(
        risk.Target(
            contest.Load(*contest.study.task(i)).task,
            programs,
            tuple(refs[r] for r in book.audit.controls(i)),
        )
        for i in sorted(range(16, 32), key=contest.study.task)
    )
    plan = risk.freeze(training, pending, hardware=hardware, design=design)
    need(plan["trained"] == len(plan["forecasts"]) == 368, "incomplete forecast")
    return plan


def compare(study, plan):
    targets = tuple(
        risk.Target(p.task, p.programs, p.controls) for p in study.validation
    )
    same(
        plan,
        risk.freeze(
            study.training, targets, hardware=study.hardware, design=study.design
        ),
    )
    rows = risk.losses(plan, study.validation)
    width = {
        contest.Load(*contest.study.task(i)).task.group: book.audit.BASES[i][0]
        for i in range(16, 32)
    }
    seen = {n for n, _ in book.audit.BASES[:16]}
    options = sorted(set(width.values()))
    partitions = {
        "narrow": [n for n in options if n < 8],
        "wide": [n for n in options if n >= 8],
        "unseen": [n for n in options if n not in seen],
        **{f"without_{k}": [n for n in options if n != k] for k in options},
    }
    primary = risk.assess(rows)
    groups = {
        key: risk.assess([x for x in rows if width[x["group"]] in include])
        for key, include in partitions.items()
    }
    passed = all(all(v["beats"].values()) for v in [primary, *groups.values()])
    return {
        "primary": primary,
        "groups": groups,
        "forecasts": sha(encode(plan)),
        "rows": sha(encode(rows)),
        "advantage": passed,
        "decision": "fresh_study_required" if passed else "retire_forecast",
        "votes": 0,
        "adopt": False,
        "g2": False,
    }, rows
