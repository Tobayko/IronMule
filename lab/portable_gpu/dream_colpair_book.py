"""Convert independently audited Q8 intervals to stricter portable layer labels.

The original screen pools the median across each shape and requires
every individual direction. This supplementary label keeps those vetoes
and also requires the median gain in *each* layer, with exact comparisons.
No decision or label here may supersede the original gate.
"""

from itertools import product

from ironmule import trial_curve as curve
from ironmule._experience_store import encode, sha
from ironmule.trial_evidence import Pair, Panel, Response, Study
from ironmule.trial_history import History

from . import dream_colpair_archive as archive
from . import dream_colpair_learn as contest
from .dream_match import need

audit = archive.audit
same = archive.same
CONTRACT = "per_layer_strict_v1"


def identifiers(raw):
    hardware, parent_design = archive.identities(raw)
    design = sha(encode((parent_design, CONTRACT)))
    programs = tuple(
        sha(encode((design, a, v))) for a, v in enumerate(audit.PROGRAMS, 1)
    )
    return hardware, design, programs


def _panel(i, k, values, labels, programs, origin):
    count = audit.SHAPES[k][2]
    need(len(values) == count, "incomplete layers")
    selected = {a: [] for a in contest.ARMS}
    for j, calls in enumerate(values):
        order = audit.schedule("timed", i, k, j)
        same([v[0] for v in calls], order)
        same(sorted(order[1::6]), list(contest.ARMS))
        for pos in range(0, len(order), 6):
            arm = order[pos + 1]
            same(order[pos : pos + 6], [0, arm, 0, arm, 0, 0])
            selected[arm].append(calls[pos : pos + 6])
    answers = []
    tighter = []
    for arm, groups in selected.items():
        pairs = tuple(
            Pair(
                sha(encode((audit.check.RELEASE, k, j))),
                tuple(v[1] for v in row),
                tuple(v[6] for v in row),
            )
            for j, row in enumerate(groups)
        )
        answer = Response(
            programs[arm - 1], sha(encode([origin, i, k, arm, groups])), pairs
        )
        now = answer.label()
        actual = labels[i, k, arm]
        need(
            len(groups) == count
            and now.elapsed == actual.elapsed
            and now.worst == actual.worst
            and (not now.success or actual.success),
            "weaker layer decision or lost controls",
        )
        if actual.success != now.success:
            tighter.append([i, k, arm])
        answers.append(answer)
    return Panel(contest.Load(i, k).task, tuple(answers)), tighter


def split(raw, values, version):
    need(version in (378, 380), "unregistered phase")
    _, _, programs = identifiers(raw)
    cases = contest.TRAIN if version == 378 else contest.VALID
    same(sorted(values), list(cases))
    report = archive.load(raw, f"attest{version}")
    same(report, contest.study.screen(values, forward=version == 380)[0])
    labels = contest.study.response(report)
    seal = sha(
        encode(
            [
                sha(raw[f"{k}{version}.json"])
                for k in ("plan", "qualified", "receipts", "attest")
            ]
        )
    )
    panels = []
    extra = []
    for i, k in product(cases, range(2)):
        panel, tighter = _panel(i, k, values[i][k], labels, programs, seal)
        panels.append(panel)
        extra.extend(tighter)
    need(
        sum(r.cost for p in panels for r in p.responses) == report["acquisition_ns"],
        "incomplete measurement budget",
    )
    return tuple(panels), extra, seal


def commit(raw, training):
    panels, _, _ = split(raw, training, 378)
    hardware, design, _ = identifiers(raw)
    bank = History(
        hardware,
        design,
        tuple((p.task, tuple(r.label() for r in p.responses)) for p in panels),
    )
    targets = tuple(
        contest.Load(i, k).task for i, k in product(contest.VALID, range(2))
    )
    return curve.freeze(bank, targets)


def dataset(raw, phases):
    train, a, first = split(raw, phases[378], 378)
    valid, b, second = split(raw, phases[380], 380)
    hardware, design, _ = identifiers(raw)
    study = Study(
        hardware,
        design,
        audit.check.MODEL,
        audit.check.RELEASE,
        sha(encode((first, second, CONTRACT))),
        train,
        valid,
    )
    return study, {
        "stricter_training": a,
        "stricter_validation": b,
        "relaxed": 0,
        "responses": 256,
    }


def compare(study, plan, expected):
    report, paths = curve.evaluate(study, plan, expected)
    earlier, checks = curve.replay.replay(study)
    need(
        report["fixed_arm"] == earlier["fixed_arm"]
        and not report["activation_allowed"],
        "unexpected replay",
    )
    for method in curve.replay.METHODS:
        same(
            report["metrics"][method] | earlier["metrics"][method],
            report["metrics"][method],
        )
    for row, ref in zip(paths, checks, strict=True):
        same(row["sample"], ref["sample"])
        same(row["random_sha256"], ref["uniform"]["digest"])
        for method, path in ref["paths"].items():
            same(path, row["paths"][method])
    return report, paths
