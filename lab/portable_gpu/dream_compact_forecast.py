"""Independent, supplementary forecasts using V455 inputs only.

These checks are registered before any V457 acquisitions. Preflight
verification uses a separate reader and is never an input to prediction.
"""

from itertools import product

from ironmule import trial_factorial as effects
from ironmule import trial_risk as risk
from ironmule._experience_store import encode, sha

from . import dream_compact_book as book
from .dream_match import need

learn = book.contest
audit = book.audit
same = book.same


def predict(raw, data):
    panels, _, _ = book.split(raw, data, 455)
    hw, design, programs = book.identifiers(raw)
    same(programs, effects.identifiers(design))
    targets = []
    for i, k in product(learn.VALID, range(2)):
        task = learn.Load(i, k).task
        refs = tuple(
            sha(encode((audit.check.RELEASE, k, j))) for j in range(audit.SHAPES[k][2])
        )
        targets.append(effects.Target(task, refs))
    plan = effects.freeze(hw, design, panels, tuple(targets))
    register = tuple(risk.Target(t.task, programs, t.references) for t in targets)
    noise = risk.freeze(panels, register, hardware=hw, design=design)
    return plan, noise


def evaluate(study, plan, noise):
    summary, _ = effects.evaluate(study, plan, sha(encode(plan)))
    targets = tuple(
        risk.Target(p.task, p.programs, p.controls) for p in study.validation
    )
    same(
        risk.freeze(
            study.training, targets, hardware=study.hardware, design=study.design
        ),
        noise,
    )
    errors = risk.assess(risk.losses(noise, study.validation))
    need(
        summary["changes"] == 4256
        and summary["responses"] == 256
        and len(summary["effects"]) == 7
        and not summary["activation_allowed"]
        and not summary["g2"]
        and not noise["activation_allowed"],
        "invalid contrast or risk study",
    )
    return summary, errors
