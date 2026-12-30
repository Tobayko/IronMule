"""A new set of 35B excerpt inputs with fixed controls and disjoint prompts."""

from ironmule._experience_store import encode, sha

from . import dream_down101_panel as prior
from . import dream_tile_panel as old
from .dream_match import need

router, base, receipt, jobs = old.router, old.base, old.receipt, old.jobs
SEEDS = (102019, 102103, 102217, 102317, 102407, 102533)
FACTS = (("Romania", "Bucharest"), ("Croatia", "Zagreb"))


def tasks():
    for i, seed in enumerate(SEEDS):
        copies, mixed = base._workload(seed)
        for s, task in enumerate(copies[0]):
            if i >= 3:
                answer = " ".join(
                    str(21 + 5 * (i - 3) + s * 3 + j % (i - 2)) for j in range(40)
                )
                task = base.Task(
                    str(seed),
                    task.prompt.removesuffix(task.expected) + answer,
                    answer,
                    base.COPY_LIMIT,
                )
            yield ("copy", s, i), task
        if i < len(FACTS):
            name, answer = FACTS[i]
            text = f"What is the capital city of {name}? Reply with the answer only."
            case = router.prev.FactCase(name, "facts", text, answer)
            yield ("mixed", 0, i), mixed[-1][0]
            yield ("mixed", 1, i), base.Task(name, text, answer, 32, case)


def inputs(tok):
    seen = {
        sha(encode(x))
        for p in (router.prev, router.before, router, old.prev, old, prior)
        for x, _ in p.inputs(tok).values()
    }
    for seed in base.SEEDS:
        copies, mixed = base._workload(seed)
        seen.update(
            sha(encode(router.before.render(tok, t)))
            for wave in copies + mixed
            for t in wave
        )
    panel = {}
    for key, task in tasks():
        x = router.before.render(tok, task)
        y = list(tok.encode(task.expected))
        sig = sha(encode(x))
        need(
            sig not in seen
            and len(x) == router.SIZES[key[0]][key[1]]
            and len(y) >= 2
            and tok.decode(y) == task.expected
            and task.grade(tok.decode(y)),
            "reused or ungraded prompt",
        )
        seen.add(sig)
        panel[key] = x, y
    need(len(panel) == 16, "panel size")
    return panel
