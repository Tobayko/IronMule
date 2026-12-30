"""Fresh unsegmented prompts. Repetitions and slot swaps never expand the sample."""

from ironmule._experience_store import encode, sha

from . import dream_segment_panel as prev
from .dream_match import need

router = prev.prev
base = prev.base
SEEDS = (90001, 90113, 90209, 90337, 90403, 90527)
FACTS = (("Kenya", "Nairobi"), ("Poland", "Warsaw"))
receipt = router.prev.receipt


def _tasks():
    for i, seed in enumerate(SEEDS):
        copies, mixed = base._workload(seed)
        for s, task in enumerate(copies[0]):
            if i >= 3:
                # A shifted distribution without changing the 149-token envelope.
                seq = [str(10 + 10 * i + 2 * s + j % (i - 2)) for j in range(40)]
                answer = " ".join(seq)
                text = task.prompt.removesuffix(task.expected) + answer
                task = base.Task(str(seed), text, answer, base.COPY_LIMIT)
            yield ("copy", s, i), task
        if i < len(FACTS):
            country, answer = FACTS[i]
            text = f"What is the capital city of {country}? Reply with the answer only."
            case = router.prev.FactCase(country, "facts", text, answer)
            yield ("mixed", 0, i), mixed[-1][0]
            yield ("mixed", 1, i), base.Task(country, text, answer, 32, case)


def inputs(tok):
    seen = {
        sha(encode(x))
        for p in (router.prev, router.before, router, prev)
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
    for key, task in _tasks():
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


def jobs(probe):
    order = [("copy", i, i, "stock") for i in range(len(SEEDS))]
    order.extend(("mixed", i, i, "serial") for i in range(len(FACTS)))
    for rep in range(3):
        for key in reversed(order) if rep == 2 else order:
            yield (*key, rep)
