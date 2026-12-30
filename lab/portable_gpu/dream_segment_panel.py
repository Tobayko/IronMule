"""One sealed segmentation panel with length-matched held-out copy tasks."""

from ironmule._experience_store import encode, sha

from . import dream_router_panel as prev
from .dream_match import need

base = prev.prev.base
SEEDS = (89003, 89119, 89231, 89393)
FACTS = (("Portugal", "Lisbon"), ("Ireland", "Dublin"))
SIZES = (55, 55, 55, 55, 26, 26)
CUTS = (0, 26, 29)
MASKS = (7, 6, 5, 3, 4, 2, 1, 0)


def tasks():
    for i, seed in enumerate(SEEDS):
        copy, mixed = base._workload(seed)
        if i < 2:
            yield mixed[-1][0]
        else:
            answer = (
                " ".join(copy[0][0].expected.split()[:9])
                if i == 2
                else " ".join(["42"] * 9)
            )
            text = (
                "Copy these numbers in the same order. Output only the numbers separated by spaces: "
                + answer
            )
            yield base.Task(str(seed), text, answer, 64)
    for country, answer in FACTS:
        text = f"What is the capital city of {country}? Reply with the answer only."
        question = prev.prev.FactCase(country, "facts", text, answer)
        yield base.Task(country, text, answer, 32, question)


def inputs(tok):
    seen = {
        sha(encode(x))
        for p in (prev.prev, prev.before, prev)
        for x, _ in p.inputs(tok).values()
    }
    for seed in base.SEEDS:
        copies, mixed = base._workload(seed)
        seen.update(
            sha(encode(prev.before.render(tok, t)))
            for wave in copies + mixed
            for t in wave
        )
    panel = {}
    for i, t in enumerate(tasks()):
        x = prev.before.render(tok, t)
        y = list(tok.encode(t.expected))
        sig = sha(encode(x))
        need(
            sig not in seen
            and len(x) == SIZES[i]
            and len(y) >= 2
            and tok.decode(y) == t.expected
            and t.grade(tok.decode(y)),
            "reused or ungraded prompt",
        )
        seen.add(sig)
        panel[i,] = x, y
    return panel


def jobs(probe):
    order = []
    for i, n in enumerate(SIZES):
        masks = MASKS if n == 55 else (7, 0)
        for cut in CUTS if n == 55 else (0,):
            for mask in masks if probe else (7,):
                order.append((i, cut, mask))
    for rep in range(3):
        for key in reversed(order) if rep == 2 else order:
            yield (*key, rep)


def spans(i, cut):
    need(
        type(i) is int
        and 0 <= i < len(SIZES)
        and type(cut) is int
        and cut in CUTS
        and (cut == 0 or SIZES[i] == 55),
        "invalid cut",
    )
    return ((0, cut), (cut, 55 - cut)) if cut else ((0, SIZES[i]),)
