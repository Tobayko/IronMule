"""Fresh crossed tasks for two ablations and a non-cropped 55+55 control."""

from itertools import product

from ironmule._experience_store import encode, sha

from . import dream_output_panel as before
from .dream_match import need

prev = before.prev
SEEDS = (88317, 88471, 88523, 88643)
FACTS = (("Finland", "Helsinki"), ("Belgium", "Brussels"))
SIZES = {**before.SIZES, "equal": (55, 55)}
ARMS = ("stock", "adaptive", "router_only", "adaptive_plus_router")
KEYS = tuple(product(SIZES, range(2), range(2)))


def inputs(tok):
    seen = {
        sha(encode(x)) for base in (prev, before) for x, _ in base.inputs(tok).values()
    }
    for seed in prev.base.SEEDS:
        copies, mixed = prev.base._workload(seed)
        seen.update(sha(encode(before.render(tok, t))) for t in copies[0] + mixed[-1])
    panel = {}
    for i, seed in enumerate(SEEDS[:2]):
        country, expected = FACTS[i]
        prompt = f"What is the capital city of {country}? Reply with the answer only."
        case = prev.FactCase(str(seed), "facts", prompt, expected)
        copies, mixed = prev.base._workload(seed)
        _, other = prev.base._workload(SEEDS[i + 2])
        tasks = [
            *copies[0],
            mixed[-1][0],
            prev.base.Task(str(seed), prompt, expected, 32, case),
            other[0][1],
            other[0][4],
        ]
        for (mode, slot), t in zip(product(SIZES, range(2)), tasks, strict=True):
            x = before.render(tok, t)
            y = list(tok.encode(t.expected))
            sig = sha(encode(x))
            need(
                sig not in seen
                and len(x) == SIZES[mode][slot]
                and len(y) >= 2
                and tok.decode(y) == t.expected
                and t.grade(tok.decode(y)),
                "reused prompt or changed target",
            )
            seen.add(sig)
            panel[mode, slot, i] = x, y
    return panel


def reference(mode):
    need(mode in SIZES, "unsupported wave")
    return "chunk" if mode == "mixed" else "serial"


def jobs(probe):
    order = []
    for mode, i, j in KEYS:
        arms = (
            ["serial"]
            + (["chunk"] if mode == "mixed" else [])
            + list(ARMS if probe else ARMS[:1])
        )
        order.extend((mode, i, j, arm) for arm in arms)
    for rep in range(3):
        for key in reversed(order) if rep == 2 else order:
            yield (*key, rep)


def schedule(mode, arm, swap):
    need(
        mode in SIZES
        and (arm in (*ARMS, "serial") or (arm == "chunk" and mode == "mixed")),
        "treatment",
    )
    n, m = SIZES[mode]
    long = (0, int(swap), 0, n if arm == "serial" else m)
    short = (1, int(not swap), 0, m)
    pair = sorted((long, short), key=lambda r: r[1])
    groups = [pair] if arm in ARMS else [[x] for x in pair]
    if n != m and arm != "serial":
        groups.append([(0, int(swap), m, n - m)])
    for group in groups:
        length = group[0][3]
        actions = ARMS.index(arm) if len(group) == 2 else 0
        yield group, actions, [(i + 1) * length - 1 for i in range(len(group))]
