"""Fresh crossed prompts and complementary output requests. No serving path."""

from itertools import product

from ironmule._experience_store import encode, sha

from . import dream_sequence_panel as prev
from .dream_match import need

SEEDS = (87319, 87467)
FACTS = (("Sweden", "Stockholm"), ("Denmark", "Copenhagen"))
SIZES = prev.SIZES
NARROW = ("only0", "only1")


def inputs(tok):
    seen = {sha(encode(x)) for x, _ in prev.inputs(tok).values()}
    for seed in prev.base.SEEDS:
        copies, mixed = prev.base._workload(seed)
        for t in copies[0] + mixed[-1]:
            seen.add(sha(encode(render(tok, t))))
    panel = {}
    for i, seed in enumerate(SEEDS):
        country, expected = FACTS[i]
        prompt = f"What is the capital city of {country}? Reply with the answer only."
        case = prev.FactCase(str(seed), "facts", prompt, expected)
        copies, mixed = prev.base._workload(seed)
        tasks = [
            *copies[0],
            mixed[-1][0],
            prev.base.Task(str(seed), prompt, expected, 32, case),
        ]
        for (mode, stream), task in zip(product(SIZES, range(2)), tasks, strict=True):
            x = render(tok, task)
            y = list(tok.encode(task.expected))
            sig = sha(encode(x))
            need(
                sig not in seen
                and len(x) == SIZES[mode][stream]
                and len(y) >= 2
                and tok.decode(y) == task.expected
                and task.grade(tok.decode(y)),
                "fresh input or grading",
            )
            seen.add(sig)
            panel[mode, stream, i] = (x, y)
    return panel


def render(tok, task):
    return list(
        tok.apply_chat_template(
            [{"role": "user", "content": task.prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )


def reference(mode):
    need(mode in SIZES, "wave")
    return "chunk" if mode == "mixed" else "serial"


def jobs(probe):
    order = []
    for mode in SIZES:
        arms = ["serial"] + (["chunk"] if mode == "mixed" else []) + ["joint", "wide"]
        if probe:
            arms += ["adaptive", *NARROW]
        order.extend(
            (mode, i, j, arm) for i, j, arm in product(range(2), range(2), arms)
        )
    for rep in range(3):
        for key in reversed(order) if rep == 2 else order:
            yield (*key, rep)


def schedule(mode, arm, swap):
    need(arm in (*prev.REFERENCES, "adaptive", "wide", *NARROW), "output treatment")
    base = reference(mode) if arm == "wide" else "adaptive" if arm in NARROW else arm
    for group in prev.schedule(mode, base, swap):
        size = group[0][3]
        policy = 2 if base == "adaptive" and len(group) == 2 else 0
        # The 29-token continuation always keeps its ordinary final output.
        positions = []
        for offset, (s, _, start, _) in enumerate(group):
            end = (offset + 1) * size - 1
            if arm == "wide" and start == 0:
                positions.append(end - 1)
            if start or arm not in NARROW or s == NARROW.index(arm):
                positions.append(end)
        yield group, policy, positions
