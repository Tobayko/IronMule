"""Fresh crossed prompts for a private CPU inference-path diagnostic."""

from itertools import product

from ironmule._experience_store import encode, sha
from ironmule.factual_gate import FactCase

from . import dream_prefill_guard as guard
from . import paired_35b as base
from .dream_match import need

p = guard.p
SEEDS = (86217, 86271)
FACTS = (("Norway", "Oslo"), ("Austria", "Vienna"))
SIZES = {"copy": (149, 149), "mixed": (55, 26)}
SERIAL = "serial"
CHUNK = "chunk"
JOINT = "joint"
ARMS = (JOINT, "minimum", "adaptive", "split")
REFERENCES = (SERIAL, CHUNK, JOINT)


def tasks():
    fresh = {}
    for i, seed in enumerate(SEEDS):
        country, answer = FACTS[i]
        prompt = f"What is the capital city of {country}? Reply with the answer only."
        question = FactCase(str(seed), "facts", prompt, answer)
        copies, questions = base._workload(seed)
        fresh["copy", 0, i], fresh["copy", 1, i] = copies[0]
        fresh["mixed", 0, i] = questions[-1][0]
        fresh["mixed", 1, i] = base.Task(str(seed), prompt, answer, 32, question)
    return fresh


def inputs(tok):
    def render(task):
        return list(
            tok.apply_chat_template(
                [{"role": "user", "content": task.prompt}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )

    seen = set()
    for seed in base.SEEDS:
        copies, mixed = base._workload(seed)
        seen.update(sha(encode(render(t))) for t in copies[0] + mixed[-1])
    panel = {}
    for key, task in tasks().items():
        wave, slot, _ = key
        x = render(task)
        y = list(tok.encode(task.expected))
        sig = sha(encode(x))
        need(
            sig not in seen
            and len(x) == SIZES[wave][slot]
            and len(y) >= 2
            and tok.decode(y) == task.expected
            and task.grade(tok.decode(y)),
            "reused or changed input",
        )
        seen.add(sig)
        panel[key] = (x, y)
    return panel


def receipt(panel):
    return [
        {
            "case": list(k),
            "lengths": [len(x), len(y)],
            "prompt": sha(encode(x)),
            "answer": sha(encode(y)),
        }
        for k, (x, y) in sorted(panel.items())
    ]


def jobs(probe):
    order = []
    for mode in SIZES:
        for i, j in product(range(2), repeat=2):
            arms = (
                [SERIAL]
                + ([CHUNK] if mode == "mixed" else [])
                + list(ARMS if probe else (JOINT,))
            )
            order.extend((mode, i, j, arm) for arm in arms)
    for rep in range(3):
        for key in order[::-1] if rep == 2 else order:
            yield (*key, rep)


def schedule(mode, arm, swap):
    """Call groups contain logical stream, physical sequence, position, length."""
    need(
        mode in SIZES
        and arm in (*REFERENCES, *ARMS)
        and (mode == "mixed" or arm != CHUNK),
        "unknown treatment",
    )
    n, m = SIZES[mode]
    long = (0, int(swap), 0, n if arm == SERIAL else m)
    short = (1, int(not swap), 0, m)
    pair = sorted((long, short), key=lambda r: r[1])
    calls = [[x] for x in pair] if arm in (SERIAL, CHUNK) else [pair]
    if n != m and arm != SERIAL:
        calls.append([(0, int(swap), m, n - m)])
    return calls


def paired(panel, mode, i, j):
    return [panel[mode, 0, i], panel[mode, 1, j]]
