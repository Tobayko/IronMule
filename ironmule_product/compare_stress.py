"""Harder, seeded HTTP workloads. Expected answers stay in the comparison client."""
from __future__ import annotations

import random

from ironmule.factual_gate import FactCase

PROTOCOL = "chat-gguf-stress-v1"
CATEGORIES = ("inventory", "routing", "revisions")


def timed_prompts(seed, width, count):
    """Alternate short independent requests with pairs of documents sharing a long prefix."""
    rng = random.Random(seed * 997 + width)
    prompts = []
    for i in range(count):
        if i % 4 == 0:
            rows = [f"Station {j:02d}: {rng.randint(10, 99)} units." for j in range(64)]
            document = f"Survey {seed}-{i}. " + " ".join(rows)
            targets = rng.sample(range(64), 2)
        if i % 2:
            text = f"Task {seed}-{i}. Explain how to calibrate a sensor in four sentences."
        else:
            text = document + f" Compare station {targets[i % 4 // 2]:02d} to the average in four sentences."
        prompts.append(text)
    return prompts


def extra_cases(seed):
    """Six inventory problems and six pairs of near-identical, differently answered documents."""
    rng = random.Random(seed)
    result = []

    def add(category, index, question, value):
        result.append(FactCase(f"{seed}:{category}-{index}", category,
                               question + " Reply with the number only.", str(value)))

    for i in range(6):
        stock, crates, size, shipped = (rng.randint(900, 2000), rng.randint(12, 49),
                                        rng.randint(11, 37), rng.randint(81, 899))
        add("inventory", i, f"Start with {stock} items. Receive {crates} crates of {size} items each. "
            f"Ship {shipped} items. How many items remain?", stock + crates * size - shipped)

    for i in range(0, 6, 2):
        parcels = rng.sample(range(1000, 9999), 24)
        bins = rng.sample(range(100, 999), 24)
        codes = rng.sample(range(10000, 99999), 24)
        routes = [f"Parcel {p} goes to bin {b}." for p, b in zip(parcels, bins, strict=True)]
        labels = [f"Bin {b} has code {c}." for b, c in zip(bins, codes, strict=True)]
        rng.shuffle(labels)
        directory = " ".join(routes + labels)
        for offset, j in enumerate(rng.sample(range(24), 2)):
            add("routing", i + offset, f"{directory} What is the bin code for parcel {parcels[j]}?", codes[j])

        # Each key has an obsolete approval, a current approval and a later draft.
        tickets = rng.sample(range(100, 999), 12)
        values = rng.sample(range(10000, 99999), 3 * len(tickets))
        lines = []
        for revision, status in enumerate(("approved", "approved", "draft")):
            order = list(range(len(tickets)))
            rng.shuffle(order)
            lines.extend(f"Ticket {tickets[j]} {status} {values[3 * j + revision]}." for j in order)
        log = "Oldest to newest. " + " ".join(lines)
        for offset, j in enumerate(rng.sample(range(len(tickets)), 2)):
            add("revisions", i + offset, f"{log} What is the latest approved value for ticket {tickets[j]}?",
                values[3 * j + 1])
    return tuple(result)
