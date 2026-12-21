"""Rank private CUDA probes by the late first tokens seen in paired HTTP trials."""
from __future__ import annotations

import math


def slowest_four(samples):
    """Two width-four waves per probe. The slower repetition must improve too."""
    return max(max(s["p95"][2:4]) for s in samples)


def _narrow(samples, reduce):
    """Keep both repeats of the two-client decode and four-client tail separate."""
    if len(samples) != 2:
        raise ValueError("two local probe repetitions required")
    return (reduce(sum(s["decode"][:2]) / 2 for s in samples),
            reduce(max(s["p95"][2:4]) for s in samples))


def countermap(anchor, samples, controls, existing):
    """Isolate one narrow launch on the locally weaker of two protected workloads.

    An optional control may restore only its own column. Never import a
    cross-host timing or replace a faster measured stripe without a probe.
    """
    current = anchor["stripe_map"]
    costs = _narrow(samples, max)
    refs = _narrow(controls, min)
    risk = [slow / fast for slow, fast in zip(costs, refs, strict=True)]
    for column in sorted(range(2), key=risk.__getitem__, reverse=True):
        test = current.copy()
        test[column] = 0
        if current[column] and any(test) and test not in existing:
            return test
    return None


def protects_narrow(anchor, variant, samples, previous):
    """The isolated column must improve. Neither of the two may regress."""
    changed = [i for i, (a, b) in enumerate(zip(anchor, variant, strict=True)) if a != b]
    if len(changed) != 1 or changed[0] not in (0, 1) or variant[changed[0]] != 0:
        return False
    old, new = _narrow(previous, max), _narrow(samples, max)
    return new[changed[0]] < old[changed[0]] and all(a <= b for a, b in zip(new, old, strict=True))


def _costs(sample):
    mixed = sample["mixed"]
    # Two regular four-client prompts, two complete mixed waves, the two fixed
    # staggered waves, and the extra split learned from actual queue arrivals.
    return (*sample["p95"][2:4], *sample["p95"][-2:],
            *(max(group) for group in mixed["first_ms"]),
            max(mixed["stagger"]["first_ms"]))


def penalty(screen, samples, controls):
    """Give each affected workload weight proportional to its losing HTTP orders.

    Keep prompt boundaries separate. A fast first token for an easy prompt
    cannot erase a slow last arrival for another. Use only observed exposure
    counts from the previous host, never its milliseconds as local controls.
    """
    advice = screen.get("wave", {}).get("tail_advice")
    if advice is None:
        return 0.
    if len(samples) != 2 or len(controls) != 2:
        raise ValueError("two probe repetitions and two local controls required")
    if any(s["mixed"]["stagger"]["split"] != advice["split"] for s in (*samples, *controls)):
        raise ValueError("changed staggered workload")
    trials = zip(*map(_costs, samples), strict=True)
    refs = zip(*map(_costs, controls), strict=True)
    risk = [max(0., math.log(max(observed) / min(reference)))
            for observed, reference in zip(trials, refs, strict=True)]
    if len(risk) != 7:
        raise ValueError("unexpected mixed or four-client coverage")
    return (advice["four_orders"] * max(risk[:2]) + advice["mixed_orders"] * max(risk[2:])) / 2
