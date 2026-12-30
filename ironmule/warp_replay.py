"""Budget-matched, prequential search for offline compiler studies.

All responses here are structural, including the gate flag. They never reach
the serving policy. Never feed an unqueried compiler result into a feature.
"""

import math
import random
from dataclasses import dataclass

from . import trial_policy
from . import warp_coefficient as space
from ._experience_store import encode, sha

SLOTS = (1, 4, 8)
PREFIX = (0, 8, 16, 31)
RANDOM = 128


def check(ok):
    if not ok:
        raise ValueError("unverified structural replay")


def features(program):
    """These features must exist before the first compile."""
    check(type(program) is space.Program)
    route = 1 if program.segmented else -1
    bits = tuple(1 if (program.mask >> b) & 1 else -1 for b in range(4))
    weight = -program.forecast()["estimated_issue_change"] / 8
    return (
        1,
        route,
        weight,
        route * weight,
        0.25 if program.paired else -0.25,
        *bits,
        *(v * route for v in bits),
        *(a * b / 2 for i, a in enumerate(bits) for b in bits[:i]),
    )


@dataclass(frozen=True)
class Result:
    program: space.Program
    code: str
    base: tuple[int, ...]
    sites: tuple[int, ...]
    extent: int
    registers: int
    veto: tuple[str, ...]

    def __post_init__(self):
        check(
            type(self.program) is space.Program
            and (self.program.mask or self.program.segmented)
        )
        check(
            type(self.code) is str
            and len(self.code) == 64
            and set(self.code) <= set("0123456789abcdef")
        )
        check(
            type(self.base) is type(self.sites) is tuple
            and len(self.base) == len(self.sites) == 1 + int(self.program.paired)
            and all(type(n) is int and 0 < n <= 8192 for n in self.base + self.sites)
        )
        check(
            type(self.extent) is int
            and 0 < self.extent <= 131072
            and type(self.registers) is int
            and 1 <= self.registers <= 255
        )
        check(
            type(self.veto) is tuple
            and all(type(v) is str and v for v in self.veto)
            and self.veto == tuple(sorted(set(self.veto)))
        )
        check(bool(self.veto) or self.benefit > 0)

    @property
    def changes(self):
        return tuple(x - y for x, y in zip(self.base, self.sites, strict=True))

    @property
    def benefit(self):
        return min(self.changes)

    @property
    def utility(self):
        return self.benefit if not self.veto else 0

    @property
    def rank(self):
        return (
            int(bool(self.veto)),
            -self.benefit,
            -sum(self.changes),
            self.extent,
            self.registers,
            self.program.key,
        )

    @property
    def reward(self):
        # Normalize by loop sites. No time, TTFT or service labels.
        return sum(self.changes) / sum(self.base)


def menu(paired):
    check(type(paired) is bool)
    return tuple(
        p
        for p in space.corpus().values()
        if p.paired == paired and (p.mask or p.segmented)
    )


class Planner:
    """Source-only ranking with separate online updates in each fold."""

    def __init__(self, paired):
        self.paired = paired
        self.todo = list(menu(paired))
        self.model = trial_policy.Policy(len(features(self.todo[0])))
        self.known = {}
        self.rows = []
        self.training = 0
        self._pending = None

    def _seen(self, row):
        identity = row.code
        if identity in self.known:
            old = self.known[identity]
            check(
                old.sites == row.sites
                and old.extent == row.extent
                and old.registers == row.registers
            )
            return False
        self.known[identity] = row
        worst = min(d / b for d, b in zip(row.changes, row.base, strict=True))
        response = trial_policy.Trial(
            row.reward, min(row.reward, worst), not row.veto, 1
        )
        self.model.observe(identity, features(row.program), response, max(SLOTS))
        return True

    def train(self, rows):
        check(
            not self.rows
            and not self.training
            and self._pending is None
            and type(rows) is list
            and len(rows) in PREFIX
        )
        expected = menu(not self.paired)[: len(rows)]
        check(
            all(
                type(r) is Result and r.program == p
                for p, r in zip(expected, rows, strict=True)
            )
        )
        for r in rows:
            self._seen(r)
        self.training = len(rows)

    def options(self):
        explore = len(self.rows) == 1 or len(self.rows) == 3
        return {
            p.key: self.model.predict(features(p), explore=explore) for p in self.todo
        }

    def choose(self):
        check(len(self.rows) < max(SLOTS) and self._pending is None)
        scores = self.options()
        # A tie before any labels uses the smaller theoretical issue bound.
        p = min(
            self.todo,
            key=lambda v: (
                -scores[v.key]["score"] if self.known else 0,
                v.forecast()["estimated_issue_change"],
                not v.segmented,
                v.key,
            ),
        )
        self._pending = (p, scores[p.key])
        return p

    def observe(self, row):
        check(
            self._pending is not None
            and type(row) is Result
            and self._pending[0] == row.program
        )
        p, estimate = self._pending
        used = self._seen(row)
        self.rows.append(
            {
                "key": p.key,
                "trained": used,
                "saving": row.reward,
                "admitted": not row.veto,
                "predicted": estimate,
                "error": row.reward - estimate["saving"],
                "brier": (int(not row.veto) - estimate["probability"]) ** 2,
            }
        )
        self.todo.remove(p)
        self._pending = None


def _local(order, labels):
    def coordinate(p):
        return p.mask | (int(p.segmented) << 4)

    if not labels:
        return next(p for p in order if coordinate(p) == 15)
    for result in sorted(labels, key=lambda q: q.rank):
        candidates = [
            p
            for p in order
            if (coordinate(p) ^ coordinate(result.program)).bit_count() == 1
        ]
        if candidates:
            return min(candidates, key=coordinate)
    return order[0]


def paths(training, paired, inspect):
    """The test side is a purchase function, never a bank of future labels."""
    check(
        type(training) is list
        and len(training) == 31
        and [r.program for r in training] == list(menu(not paired))
    )
    group = menu(paired)
    for name in (
        "grid",
        "fixed",
        "local",
        *(f"adaptive_{n}" for n in PREFIX),
        *(f"random_{i}" for i in range(RANDOM)),
    ):
        available = list(group)
        history = []
        policy = None
        slots = max(SLOTS)
        if name == "fixed":
            best = min(training, key=lambda q: q.rank).program
            available = [
                p
                for p in available
                if (p.segmented, p.mask) == (best.segmented, best.mask)
            ]
            slots = 1
        if name.startswith("random_"):
            random.Random(int(name.split("_")[1])).shuffle(available)
        if name.startswith("adaptive_"):
            policy = Planner(paired)
            policy.train(training[: int(name.split("_")[1])])
        for _ in range(slots):
            p = (
                policy.choose()
                if policy
                else _local(available, history)
                if name == "local"
                else available[0]
            )
            check(p in available)
            available.remove(p)
            row = inspect(p)
            check(type(row) is Result and row.program == p)
            history.append(row)
            if policy:
                policy.observe(row)
        yield name, history, policy


def summarize(rows, oracle, quantum):
    out = {}
    for n in SLOTS:
        prefix = rows[:n]
        elected = min(prefix, key=lambda r: r.rank)
        first = next((k for k, r in enumerate(prefix, 1) if r.utility), None)
        out[str(n)] = {
            "ceiling_ns": n * quantum,
            "charged_ns": len(prefix) * quantum,
            "trials": len(prefix),
            "distinct": len({r.code for r in prefix}),
            "useful_at": first,
            "best": elected.program.key if elected.utility else None,
            "benefit": elected.utility,
            "regret": oracle.utility - elected.utility,
        }
    return out


def _means(rolling):
    out = {}
    for k in map(str, SLOTS):
        rows = [s[k] for s in rolling]
        out[k] = {
            "mean": math.fsum(r["benefit"] for r in rows) / len(rows),
            "mean_regret": math.fsum(r["regret"] for r in rows) / len(rows),
            "hits": sum(r["useful_at"] is not None for r in rows),
            "runs": len(rows),
        }
    return out


def compare(results, *, reserve_ns):
    """No training from recompilations of one image and no early budget credit."""
    check(
        type(results) is list
        and len(results) == 62
        and all(type(r) is Result for r in results)
    )
    check(type(reserve_ns) is int and 0 < reserve_ns < 2**58)
    table = {r.program: r for r in results}
    check(set(table) == set(menu(False)) | set(menu(True)))
    sides = {}
    for paired in (False, True):
        training = [table[p] for p in menu(not paired)]
        test = [table[p] for p in menu(paired)]
        check(not {r.code for r in training} & {r.code for r in test})
        oracle = min(test, key=lambda r: r.rank)
        observations = {}
        permutations = []
        for name, run, policy in paths(training, paired, table.__getitem__):
            score = summarize(run, oracle, reserve_ns)
            if name.startswith("random_"):
                permutations.append(score)
                continue
            observations[name] = {
                "scores": score,
                "trace": [r.program.key for r in run],
                "learner": policy.rows if policy else [],
                "state": sha(encode(policy.model.state())) if policy else None,
            }
        baselines = _means(permutations)
        check(len(permutations) == RANDOM)
        sides["paired" if paired else "single"] = {
            "oracle": oracle.utility,
            "case": oracle.program.key if oracle.utility else None,
            "attempts": observations,
            "random": baselines,
            "seed_scores": sha(encode(permutations)),
        }
    return {
        "reserved_ns": reserve_ns,
        "sides": sides,
        "hardware_transfer": False,
        "independent_device_trials": 0,
        "service_gains": None,
        "usd_per_qualified": None,
        "time_to_qualified_ns": None,
        "adopt": False,
        "policy_promoted": False,
    }
