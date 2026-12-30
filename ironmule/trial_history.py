"""A bounded response model over complete, matched experiments.

Only costs, conditions and numerical outcomes are retained. The model
forecasts an experiment's incremental value. It has no deployment API.
"""

import json
import math
from dataclasses import asdict, dataclass
from statistics import median

from ._experience_store import DIGEST, encode, sha
from .trial_policy import Trial


def require(ok):
    if not ok:
        raise ValueError("invalid or stale experimental history")


def digest(value):
    return type(value) is str and bool(DIGEST.fullmatch(value))


def integer(value, low, high):
    return type(value) is int and low <= value <= high


@dataclass(frozen=True)
class Conditions:
    sample: str
    group: str
    load: tuple
    unit_ns: int

    def __post_init__(self):
        require(
            digest(self.sample)
            and digest(self.group)
            and type(self.load) is tuple
            and 1 <= len(self.load) <= 16
            and all(type(v) in (float, int) and -1 <= v <= 1 for v in self.load)
            and integer(self.unit_ns, 1, 2**63 - 1)
        )


@dataclass(frozen=True)
class History:
    """Immutable matching set. The caller pins the device, runtime and program order."""

    hardware: str
    design: str
    samples: tuple

    def __post_init__(self):
        require(digest(self.hardware) and digest(self.design))
        require(type(self.samples) is tuple and 2 <= len(self.samples) <= 256)
        ids = set()
        programs = set()
        dimensions = set()
        for row in self.samples:
            require(type(row) is tuple and len(row) == 2)
            task, values = row
            require(
                type(task) is Conditions
                and task.sample not in ids
                and type(values) is tuple
                and 2 <= len(values) <= 32
                and all(type(v) is Trial for v in values)
            )
            ids.add(task.sample)
            programs.add(len(values))
            dimensions.add(len(task.load))
        require(len(programs) == len(dimensions) == 1)

    @property
    def arms(self):
        return tuple(range(1, len(self.samples[0][1]) + 1))

    @property
    def anchor(self):
        """One training-only rule, shared by fixed and adaptive search."""

        def score(i):
            labels = [row[i - 1] for _, row in self.samples]
            return (
                sum(t.success for t in labels),
                median(v.saving for v in labels),
                -sum(t.elapsed for t in labels),
                -i,
            )

        return max(self.arms, key=score)

    def dump(self):
        return encode({"schema": 1, **asdict(self)})

    @staticmethod
    def restore(blob, *, expected, hardware, design):
        require(
            type(blob) is bytes
            and 0 < len(blob) <= 8 << 20
            and digest(expected)
            and sha(blob) == expected
            and digest(hardware)
            and digest(design)
        )
        try:
            root = json.loads(blob)
            require(
                root["hardware"] == hardware
                and root["design"] == design
                and 2 <= len(root["samples"]) <= 256
            )
            rows = tuple(
                (
                    Conditions(c["sample"], c["group"], tuple(c["load"]), c["unit_ns"]),
                    tuple(Trial(**v) for v in outcomes),
                )
                for c, outcomes in root["samples"]
            )
            result = History(hardware, design, rows)
            require(result.dump() == blob)
            return result
        except (ValueError, KeyError, TypeError, OverflowError, RecursionError) as e:
            raise ValueError("invalid experimental state") from e

    def open(self, task, *, hardware, design, mode):
        require(
            type(task) is Conditions
            and hardware == self.hardware
            and design == self.design
            and digest(hardware)
            and digest(design)
            and all(
                task.sample != other.sample and task.group != other.group
                for other, _ in self.samples
            )
            and len(task.load) == len(self.samples[0][0].load)
        )
        return _Search(self, task, mode)


class _Search:
    """Forward-only session. A timeout may never provide a label or be retried."""

    def __init__(self, history, task, mode):
        require(
            type(history) is History
            and type(task) is Conditions
            and mode in ("portfolio", "load", "conditioned", "information")
        )
        self.history = history
        self.task = task
        self.mode = mode
        self._seen = {}
        self._pending = None
        self._closed = False
        self._ceiling = 2**63 - 1
        self._attempts = 32
        self.stop_reason = None

    def _weight(self, c, row):
        if self.mode == "portfolio":
            return 1.0
        distance = math.fsum(
            (x - y) ** 2 for x, y in zip(c.load, self.task.load, strict=True)
        )
        if self.mode != "load":
            for arm, actual in self._seen.items():
                sample = row[arm - 1]
                distance += (
                    4 * min(1.0, abs(sample.saving - actual.saving)) ** 2
                    + min(1.0, abs(sample.worst - actual.worst)) ** 2
                    + float(actual.success != sample.success)
                )
        return 1 / (1 + distance)

    def _estimates(self, arm, weights, last):
        total = math.fsum(weights)

        def avg(values):
            return (
                math.fsum(x * w for x, w in zip(values, weights, strict=True)) / total
            )

        labels = [v[arm - 1] for _, v in self.history.samples]
        gain = [
            max(
                0.0,
                row[arm - 1].reward
                - max((row[j - 1].reward for j in self._seen), default=0.0),
            )
            for _, row in self.history.samples
        ]
        increase = avg(gain)
        uncertainty = math.sqrt(avg((v - increase) ** 2 for v in gain))
        cost = avg(
            v.elapsed / c.unit_ns
            for v, (c, _) in zip(labels, self.history.samples, strict=True)
        )
        probability = avg(float(v.success) for v in labels)
        mean = avg(v.saving for v in labels)
        low = min(mean, avg(v.worst for v in labels))
        effective = total**2 / math.fsum(w * w for w in weights)
        score = increase
        if self.mode == "information":
            # Use uncertainty only while another acquisition remains.
            bonus = 0.0 if last else min(0.05, uncertainty / math.sqrt(effective))
            score = (increase + bonus) / (1 + cost)
        return {
            "saving": mean,
            "worst": low,
            "probability": min(1.0, max(0.0, probability)),
            "uncertainty": uncertainty,
            "expected_gain": increase,
            "effective_rows": effective,
            "expected_cost_fraction": cost,
            "score": score,
        }

    def choose(self, *, remaining_ns, attempts_left):
        require(
            self._pending is None
            and not self._closed
            and integer(remaining_ns, 0, self._ceiling)
            and integer(attempts_left, 0, self._attempts)
        )
        available = [i for i in self.history.arms if i not in self._seen]
        if not available or not remaining_ns or not attempts_left:
            self.stop_reason = "budget" if available else "exhausted"
            self._closed = True
            return None
        weights = [self._weight(c, v) for c, v in self.history.samples]
        scores = {i: self._estimates(i, weights, attempts_left == 1) for i in available}
        if self._seen and all(s["expected_gain"] == 0 for s in scores.values()):
            self.stop_reason = "no_observed_increment"
            self._closed = True
            return None
        if not self._seen:
            selected = self.history.anchor
        else:
            selected = max(available, key=lambda a: (scores[a]["score"], -a))
        self._attempts = attempts_left - 1
        self._pending = selected, remaining_ns
        return selected, scores[selected]

    def feedback(self, arm, label):
        require(
            self._pending is not None and type(arm) is int and arm == self._pending[0]
        )
        if label is None:
            self.stop_reason = "timeout"
            self._closed = True
        else:
            require(type(label) is Trial and label.elapsed <= self._pending[1])
            self._ceiling = self._pending[1] - label.elapsed
            self._seen[arm] = label
        self._pending = None
