"""Plan a short sequence of isolated experiments from measured trial histories.

The objective is the best passing improvement reachable within a remaining
budget. A rejected experiment may distinguish possible next steps, but
never contributes positive reward. Each decision can look ahead at most
three attempts. No hardware or performance authorization is returned.
"""

from collections import defaultdict
from math import fsum, sqrt

from .trial_history import Conditions, History, integer, require
from .trial_policy import Trial


def _branch(label):
    # Coarse observable categories avoid treating exact timing as an identity.
    if not label.success:
        return 0 if label.saving <= 0 else 1
    return 2 if label.saving < 0.10 else 3


def _estimate(rows, available, depth):
    """Solve a small finite decision tree. A scenario contains a measured
    row, relative weight, remaining ns and the best strictly passing reward.
    Only a purchased label may affect the next branch. The optimizing action
    is shared inside each branch, even for histories with different optima.
    """
    best = (0.0, 0.0, 0.0, 0, 0)
    for arm in available:
        step, success, seconds = [], [], []
        groups = defaultdict(list)
        for history, weight, remaining, incumbent in rows:
            outcome, cost = history[arm - 1]
            seconds.append(weight * min(cost, remaining))
            if cost > remaining:
                continue
            gain = max(0.0, outcome.reward - incumbent)
            step.append(weight * gain)
            if outcome.success:
                success.append(weight)
            if depth > 1 and cost < remaining:
                groups[_branch(outcome)].append(
                    (history, weight, remaining - cost, incumbent + gain)
                )
        rest = tuple(x for x in available if x != arm)
        future = 0.0
        # A category containing a single training row is not a forecast.
        # Pool the whole branch when any child has no replication.
        if rest and groups:
            pools = list(groups.values())
            if min(map(len, pools)) < 2:
                pools = [[v for g in pools for v in g]]
            future = fsum(_estimate(g, rest, depth - 1)[0] for g in pools)
        immediate = fsum(step)
        value = immediate + future
        if value > 0:
            best = max(best, (value, fsum(success), immediate, -fsum(seconds), -arm))
    return best


class Planner:
    """One bounded context. The caller must report cost before the next proposal."""

    def __init__(
        self, history, task, *, hardware, design, attempts, allowance_ns, lookahead=True
    ):
        require(
            type(history) is History
            and type(task) is Conditions
            and type(lookahead) is bool
            and len(history.arms) <= 8
            and integer(attempts, 1, 3)
            and integer(allowance_ns, 1, 2**63 - 1)
        )
        # Centralized history identity, hardware, sample and fold exclusion.
        history.open(task, hardware=hardware, design=design, mode="load")
        self._data = history
        self._task = task
        self._time = allowance_ns
        self._attempts = attempts
        self._plan = lookahead
        self._seen = {}
        self._pending = None
        self._closed = False
        self.stop_reason = None

    def _scenarios(self):
        for context, outcomes in self._data.samples:
            distance = fsum(
                (x - y) ** 2 for x, y in zip(context.load, self._task.load, strict=True)
            )
            for arm, actual in self._seen.items():
                reference = outcomes[arm - 1]
                distance += float(_branch(reference) != _branch(actual))
                distance += min(1.0, abs(reference.worst - actual.worst)) ** 2
                distance += min(1.0, abs(reference.saving - actual.saving)) ** 2
            # Reuse only relative cost. Round up to integer ns on the target.
            history = tuple(
                (
                    v,
                    (v.elapsed * self._task.unit_ns + context.unit_ns - 1)
                    // context.unit_ns,
                )
                for v in outcomes
            )
            yield history, 1.0 / (1 + distance) ** 2

    def choose(self, *, remaining_ns, attempts_left):
        require(
            not self._closed
            and self._pending is None
            and integer(remaining_ns, 0, self._time)
            and integer(attempts_left, 0, self._attempts)
        )
        available = tuple(a for a in self._data.arms if a not in self._seen)
        if not available or not remaining_ns or not attempts_left:
            self.stop_reason = "exhausted" if not available else "budget"
            self._closed = True
            return None
        highest = max((v.reward for v in self._seen.values()), default=0.0)
        rows = [(h, w, remaining_ns, highest) for h, w in self._scenarios()]
        depth = attempts_left if self._plan else 1
        value, hits, gain, _, neg_id = _estimate(rows, available, depth)
        if not neg_id:
            self.stop_reason = "no_supported_improvement"
            self._closed = True
            return None
        which = -neg_id
        total = fsum(r[1] for r in rows)

        def avg(f):
            return fsum(w * f(*h[which - 1]) for h, w, _, _ in rows) / total

        mean = avg(lambda obs, _: obs.saving)
        forecast = {
            "saving": mean,
            "worst": min(mean, avg(lambda obs, _: obs.worst)),
            "probability": min(1.0, hits / total),
            "uncertainty": sqrt(avg(lambda obs, _: (obs.saving - mean) ** 2)),
            "expected_gain": gain / total,
            "effective_rows": total**2 / fsum(r[1] ** 2 for r in rows),
            "expected_cost_fraction": avg(lambda obs, n: n / self._task.unit_ns),
            "horizon": depth,
            "score": value / total,
        }
        self._attempts = attempts_left - 1
        self._time = remaining_ns
        self._pending = which
        return which, forecast

    def feedback(self, arm, label):
        require(not self._closed and type(arm) is int and arm == self._pending)
        if label is None:
            self._time = 0
            self.stop_reason = "timeout"
            self._closed = True
        else:
            require(type(label) is Trial and label.elapsed <= self._time)
            self._time -= label.elapsed
            self._seen[arm] = label
            if not self._time or not self._attempts:
                self.stop_reason = "budget"
                self._closed = True
        self._pending = None
