"""Budgeted trial portfolios with group deletion and response feedback.

Apparent value may come from only one historical load. Hold out each whole
group in turn, choose for the weakest remaining estimate, buy one response,
then rebuild the forecast. This is a decision rule for offline comparisons.
No predicted value is evidence of success on the target.
"""

from itertools import permutations
from math import fsum, sqrt

from .trial_history import integer, require
from .trial_tree import Planner


def _result(row, order, budget, best):
    elapsed = 0
    first = None
    gain = 0.0
    for arm in order:
        label, charge = row[arm - 1]
        if charge > budget - elapsed:
            elapsed = budget
            break
        elapsed += charge
        if label.reward > best:
            if first is None:
                first = elapsed
            gain = max(gain, label.reward - best)
    return gain, first, elapsed


def _rank(order, rows, complement, remaining, best):
    benefit = []
    early = []
    spend = []
    hits = []
    immediate = []
    for outcome, weight in rows:
        gain, first, elapsed = _result(outcome, order, remaining, best)
        benefit.append(weight * gain)
        hits.append(weight if first is not None else 0.0)
        early.append(weight * (remaining if first is None else first))
        spend.append(weight * elapsed)
        label, charge = outcome[order[0] - 1]
        immediate.append(
            weight * max(0.0, label.reward - best) if charge <= remaining else 0.0
        )
    # Calculate rather than subtract the deleted contribution. Near-cancellation
    # must not turn a single supporting context into two independent supports.
    floor = min(fsum(benefit[i] for i in ids) / total for ids, total in complement)
    return (
        floor,
        fsum(benefit),
        fsum(hits),
        -fsum(early),
        fsum(immediate),
        -fsum(spend),
        tuple(-v for v in order),
    )


class Coverage(Planner):
    """Plan at most three distinct trials. Every proposal needs its own outcome."""

    def __init__(self, history, task, *, hardware, design, attempts, allowance_ns):
        super().__init__(
            history,
            task,
            hardware=hardware,
            design=design,
            attempts=attempts,
            allowance_ns=allowance_ns,
        )
        require(len(self._data.samples) <= 64)
        self._groups = tuple(c.group for c, _ in history.samples)
        require(len(set(self._groups)) >= 2)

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
        best = max((r.reward for r in self._seen.values()), default=0.0)
        rows = tuple(self._scenarios())
        total = fsum(w for _, w in rows)
        complement = []
        for group in sorted(set(self._groups)):
            ids = [i for i, g in enumerate(self._groups) if g != group]
            complement.append((ids, fsum(rows[i][1] for i in ids)))
        depth = min(len(available), attempts_left)
        score = max(
            _rank(order, rows, complement, remaining_ns, best)
            for order in permutations(available, depth)
        )
        if not score[1]:
            self.stop_reason = "no_supported_improvement"
            self._closed = True
            return None
        order = tuple(-k for k in score[-1])
        arm = order[0]

        def avg(fn):
            return fsum(w * fn(*outcomes[arm - 1]) for outcomes, w in rows) / total

        saving = avg(lambda obs, _: obs.saving)
        estimate = {
            "saving": saving,
            "worst": min(saving, avg(lambda obs, _: obs.worst)),
            "probability": min(1.0, avg(lambda obs, _: float(obs.success))),
            "uncertainty": sqrt(avg(lambda obs, _: (obs.saving - saving) ** 2)),
            "expected_cost_fraction": avg(
                lambda _, charge: charge / self._task.unit_ns
            ),
            "score": score[0],
            "mean_portfolio_gain": score[1] / total,
            "portfolio_hit_probability": score[2] / total,
            "first_gain": score[4] / total,
            "groups": len(complement),
            "plan": list(order),
        }
        self._time = remaining_ns
        self._attempts = attempts_left - 1
        self._pending = arm
        return arm, estimate
