"""Causal ordering for experiments with several structural criteria.

A study is the outer validation group. No row enters the historical fit
until every prediction in that group is scored. A purchase can update a
single episode, never another episode from the same validation group.
There is no GPU, deployment, Watcher or budget-control interface here.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, fsum

from ._experience_store import encode, sha
from .trial_forecast import (
    MAX_ARMS,
    MAX_TRIALS,
    MODELS,
    Forecaster,
    Proposal,
    Result,
    distance,
    mix,
)
from .trial_history import digest, integer, require


def weights(losses):
    raw = tuple(exp(-min(16.0, 4 * x)) for x in losses)
    total = fsum(raw)
    return dict(zip(MODELS, (q / total for q in raw), strict=True))


def _advance(losses, updates):
    return tuple(0.875 * old + v for old, v in zip(losses, updates, strict=True))


def _errors(views, values):
    return tuple(views[k].errors(values)["loss"] for k in MODELS)


def _best(candidates, scores):
    return min(candidates, key=lambda i: (-scores[i], i))


@dataclass(frozen=True, slots=True)
class Obligation:
    ordinal: int
    index: int
    source: str
    ticket: str
    forecast: bytes
    reserved_ns: int


class Portfolio:
    def __init__(self, model):
        require(type(model) is Forecaster and not model.rows)
        self.model = model.branch()
        self.studies = frozenset()
        self.losses = (0.0,) * len(MODELS)
        self.state = model.commitment

    def study(self, identity, panels):
        """One meta-update per study. Keep correlated inner arms together."""
        require(
            digest(identity)
            and identity not in self.studies
            and type(panels) is tuple
            and 1 <= len(panels) <= MAX_ARMS
            and all(type(q) is tuple and 1 <= len(q) <= MAX_ARMS for q in panels)
            and len(self.model.rows) + sum(map(len, panels)) <= MAX_TRIALS
        )
        baseline = self.model
        staged = baseline.branch()
        groups = []
        for panel in panels:
            require(
                all(type(r) is Result and r.domain == baseline.domain for r in panel)
            )
            views = [baseline.predict(r.proposal) for r in panel]
            truth = [r.targets(baseline.cap_ns) for r in panel]
            losses = [_errors(v, t) for v, t in zip(views, truth, strict=True)]
            result = []
            for j, name in enumerate(MODELS):
                scores = [v[name].score() for v in views]
                best = _best(range(len(panel)), scores)
                regret = max(v.utility for v in panel) - panel[best].utility
                result.append(
                    0.75 * fsum(row[j] for row in losses) / len(panel) + 0.25 * regret
                )
            groups.append(result)
            for row in panel:
                staged.observe(row)
        means = tuple(fsum(v) / len(groups) for v in zip(*groups, strict=True))
        before = weights(self.losses)
        pending = _advance(self.losses, means)
        after = weights(pending)
        receipt = {
            "before": before,
            "after": after,
            "losses": dict(zip(MODELS, means, strict=True)),
            "panels": len(groups),
            "size": len(staged.rows) - len(baseline.rows),
            "training": baseline.commitment,
            "result": staged.commitment,
            "study": identity,
            "previous": self.state,
        }
        self.state = sha(encode(receipt))
        self.model, self.losses = staged, pending
        self.studies = self.studies | {identity}
        return receipt


class Search:
    """One finite purchase stream. Invalid observations cannot release a slot."""

    STRATEGIES = ("adaptive", "regression", "fixed", "ranking", "grid", "local")

    def __init__(self, history, menu, *, mode, slots, allowance_ns):
        require(
            type(history) is Portfolio
            and type(menu) is tuple
            and 1 <= len(menu) <= MAX_ARMS
            and all(
                type(p) is Proposal and len(p.features) == len(history.model.p)
                for p in menu
            )
            and len({p.source for p in menu}) == len(menu)
            and all(p.source not in history.model.sources for p in menu)
            and type(mode) is str
            and mode in self.STRATEGIES
            and integer(slots, 0, len(menu))
            and integer(allowance_ns, 0, 2**62)
        )
        self.mode = mode
        self.model = history.model.branch()
        self.losses = history.losses
        self.menu = menu
        self.remaining = set(range(len(menu)))
        self.limit = min(
            slots, allowance_ns // self.model.cap_ns, MAX_TRIALS - len(self.model.rows)
        )
        if mode == "fixed":
            self.limit = min(1, self.limit)
        self.entries = ()
        self.pending = None
        self.cancelled = False
        self._views = None
        self.chain = sha(
            encode([history.state, mode, [p.wire() for p in menu], slots, allowance_ns])
        )

    @property
    def paused(self):
        return self.cancelled or len(self.entries) >= self.limit

    def _fixed(self):
        # Commit to one past family by mean realized utility. On a new
        # menu offer its nearest legal analogue, without online feedback.
        if not self.model.rows:
            return 0
        groups = {}
        for p, row in self.model.rows:
            groups.setdefault(p.action, []).append((p, row))

        def mean(records):
            return fsum(row[1] for _, row in records) / len(records)

        group = max(groups.values(), key=mean)
        candidate, _ = max(
            group, key=lambda pair: (pair[1][1], min(pair[1][3:]), -pair[1][2])
        )
        return min(
            self.remaining,
            key=lambda i: (
                self.menu[i].action != candidate.action,
                distance(self.menu[i], candidate),
                i,
            ),
        )

    def _select(self):
        if self.mode == "fixed":
            return self._fixed(), None
        if self.mode == "grid":
            return min(self.remaining), None
        if self.mode == "local":
            if not self.entries:
                return min(self.remaining), None
            parent = max(
                self.entries, key=lambda r: (r.utility, min(r.margins), sum(r.margins))
            )
            return min(
                self.remaining,
                key=lambda i: (distance(parent.proposal, self.menu[i]), i),
            ), None
        weights_now = weights(self.losses)
        candidates = {}
        scores = {}
        adaptive = self.mode == "adaptive"
        for i in sorted(self.remaining):
            p = self.menu[i]
            views = self.model.predict(p)
            trial = (
                views["regression"]
                if self.mode == "regression"
                else mix(weights_now, views)
            )
            novelty = 1.0 / (
                1 + fsum(1 / (1 + distance(r.proposal, p)) for r in self.entries)
            )
            bonus = 0.1 * novelty if adaptive and len(self.entries) in (1, 3) else 0.0
            scores[i] = trial.score(bonus)
            candidates[i] = (views, trial)
        chosen = _best(self.remaining, scores)
        return chosen, candidates[chosen]

    def request(self):
        require(self.pending is None)
        if self.paused:
            return None
        index, selected = self._select()
        forecast = None
        if selected is not None:
            views, estimate = selected
            forecast = {
                "estimate": estimate.wire(),
                "weights": weights(self.losses),
                "models": {k: v.wire() for k, v in views.items()},
            }
        source = self.menu[index].source
        ticket = sha(encode([self.chain, index, source, forecast]))
        self.pending = Obligation(
            len(self.entries),
            index,
            source,
            ticket,
            encode(forecast),
            self.model.cap_ns,
        )
        self._views = selected
        return self.pending

    def cancel(self):
        self.cancelled = True
        self.pending = self._views = None

    def observe(self, ticket, row):
        """One wrong observation terminates this stream. No implicit retry."""
        try:
            require(
                self.pending is not None
                and digest(ticket)
                and self.pending.ticket == ticket
                and type(row) is Result
                and encode(row.proposal.wire())
                == encode(self.menu[self.pending.index].wire())
                and row.domain == self.model.domain
                and row.image not in self.model.images
                and all(r.image != row.image for r in self.entries)
            )
            targets = row.targets(self.model.cap_ns)
            require(len(targets) == len(self.model.center))
            correction = None
            if self._views is not None:
                views, estimate = self._views
                correction = estimate.errors(targets)
                if self.mode in ("adaptive", "regression"):
                    self.model.observe(row)
                    if self.mode == "adaptive":
                        self.losses = _advance(self.losses, _errors(views, targets))
            self.chain = sha(encode([ticket, row.wire(), correction]))
            self.remaining.remove(self.pending.index)
            self.entries += (row,)
            self.pending = self._views = None
            return correction
        except Exception:
            self.cancel()
            raise
