"""Price the next mirrored 35B direct probe using only purchased cells.

Use the existing chronological ensemble as a prior. Conditional correction
is learned on paired residuals, separately for each measurement unit.
Factor distance is an exploration preference, never a latency estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from math import exp, isfinite
from statistics import fmean

import numpy as np

from ironmule._experience_store import encode, sha
from ironmule.resource_roofline import _key

from . import dream_learning as prior

N = len(prior.ALL)
M = len(prior.METRICS)
ACTIVE = (3, 4)
VERSION = "ironmule.conditional-probe/1"


def check(ok):
    if not ok:
        raise ValueError("invalid matched performance design")


def costs(raw):
    check(type(raw) is list and len(raw) == N)
    out = []
    for val in raw:
        check(
            type(val) is str
            and 0 < len(val) <= 32
            and val.isascii()
            and val.count(".") <= 1
            and val.replace(".", "").isdecimal()
        )
        time = Decimal(val)
        check(time > 0 and time < 13_000_000 and time.as_tuple().exponent >= -18)
        out.append(time)
    return tuple(out)


def _rows(hosts):
    check(type(hosts) is list and len(hosts) <= 64)
    rows = []
    for host in hosts:
        check(
            type(host) is dict
            and set(host) == {"blocks", "device", "study"}
            and _key(host["study"])
            and _key(host["device"])
            and type(host["blocks"]) is list
            and len(host["blocks"]) == 3
        )
        rows.append([[p["forward"], p["reverse"]] for p in host["blocks"]])
    for key in ("device", "study"):
        check(len({row[key] for row in hosts}) == len(rows))
    if rows:
        prior.mirror._prepare(rows, set())
    return rows


def _fit(rows):
    base = prior.fit(rows)
    slopes = np.zeros((N, N, M))
    if rows:
        # All hosts have the same number of matched repetitions.
        a, b = (
            np.stack(v)
            for v in zip(
                *[(prior._logs(x), prior._logs(y)) for group in rows for x, y in group],
                strict=True,
            )
        )
        x = a - np.asarray(base["prior"][0])
        y = b - np.asarray(base["prior"][1])
        second = (x * x).sum(axis=0)
        # One average input's energy on this metric as ridge penalty.
        den = second + second[1:].mean(axis=0)
        cov = np.einsum("nik,njk->ijk", x, y)
        np.divide(cov, den[:, None, :], out=slopes, where=den[:, None, :] > 0)
        slopes = np.clip(slopes, -1.0, 1.0)
        slopes[np.arange(N), np.arange(N)] = 0.0
    return base, slopes


def _predict(base, slopes, opened):
    observed = prior._values(opened)
    raw = prior._predict(base, observed)
    first = np.asarray(base["prior"][0])
    # Own observation already enters the ensemble. The anchor residual is zero.
    additional = [slopes[i] * (observed[i] - first[i]) for i in sorted(observed) if i]
    if additional:
        raw += sum(additional) / len(additional)
    check(raw.shape == (N, M) and np.isfinite(raw).all())
    return raw


def _uncertainty(rows):
    if len(rows) < 2:
        return None
    errors = []
    for h, blocks in enumerate(rows):
        base, slopes = _fit(rows[:h] + rows[h + 1 :])
        for x, y in blocks:
            target = prior._logs(y)
            # At the two-action decision point, condition on each possible
            # first intervention once. Never expose the target's own forward row.
            for i in prior.ALL[1:]:
                pred = _predict(base, slopes, {0: x[0], i: x[i]})
                error = np.abs(pred - target)
                error[i] = np.nan
                errors.append(error)
    return np.nanmedian(np.stack(errors), axis=0)


def _distance(i, j):
    x, y = prior.ACTIONS[i], prior.ACTIONS[j]
    return (abs((i // 2) - (j // 2)) / 2 + (x[1] != y[1])) / 2


def _exposure(anchor, log):
    # four_elapsed and mixed_elapsed refer to disjoint waves. Decode/p95
    # occupy the same wall and enter the risk objective only.
    mass = sum(anchor[k] for k in ACTIVE)
    return sum(anchor[k] / mass * (1 - exp(float(log[k]))) for k in ACTIVE)


@dataclass(frozen=True, slots=True)
class Decision:
    source: str
    prior_state: dict
    slopes: np.ndarray
    uncertainty: np.ndarray | None
    price: tuple[float, ...]
    state: str

    def inspect(self):
        return {
            "schema": VERSION,
            "source": self.source,
            "prior": self.prior_state,
            "slopes": self.slopes.tolist(),
            "uncertainty": self.uncertainty.tolist()
            if self.uncertainty is not None
            else None,
            "price": list(self.price),
        }

    def suggest(self, opened):
        check(self.state == sha(encode(self.inspect())) and type(opened) is dict)
        if not opened:
            return {"state": self.state, "next": 0, "choice": None, "permission": False}
        p = _predict(self.prior_state, self.slopes, opened)
        risks = prior._risk(p)
        best = min(float(risks[i]) for i in opened)
        rows = []
        for i in prior.ALL:
            if i in opened:
                continue
            distance = min(_distance(i, j) for j in opened)
            scale = (
                float(max(self.uncertainty[i]))
                if self.uncertainty is not None
                else None
            )
            # Unknown uncertainty uses breadth first, not invented milliseconds.
            explore = distance * (scale if scale is not None else 1.0)
            saving = _exposure(opened[0], p[i])
            utility = max(0.0, best - float(risks[i])) + explore
            score = utility / self.price[i]
            rows.append(
                {
                    "index": i,
                    "factor_distance": distance,
                    "deviation": scale,
                    "worst_log_gap": float(risks[i]),
                    "potential": max(0.0, best - float(risks[i])),
                    "expected_two_group_saving": saving,
                    "cost_ratio": self.price[i],
                    "exploration": explore,
                    "score": score,
                }
            )
        choices = sorted(
            rows,
            key=lambda r: (-r["score"], -r["expected_two_group_saving"], r["index"]),
        )
        witnessed = {i: p[i] for i in sorted(opened)}
        return {
            "state": self.state,
            "observations": sha(encode([[i, opened[i]] for i in sorted(opened)])),
            "next": choices[0]["index"] if choices else None,
            "rows": choices,
            "choice": prior._choice(witnessed),
            "expected": p.tolist(),
            "permission": False,
        }


def fit(hosts):
    training = _rows(hosts)
    base, slopes = _fit(training)
    errors = _uncertainty(training)
    price = (1.0,) * N
    if hosts:
        relative = []
        for host in hosts:
            for block in host["blocks"]:
                t = costs(block["cost"])
                relative.append([float(v / t[0]) for v in t])
        price = tuple(fmean(c) for c in zip(*relative, strict=True))
    check(len(price) == N and all(isfinite(q) and q > 0 for q in price))
    # Never load executable model state. Recreate it from verified observations.
    source = sha(encode([training, [h["device"] for h in hosts], price]))
    fields = source, base, slopes, errors, price
    key = sha(encode(Decision(*fields, "").inspect()))
    slopes.flags.writeable = False
    if errors is not None:
        errors.flags.writeable = False
    return Decision(*fields, key)
