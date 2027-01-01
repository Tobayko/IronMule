"""AG10: the IronMule agent inside the ggml engine -- it learns online, dreams, and switches the engine's configuration.

The ggml engine (`ggml_engine.py`) serves a GGUF with llama.cpp's kernels. Which configuration serves best -- how many
sequences run at once, an 8-bit or a 16-bit KV cache, and so which width fits beside the model -- depends on the
machine and on the traffic. SEQ1 chose the width once, at full load, by a fixed doubling rule. This agent chooses it
the way the project's main goal asks (BACKLOG, "The main goal"): it decides in microseconds, learns while it serves,
and serves only configurations that passed the quality gate on this machine.

* **World model, learned online.** Per configuration, a step's seconds are linear in what the step carries:
  `a + b * decode rows + c * prompt tokens / 1000 + d * attended KV tokens / 1000`, fitted by recursive least squares
  with forgetting (the AG1 `_RLS`) from every step the engine serves. The start values come from the engine's own
  measurement at one row and at full load (`ggml_engine.measure_widths`).
* **Traffic memory.** Every finished request leaves (gap since the previous arrival, prompt tokens, answer tokens);
  no text. Persisted per machine, model and engine version.
* **Dreaming.** While the engine is idle the agent replays windows of recorded traffic (gaps scaled by 0.5-1.5, as
  AG1 does) through a simulation of the engine's continuous batching -- prompts join a running step, one call per
  step, a finished request frees its sequence -- priced by each configuration's world model, with common random
  windows for all configurations. Objective (owner, 2026-11-03): tokens per second first, and the mean first-token
  time no worse than the incumbent's (tolerance `TTFT_TOLERANCE`).
* **Policy improvement and its guard.** A candidate replaces the incumbent only when the bootstrap lower bound
  (2.5 %) of its dreamed tokens-per-second gain over the windows is above `MARGIN` and its first tokens are not
  later. The switch happens in an idle spell (the context is rebuilt on the loaded model). After it, the live steps
  keep updating the candidate's world model; when a re-dream on the corrected model no longer shows a gain above
  zero, the agent reverts. Real busy windows of similar shape can withdraw a slower trial earlier and suppress
  retry on that traffic only. The original full-window dream rejection stays in place for this binding (retry after
  `RETRY_AFTER` new requests, since traffic can change). Every decision and its reason is in `status()`.
* **Decisions in microseconds.** The hot path reads one attribute (`current`) and appends one tuple per step; the
  least-squares updates and every simulation run in the idle thread.

Configurations differ in arithmetic only where the quality gate let them (an 8-bit KV cache serves only after it
passed `ggml_engine.gate` within the owner's bound); this module never widens what the gate allowed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import statistics
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Iterable, NamedTuple, Sequence

from ironmule_product import learning_store

VERSION = 3  # authenticate decisions separately from portable traffic hints
MEMORY = 4096  # recorded arrivals kept
MAX_BUFFERED_STEPS = 65536  # one bounded interval between idle spells, plus one overflow sentinel
WINDOW = 32  # arrivals per dreamed window
WINDOWS = 48  # dreamed windows per decision
MIN_ARRIVALS = 48  # dream only with this much recorded traffic
MARGIN = 0.03  # a switch needs a 2.5 % bound of the dreamed gain above 3 %
TTFT_TOLERANCE = 1.02  # mean first token at most 2 % later than the incumbent's
RETRY_AFTER = 512  # a rejected candidate may be dreamed again after this many new requests
FORGET = 0.995
RECENT = 256  # arrivals that count as the current traffic
LIVE_MIN = 200  # live steps before a configuration is priced by its own live model
FACTOR_MIN = 20  # live steps before its own live factor prices it
MIN_LIVE_WINDOW = 8  # completed requests with engine timestamps before a trial may be withdrawn early
LIVE_RATE_FLOOR = 0.85  # tolerate noise between comparable real windows from different times
LIVE_TTFT_CEILING = 1.25
LIVE_WINDOWS = 128  # recent on-machine samples retained across idle spells and restarts
FEATURES = 4  # 1, decode rows, prompt tokens / 1000, attended KV tokens / 1000


class StepCost:
    """Recursive least squares for one configuration's step seconds; see the module docstring."""

    def __init__(self, theta: Sequence[float], spread: float = 1.0):
        self.theta = [float(v) for v in theta]
        self.spread = float(spread)
        self.p = [[self.spread if i == j else 0.0 for j in range(FEATURES)] for i in range(FEATURES)]
        self.n = 0

    @staticmethod
    def features(rows: int, prompt: int, kv: int) -> list[float]:
        return [1.0, float(rows), prompt / 1000.0, kv / 1000.0]

    def predict(self, rows: int, prompt: int, kv: int) -> float:
        x = self.features(rows, prompt, kv)
        return max(1e-5, sum(t * v for t, v in zip(self.theta, x)))

    def update(self, rows: int, prompt: int, kv: int, seconds: float) -> None:
        x = self.features(rows, prompt, kv)
        px = [sum(self.p[i][j] * x[j] for j in range(FEATURES)) for i in range(FEATURES)]
        denominator = FORGET + sum(x[i] * px[i] for i in range(FEATURES))
        if denominator <= 0 or not math.isfinite(seconds):
            return
        gain = [v / denominator for v in px]
        error = seconds - sum(t * v for t, v in zip(self.theta, x))
        theta = [t + g * error for t, g in zip(self.theta, gain)]
        p = [[(self.p[i][j] - gain[i] * px[j]) / FORGET for j in range(FEATURES)] for i in range(FEATURES)]
        p = [[(p[i][j] + p[j][i]) / 2 for j in range(FEATURES)] for i in range(FEATURES)]
        if not all(math.isfinite(v) for v in theta + [v for row in p for v in row]) or any(
                p[i][i] <= 0 for i in range(FEATURES)):
            self.p = [[self.spread if i == j else 0.0 for j in range(FEATURES)] for i in range(FEATURES)]
            return
        cap = [min(1.0, math.sqrt(self.spread / p[i][i])) for i in range(FEATURES)]  # variance at most its start
        self.p = [[p[i][j] * cap[i] * cap[j] for j in range(FEATURES)] for i in range(FEATURES)]
        self.theta, self.n = theta, self.n + 1

    def to_json(self) -> dict[str, Any]:
        return {"theta": self.theta, "p": self.p, "n": self.n, "spread": self.spread}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "StepCost":
        model = cls(data["theta"], data.get("spread", 1.0))
        model.p, model.n = [[float(v) for v in row] for row in data["p"]], int(data.get("n", 0))
        if (len(model.theta) != FEATURES or len(model.p) != FEATURES or any(len(row) != FEATURES for row in model.p)
                or not all(math.isfinite(x) for x in model.theta)
                or not all(math.isfinite(x) for row in model.p for x in row)
                or any(row[i] <= 0 for i, row in enumerate(model.p))
                or model.n < 0 or not _positive_seconds(model.spread)):
            raise ValueError("invalid step cost model")
        return model

    @classmethod
    def from_measurement(cls, width: int, step_one: float, step_full: float, prefill_per_1k: float,
                         kv_per_1k: float = 0.0) -> "StepCost":
        """Start values from the engine's own measurement: one row and `width` rows at a short context, and what a
        full step paid per thousand attended KV tokens at a longer one."""
        per_row = max(0.0, (step_full - step_one) / max(1, width - 1))
        return cls([max(1e-5, step_one - per_row), per_row, max(0.0, prefill_per_1k), max(0.0, kv_per_1k)])


class Scaled:
    """A start model times the machine factor: how a configuration that has not served enough is priced."""

    def __init__(self, base: StepCost, factor: float):
        self.base, self.factor = base, factor

    def predict(self, rows: int, prompt: int, kv: int) -> float:
        return self.base.predict(rows, prompt, kv) * self.factor


# --- the engine, simulated ---------------------------------------------------------------------------------------------

def simulate(cost: StepCost, width: int, arrivals: Sequence[tuple], seq_ctx: int = 2048,
             trace: list[tuple[int, int, int, float]] | None = None, *, start_delay_s: float = 0.0) -> dict[str, float]:
    """The engine's continuous batching on `arrivals` [(time, prompt tokens, answer tokens[, prompt tokens computed])],
    priced by `cost` (a prompt's kept prefix costs no prefill but is attended to): in each
    step every waiting request that has arrived takes a free sequence and its prompt goes into the step's one call
    (up to `seq_ctx` prompt tokens, at least one prompt), every running request gets one token, a finished request
    frees its sequence. Returns tokens, seconds from the first arrival to the last token, and mean first-token time."""
    pending = sorted((a[0], a[1], a[2], a[3] if len(a) > 3 else a[1]) for a in arrivals)
    i, now, free = 0, (pending[0][0] if pending else 0.0) + start_delay_s, width
    waiting: deque[tuple[float, int, int, int]] = deque()
    active: list[list[float]] = []  # [remaining tokens, context tokens]
    tokens, ttft = 0, []
    while i < len(pending) or waiting or active:
        while i < len(pending) and pending[i][0] <= now:
            waiting.append(pending[i])
            i += 1
        if not waiting and not active:
            now = pending[i][0]
            continue
        joined, prompt = [], 0
        while waiting and free and (not joined or prompt + waiting[0][3] <= seq_ctx):
            request = waiting.popleft()
            joined.append(request)
            prompt += request[3]
            free -= 1
        if not joined and not active:  # nothing fits until something frees (cannot happen with width >= 1)
            now = pending[i][0] if i < len(pending) else now + 1e-3
            continue
        kv = int(sum(a[1] for a in active))
        seconds = cost.predict(len(active), prompt, kv)
        now += seconds
        if trace is not None:
            trace.append((len(active), prompt, kv, seconds))
        survivors = []
        for job in active:
            job[0] -= 1
            job[1] += 1
            tokens += 1
            if job[0] > 0:
                survivors.append(job)
            else:
                free += 1
        for arrived, prompt_tokens, answer, _ in joined:
            ttft.append(now - arrived)
            tokens += 1
            if answer > 1:
                survivors.append([answer - 1, prompt_tokens + 1])
            else:
                free += 1
        active = survivors
    span = max(1e-9, now - (pending[0][0] if pending else 0.0))
    return {"tokens": tokens, "seconds": span, "tok_s": tokens / span,
            "ttft": sum(ttft) / len(ttft) if ttft else 0.0}


def workload_profile(rows: Sequence[tuple]) -> tuple[float, float, float, float]:
    """Mean prompt work, uncached prompt work, answer length and within-block arrival spacing."""
    return (statistics.fmean(row[1] for row in rows),
            statistics.fmean(row[3] if len(row) > 3 else row[1] for row in rows),
            statistics.fmean(row[2] for row in rows),
            statistics.fmean(row[0] for row in rows[1:]) if len(rows) > 1 else 0.0)


def _sessions(memory: Sequence[tuple]) -> list[tuple[int, int]]:
    """Half-open runs of observations on one clock. A fifth field marks a restart."""
    starts = [0] + [i for i, row in enumerate(memory) if i and len(row) == 5 and row[4] is True]
    return list(zip(starts, [*starts[1:], len(memory)]))


def _enough_traffic(memory: Sequence[tuple]) -> bool:
    if len(memory) < MIN_ARRIVALS:
        return False
    sizes = [end - start for start, end in _sessions(memory)]
    return sizes[-1] >= WINDOW and sum(n for n in sizes if n >= WINDOW) >= MIN_ARRIVALS


def matching_windows(memory: Sequence[tuple], size: int) -> list[int]:
    """Find independently recorded, disjoint blocks similar to the latest stable load."""
    if size < MIN_LIVE_WINDOW or len(memory) < 4 * size:
        return []
    recent = len(memory) - size
    target = workload_profile(memory[recent:])
    starts = [stop - size for begin, end in reversed(_sessions(memory))
              for stop in range(end, begin + size - 1, -size)]
    if not starts or starts[0] != recent:
        return []
    matched = []
    for start in starts:
        other = workload_profile(memory[start:start + size])
        # A twofold change in any work dimension is a different regime. Smooth sub-ms arrivals.
        if all(max(a + floor, b + floor) <= 2 * min(a + floor, b + floor)
               for a, b, floor in zip(target, other, (1, 1, 1, 0.001))):
            matched.append(start)
    if len(matched) < 4 or matched[1] != recent - size or len(matched) == len(starts):
        return []
    return matched


def windows(memory: Sequence[tuple[float, int, int]], rng: random.Random, count: int = WINDOWS,
            size: int = WINDOW, *, matched: Sequence[int] = ()) -> list[list[tuple[float, int, int]]]:
    """Windows of `size` consecutive recorded arrivals, gaps scaled by one factor in 0.5-1.5 per window; three in four
    start among the last `RECENT` arrivals, so a change in the traffic shows in the dream soon after it happens."""
    out = []
    if not memory:
        return []
    sessions = _sessions(memory)
    # A trial's new observations can be shorter than a full window. Never extend one
    # with a different process's traffic or treat an unobserved gap as zero seconds.
    starts = [i for begin, end in sessions for i in range(begin, end - size + 1)]
    if not starts:
        if len(sessions) > 1:
            return []
        starts = [0]
    if matched:
        allowed = set(starts)
        matched = [i for i in matched if i in allowed]
    recent = starts[-RECENT:]
    for _ in range(count):
        if rng.random() < 0.75:
            start = rng.choice(matched or recent)
        else:
            start = rng.choice(starts)
        factor, t, window = rng.uniform(0.5, 1.5), 0.0, []
        for row in memory[start:start + size]:
            gap, prompt, answer = row[:3]
            t += gap * factor
            computed = int(row[3]) if len(row) > 3 else int(prompt)
            window.append((t, max(1, int(prompt)), max(1, int(answer)), max(1, min(int(prompt), computed))))
        out.append(window)
    return out


def dream(configs: dict[str, dict[str, Any]], costs: dict[str, StepCost], incumbent: str,
          memory: Sequence[tuple[float, int, int]], rng: random.Random, resamples: int = 1000, *,
          switch_costs: dict[str, tuple[float | None, float | None]] | None = None,
          window_size: int = WINDOW) -> dict[str, Any]:
    """Every configuration on the same windows; per candidate the mean relative tokens-per-second gain over the
    incumbent with a bootstrap 2.5 % bound, and its mean first-token ratio. Optional local rebuild times
    charge entry at the first arrival and reserve a return after the sampled window."""
    matched = matching_windows(memory, window_size)
    sampled = windows(memory, rng, size=window_size, matched=matched)
    if not sampled:
        return {"windows": 0, "window_requests": window_size, "matched_history_windows": 0, "candidates": {}}
    runs = {}
    for name, config in configs.items():
        enter, leave = (switch_costs or {}).get(name, (None, None))
        rows = [simulate(costs[name], int(config["seqs"]), w, int(config.get("seq_ctx", 2048)), start_delay_s=enter or 0.0)
                for w in sampled]
        if leave:
            # Reserve one restoration after this finite traffic window. It adds no
            # delay to first tokens already delivered within the window.
            for row in rows:
                row["tok_s"] = row["tokens"] / (row["seconds"] + leave)
        runs[name] = rows
    base = runs[incumbent]
    out: dict[str, Any] = {"windows": len(sampled), "window_requests": window_size,
                           "matched_history_windows": len(matched), "candidates": {}}
    if switch_costs is not None:
        out["switch_costs_s"] = {name: {"enter": enter, "return": leave}
                                 for name, (enter, leave) in switch_costs.items()}
    for name, rows in runs.items():
        gains = [r["tok_s"] / b["tok_s"] - 1.0 for r, b in zip(rows, base)]
        boots = sorted(sum(gains[rng.randrange(len(gains))] for _ in gains) / len(gains) for _ in range(resamples))
        ttft_b = sum(b["ttft"] for b in base) / len(base)
        ttft_c = sum(r["ttft"] for r in rows) / len(rows)
        out["candidates"][name] = {"gain": sum(gains) / len(gains), "low": boots[int(0.025 * resamples)],
                                   "ttft_ratio": (ttft_c / ttft_b) if ttft_b > 0 else 1.0,
                                   "tok_s": sum(r["tok_s"] for r in rows) / len(rows)}
    return out


# --- the agent ---------------------------------------------------------------------------------------------------------

class _Completion(NamedTuple):
    config: str
    arrival: float
    first: float
    end: float
    prompt: int
    computed: int
    answer: int


class GgmlAgent:
    """See the module docstring. `configs`: name -> {"seqs", "settings", "seq_ctx", and the measured "step_one",
    "step_full", "prefill_per_1k"}; every configuration here has passed the quality gate."""

    def __init__(self, root: str | Path | None, binding: dict[str, Any], configs: dict[str, dict[str, Any]],
                 incumbent: str, seed: int = 0, *, shared_cap: int | None = None, price_switches: bool = False):
        if incumbent not in configs:
            raise ValueError("the incumbent must be one of the configurations")
        self.configs = {k: dict(v) for k, v in configs.items()}
        self.binding = dict(binding)
        self.price_switches = price_switches is True and bool(binding.get("gpu_layers"))
        state_key = [binding, sorted(configs), VERSION]
        if self.price_switches:
            state_key.append("priced-width-diagnostic-v1")
        key = hashlib.sha256(json.dumps(state_key, sort_keys=True).encode()).hexdigest()[:20]
        self.incumbent = incumbent
        self.path = self._traffic_path = None
        self._receipt = None
        self._traffic_saved = 0
        self.persistence = "disabled" if root is None else "new"
        self.save_error = False
        if root is not None:
            folder = Path(root) / "ggml-agent" / learning_store.FOLDER
            # A familiar name is not proof of the same width, pool, quality settings or calibration.
            scope = hashlib.sha256(json.dumps([configs, shared_cap, incumbent], sort_keys=True).encode()).hexdigest()
            self.path = folder / f"{key}-{scope[:20]}.json"
            self._traffic_path = folder / f"traffic-{key}.json"
        self.costs = {name: StepCost.from_measurement(int(c["seqs"]), float(c["step_one"]), float(c["step_full"]),
                                                      float(c.get("prefill_per_1k", 0.0)), float(c.get("kv_per_1k", 0.0)))
                      for name, c in configs.items()}
        # the startup measurement's points, folded in at every idle call: live steps of one kind of traffic (all rows
        # busy at long contexts) cannot tell rows from attended tokens apart, and without these points a model fitted
        # there drifts where it has seen nothing (AG10 S, run 1: no way back to flash attention for short chats)
        self.anchors = {name: anchors_of(c) for name, c in configs.items()}
        # each configuration's start model alone (anchors only), and how the live machine compares with it: a model
        # fitted on live steps against one fitted on the startup measurement compares two machines, not two
        # configurations (seen live on 2026-11-13: the measured ones looked 8 % cheaper). A configuration with fewer
        # than LIVE_MIN live steps is priced as its start model times the factor the served ones show.
        self.base = {}
        for name, points in self.anchors.items():
            model = StepCost(self.costs[name].theta)
            for _ in range(40):
                for rows, prompt, kv, seconds in points:
                    model.update(rows, prompt, kv, seconds)
            self.base[name] = model
        self.live = {name: 0 for name in configs}
        self.factors = {name: 1.0 for name in configs}  # live seconds over the start model's, per configuration
        self.memory: deque[tuple] = deque(maxlen=MEMORY)
        self.current = incumbent  # the hot path reads this
        self.trial: dict[str, Any] | None = None  # previous width, start request and prior step count
        self.rejected: dict[str, int] = {}  # name -> request count at rejection
        self.requests = 0
        self.switch_seconds: dict[str, dict[str, float]] = {}
        # A new scope may use old traffic as a hint only, without any serving or timing state.
        self.switch_scope = {"shared_cap": shared_cap, "configs": {
            name: [c["seqs"], c.get("seq_ctx", 2048), c.get("settings") or {}] for name, c in configs.items()}}
        self.history: list[dict[str, Any]] = []
        self.pending_switch: str | None = None
        self.recovery: dict[str, Any] | None = None
        self.observations: deque[dict[str, Any]] = deque(maxlen=LIVE_WINDOWS)
        self._completed: deque[_Completion] = deque(maxlen=MEMORY)
        self._steps: deque[tuple[str, int, int, int, float]] = deque(maxlen=MAX_BUFFERED_STEPS + 1)
        self.incomplete_intervals = 0
        self._incomplete = False
        self._last_arrival: float | None = None
        self._lock = threading.Lock()
        self._rng = random.Random(seed)
        self._load()

    # hot path ---------------------------------------------------------------------------------------------------------
    def observe_step(self, rows: int, prompt: int, kv: int, seconds: float) -> None:
        with self._lock:
            self._steps.append((self.current, rows, prompt, kv, seconds))

    def observe_request(self, arrived: float, prompt: int, answer: int, computed: int | None = None,
                        *, first: float = 0.0, finished: float = 0.0) -> None:
        """One finished request: when it arrived, its prompt and answer length, and how many prompt tokens were
        computed (the rest came from a kept prefix)."""
        with self._lock:
            restarted = self._last_arrival is None and self.requests > 0
            gap = 0.0 if self._last_arrival is None else max(0.0, arrived - self._last_arrival)
            self._last_arrival = arrived if self._last_arrival is None else max(self._last_arrival, arrived)
            computed = int(prompt if computed is None else computed)
            self.memory.append((gap, int(prompt), int(answer), computed) + ((True,) if restarted else ()))
            self._completed.append(_Completion(self.current, arrived, first, finished, prompt, computed, answer))
            self.requests += 1

    # idle work --------------------------------------------------------------------------------------------------------
    def learn(self) -> int:
        """Fold the buffered steps into the world models; returns how many."""
        with self._lock:
            steps, self._steps = self._steps, deque(maxlen=MAX_BUFFERED_STEPS + 1)
        # A partial interval is never a sample of the whole burst. Validate before mutating any fit.
        self._incomplete = len(steps) > MAX_BUFFERED_STEPS or any(
            name not in self.costs or not _positive_seconds(seconds)
            or any(type(n) is not int or not 0 <= n < 2**53 for n in (rows, prompt, kv))
            or not (rows or prompt) for name, rows, prompt, kv, seconds in steps)
        if self._incomplete:
            self.incomplete_intervals += 1
            return 0
        for name, rows, prompt, kv, seconds in steps:
            if name in self.costs and (rows or prompt):
                self.costs[name].update(rows, prompt, kv, seconds)
                self.live[name] += 1
                expected = self.base[name].predict(rows, prompt, kv)
                if expected > 0 and seconds > 0:  # in log space, a step at a time
                    rate = 0.2 if self.live[name] <= 10 else 0.02
                    self.factors[name] = math.exp((1 - rate) * math.log(self.factors[name])
                                                  + rate * math.log(seconds / expected))
        for name, points in self.anchors.items():
            for rows, prompt, kv, seconds in points:
                self.costs[name].update(rows, prompt, kv, seconds)
        return len(steps)

    def _record_window(self, completed: deque[_Completion]) -> dict[str, Any] | None:
        """Keep recent engine-level outcomes with similar concurrency and prompt/answer work comparable.
        A window is one uninterrupted busy period between two idle calls. Ignore absent timestamps,
        mixed configurations and one-off requests; none of these can withdraw a trial early."""
        if len(completed) < MIN_LIVE_WINDOW or len(completed) == MEMORY:
            return None
        if any(row.config != self.current or not 0 < row.arrival <= row.first <= row.end or not math.isfinite(row.end)
               for row in completed):
            return None
        span = max(row.end for row in completed) - min(row.arrival for row in completed)
        if span <= 0:
            return None
        # Per-window token means and upper-quartile prompt size distinguish short, document and
        # mixed traffic, including cache reuse. Geometric bins tolerate small changes in lengths.
        prompts = sorted(row.prompt for row in completed)
        shape = (len(completed), statistics.mean(prompts), prompts[3 * len(prompts) // 4],
                 statistics.mean(row.computed for row in completed), statistics.mean(row.answer for row in completed))
        scope = [round(math.log2(max(1, v))) for v in shape]
        # The worker can admit an entire burst together, or the same number one by one. Keep
        # these arrival patterns apart; all sub-10ms median gaps share the burst bin.
        arrivals = sorted(row.arrival for row in completed)
        median_gap = statistics.median(b - a for a, b in zip(arrivals, arrivals[1:]))
        scope.append(round(math.log2(max(1, median_gap / 0.010))))
        sample = {"scope": scope, "config": self.current, "requests": self.requests,
                  "tok_s": sum(row.answer for row in completed) / span,
                  "ttft": statistics.mean(row.first - row.arrival for row in completed)}
        self.observations.append(sample)
        return sample

    def _observed_regression(self, scope: list[int], candidate: str, reference: str) -> dict | None:
        """Withdraw a trial or suppress a retry on a matching recent workload. Observations cannot promote."""
        recent = [w for w in self.observations if w["scope"] == scope
                  and self.requests - w["requests"] <= RETRY_AFTER]
        groups = [[w for w in recent if w["config"] == c][-3:] for c in (candidate, reference)]
        if not all(groups):
            return None
        current, base = groups
        rate = statistics.median(w["tok_s"] for w in current) / statistics.median(w["tok_s"] for w in base)
        ttft = statistics.median(w["ttft"] for w in current) / max(1e-6, statistics.median(w["ttft"] for w in base))
        if rate >= LIVE_RATE_FLOOR and ttft <= LIVE_TTFT_CEILING:
            return None
        return {"scope": scope, "rate_ratio": rate, "ttft_ratio": ttft,
                "candidate_windows": len(current), "reference_windows": len(base)}

    def _insufficient(self, reason: str) -> str | None:
        """A missing measurement can stop a trial but cannot count as a measured regression."""
        safe = (self.trial or {}).get("from") or (self.recovery or {}).get("serving") or self.current
        self.recovery = {"serving": safe, "since": self.requests, "scope": None, "matching": 0}
        self.trial = None
        self.pending_switch = safe if safe != self.current else None
        self._remember({"at": time.time(), "requests": self.requests, "incumbent": self.current, "reason": reason,
                        "action": "revert" if self.pending_switch else "stay", "to": safe})
        return self.pending_switch

    def flush(self) -> None:
        """Graceful shutdown under the run lock. No simulated window, decision or promotion."""
        if self.path is None or not (self._completed or self._steps or self.save_error):
            return
        if self._steps:
            self.learn()
            if self._incomplete:
                self._insufficient("incomplete step observations")
                self._completed.clear()
                return
        self._record_window(self._completed)
        self._completed.clear()
        self._save()

    def idle(self) -> str | None:
        """Learn, dream, and decide. Returns a configuration to switch to, or None."""
        self.learn()
        with self._lock:
            memory = list(self.memory)
            completed, self._completed = self._completed, deque(maxlen=MEMORY)
        if self._incomplete:
            return self._insufficient("incomplete step observations")
        sample = self._record_window(completed)
        if not completed and self.recovery is not None and self.current == self.recovery["serving"]:
            return None  # an empty idle tick brings no evidence or state change
        if self.recovery is not None and self.current != self.recovery["serving"]:
            self.pending_switch = self.recovery["serving"]
        if self.pending_switch is not None:
            # New demand can occupy the engine between the idle decision and reconfiguration.
            # Retry a withdrawal at the next idle spell; re-evaluate an unexecuted promotion
            # on the arrivals that intervened rather than serving a stale choice.
            if self.trial is None:
                return self.pending_switch
            self.pending_switch = self.trial = None
        # A rollback counts fresh arrivals from the first request. Its own 64-arrival guard
        # below protects re-entry even if there is no complete window from this session yet.
        if len(self.configs) < 2 or (self.recovery is None and not _enough_traffic(memory)):
            if completed or self.save_error:
                self._save()
            return None
        prices = self.prices()
        decision: dict[str, Any] = {"at": time.time(), "requests": self.requests, "incumbent": self.current,
                                    "scope": sample["scope"] if sample else None}
        if self.trial is not None:  # the switch is on trial: keep it only while the corrected model still shows a gain
            back = self.trial["from"]
            regression = self._observed_regression(sample["scope"], self.current, back) if sample else None
            if regression is not None:
                decision.update(action="revert", to=back, observed=regression,
                                reason="a matching live window lost throughput or first-token latency")
                self.recovery = {"serving": back, "since": self.requests, "scope": None, "matching": 0}
                self.pending_switch, self.trial = back, None
                self._remember(decision)
                return back
            since = memory[-(self.requests - self.trial["since"]):] if self.requests > self.trial["since"] else []
            if len(since) < 2 * WINDOW:  # judged on the traffic it served, not on what came before the switch
                decision.update(action="watch", reason="the switch is on trial; too little traffic since it")
                self._remember(decision)
                return None
            if self.live[self.current] <= self.trial.get("steps_before", 0):
                return self._insufficient("missing trial step observations")
            mine = dream({self.current: self.configs[self.current], back: self.configs[back]}, prices, back,
                         since, self._rng)["candidates"][self.current]
            if mine["gain"] <= 0.0 or mine["ttft_ratio"] > TTFT_TOLERANCE:
                self.rejected[self.current] = self.requests
                decision.update(action="revert", to=back, reason="the live steps corrected the model; no gain left")
                self.recovery = {"serving": back, "since": self.requests, "scope": None, "matching": 0}
                self.trial = None
                self.pending_switch = back
            elif self.requests - self.trial["since"] >= 2 * MIN_ARRIVALS:
                decision.update(action="keep", reason="the switch held on the live steps")
                self.trial = None
            else:
                decision.update(action="watch", reason="the switch is on trial")
            self._remember(decision)
            return self.pending_switch
        if self.recovery is not None:
            # A live loss invalidated the old dream. Hold the restored configuration and learn
            # two windows of *new traffic with the current mix* before dreaming another switch.
            # Restart counting on a regime change. Older traces that predicted the loss cannot
            # qualify its successor, nor can a mix of the two regimes.
            recovery = self.recovery
            scope = sample["scope"] if sample else None
            if 0 < len(completed) < MIN_LIVE_WINDOW:
                # Singleton/quiet waves alone cannot compare configurations. Their actual arrivals
                # still form a fresh low-volume trace from which the regular dream can learn.
                scope = ["low volume"]
            if scope is None or recovery["scope"] != scope:
                recovery.update(scope=scope, matching=0)
            if scope is not None:
                recovery["matching"] = min(MEMORY, recovery["matching"] + len(completed))
            fresh = self.requests - recovery["since"]
            if recovery["matching"] >= 2 * WINDOW:
                memory = memory[-recovery["matching"]:]
            elif fresh >= RETRY_AFTER:
                # A permanently alternating traffic mix may never repeat a scope 64 times.
                # Age out the hold on a full, post-rollback trace (including that alternation).
                memory = memory[-min(fresh, RETRY_AFTER):]
                self.recovery = None
            else:
                decision.update(action="stay", reason="collecting fresh matched traffic after a live rollback",
                                matching=recovery["matching"])
                self._remember(decision)
                return None
        if self.price_switches:
            switch_costs = {name: (self._switch_cost(self.current, name), self._switch_cost(name, self.current))
                            for name in self.configs if name != self.current}
            # A short observed busy period cannot pay the measured rebuild using
            # savings from 32 imagined requests. Old unpriced plans retain their window.
            measured = any(t is not None for pair in switch_costs.values() for t in pair)
            horizon = min(WINDOW, len(completed)) if measured and completed else WINDOW
            result = dream(self.configs, prices, self.current, memory, self._rng,
                           switch_costs=switch_costs, window_size=horizon)
        else:
            result = dream(self.configs, prices, self.current, memory, self._rng)
        decision["dream"] = result
        best, best_low = None, MARGIN
        for name, row in result["candidates"].items():
            if name == self.current or (name in self.rejected and self.requests - self.rejected[name] < RETRY_AFTER):
                continue
            if sample and self._observed_regression(sample["scope"], name, self.current):
                continue
            if row["low"] > best_low and row["ttft_ratio"] <= TTFT_TOLERANCE:
                best, best_low = name, row["low"]
        if best is None:
            decision.update(action="stay", reason="no configuration beats the incumbent in the dream")
        else:
            decision.update(action="switch", to=best, reason="dreamed gain above the margin, first tokens not later")
            self.recovery = None
            self.trial = {"from": self.current, "since": self.requests, "steps_before": self.live[best]}
            self.pending_switch = best
        self._remember(decision)
        if self.pending_switch is not None and self.save_error:
            # A trial must not leave the last serving width without a durable way back.
            self.pending_switch = self.trial = None
            decision.pop("to", None)
            decision.update(action="stay", reason="recovery checkpoint unavailable")
        return self.pending_switch

    def machine_factor(self, besides: str | None = None) -> float:
        """How the live machine compares with the startup measurement: the factor of the configuration that served
        most (other than `besides`), 1.0 before any served."""
        served = [(n, k) for k, n in self.live.items() if k != besides and n > 0]
        return self.factors[max(served)[1]] if served else 1.0

    def prices(self) -> dict[str, Any]:
        """What each configuration's steps cost in a dream: its live model once it has served LIVE_MIN steps; its
        start model times its own live factor once it has served a few (FACTOR_MIN); else its start model times the
        machine factor the most-served configuration shows."""
        out: dict[str, Any] = {}
        for name in self.configs:
            if self.live[name] >= LIVE_MIN:
                out[name] = self.costs[name]
            elif self.live[name] >= FACTOR_MIN:
                out[name] = Scaled(self.base[name], self.factors[name])
            else:
                out[name] = Scaled(self.base[name], self.machine_factor(name))
        return out

    def _switch_cost(self, source: str, target: str) -> float | None:
        release = self.configs[source].get("context_release_s")
        build = self.configs[target].get("context_build_s")
        observed = self.switch_seconds.get(source, {}).get(target)
        if self.switch_scope["shared_cap"] is not None or not _positive_seconds(release) or not _positive_seconds(build):
            return observed  # width calibration uses separate KV streams; price a shared pool only after observing it
        # Include any higher observed cost for this exact direction (e.g. the
        # live configuration has a larger occupied cache than the startup probe).
        return max(release + build, observed or 0.0)

    def switched(self, name: str, *, seconds: float | None = None) -> None:
        """The engine now serves `name`. Record only completed, elapsed local rebuilds."""
        if self.current != name and _positive_seconds(seconds):
            revised = {**self.switch_seconds.get(self.current, {}), name: seconds}
            self.switch_seconds = {**self.switch_seconds, self.current: revised}
        self.current, self.pending_switch = name, None
        self._save()

    def switch_failed(self, attempted: str, fallback: str) -> None:
        """Record where to resume before the bridge retries a destructive rebuild."""
        if attempted != fallback:
            self.rejected[attempted] = self.requests
        self.trial = self.pending_switch = None
        self.recovery = {"serving": fallback, "since": self.requests, "scope": None, "matching": 0}
        self._remember({"at": time.time(), "requests": self.requests, "action": "rebuild_failed",
                        "attempted": attempted, "fallback": fallback, "reason": "context verification failed"})

    def status(self) -> dict[str, Any]:
        return {"version": VERSION, "serving": self.current, "configs": {k: {"seqs": v["seqs"],
                                                                           "settings": v.get("settings")}
                                                                       for k, v in self.configs.items()},
                "price_switches": self.price_switches,
                "persistence": self.persistence,
                "save_error": self.save_error,
                "incomplete_intervals": self.incomplete_intervals,
                "observed_switch_s": {s: dict(v) for s, v in self.switch_seconds.items()},
                "requests": self.requests, "live_windows": len(self.observations), "recovery": self.recovery, "trial": self.trial, "rejected": sorted(self.rejected),
                "live_factor": {k: round(v, 4) for k, v in self.factors.items()}, "live_steps": dict(self.live),
                "world_model": {k: {"theta": [round(t, 6) for t in c.theta], "steps": c.n}
                                for k, c in self.costs.items()},
                "last_decisions": [{k: v for k, v in d.items() if k != "dream"} for d in self.history[-5:]]}

    # persistence ------------------------------------------------------------------------------------------------------
    def _remember(self, decision: dict[str, Any]) -> None:
        self.history.append(decision)
        self.history = self.history[-50:]
        self._save()

    def _save(self) -> None:
        if self.path is None:
            return
        with self._lock:
            traffic = {"version": VERSION, "binding": self.binding,
                       "requests": self.requests, "memory": list(self.memory)}
        state = {**traffic, "incumbent": self.incumbent, "current": self.current, "rejected": self.rejected,
                 "incomplete_intervals": self.incomplete_intervals,
                 "factors": self.factors, "live": self.live, "switch_seconds": self.switch_seconds,
                 "switch_scope": self.switch_scope, "trial": self.trial, "recovery": self.recovery,
                 "observations": list(self.observations), "costs": {k: c.to_json() for k, c in self.costs.items()},
                 "history": self.history[-20:]}
        try:
            self._receipt = learning_store.write_current(self.path, state, self._receipt)
            self.save_error = False
        except learning_store.ERRORS:
            self.save_error = True
            return
        if self._traffic_saved != traffic["requests"]:
            try:
                learning_store.write(self._traffic_path, learning_store.seal(self._traffic_path, traffic))
                self._traffic_saved = traffic["requests"]
            except learning_store.ERRORS:
                pass  # a scope hint is optional and contains no serving state

    def _load(self) -> None:
        if self.path is None:
            return
        try:
            with learning_store.checkpoint_lock(self.path):
                self._receipt = learning_store.current_receipt(self.path)
                self._load_locked()
        except learning_store.ERRORS:
            self.persistence = "rejected"

    def _load_locked(self) -> None:
        path = self.path if os.path.lexists(self.path) else self._traffic_path
        if not os.path.lexists(path):
            return
        try:
            if path == self.path:
                state = learning_store.verify_current(path, self._receipt)
            else:
                state, _ = learning_store.verify(path, learning_store.read(path))
            if state.get("version") != VERSION or state.get("binding") != self.binding:
                raise ValueError("foreign width state")
            requests, memory = state["requests"], state["memory"]
            if (type(requests) is not int or requests < 0 or type(memory) is not list
                    or len(memory) != min(requests, MEMORY)
                    or any(type(row) is not list or len(row) not in (4, 5) or type(row[0]) not in (int, float)
                           or len(row) == 5 and (row[4] is not True or row[0] != 0)
                           or not 0 <= row[0] < 1e15 or any(type(v) is not int or v < 0 for v in row[1:4])
                           for row in memory)):
                raise ValueError("invalid width traffic")
            if path == self.path:
                self._restore_decisions(state)
                self.persistence = "restored"
            else:
                # A changed pool or calibration starts at its own gated incumbent. Require
                # post-restart traffic before it may propose a locally measured switch.
                self.recovery = {"serving": self.incumbent, "since": requests, "scope": None, "matching": 0}
                self.persistence = "traffic_only"
        except (*learning_store.ERRORS, KeyError, IndexError, AttributeError):
            learning_store.quarantine(path, time.time())
            self.persistence = "rejected"
            return
        self.memory.extend(tuple(row) for row in memory)
        self.requests = self._traffic_saved = requests

    def _restore_decisions(self, state: dict[str, Any]) -> None:
        """Stage a complete local state. A malformed tail must not leave a partial learned fit."""
        current, recovery, trial = state["current"], state["recovery"], state["trial"]
        if (state["switch_scope"] != self.switch_scope or state["incumbent"] != self.incumbent
                or current not in self.configs or recovery is not None and trial is not None):
            raise ValueError("invalid width binding")
        if trial is not None:
            current = trial["from"]  # no trial resumes serving without confirmation
            if type(trial["since"]) is not int or not 0 <= trial["since"] <= state["requests"]:
                raise ValueError("invalid trial start")
        if recovery is not None:
            current = recovery["serving"]  # the physical rollback may have been interrupted
            since = recovery["since"]
            if type(since) is not int or not 0 <= since <= state["requests"]:
                raise ValueError("invalid rollback")
            recovery = {"serving": current, "since": since, "scope": None, "matching": 0}
        costs = {name: StepCost.from_json(data) for name, data in state["costs"].items()}
        live, factors, rejected = state["live"], state["factors"], state["rejected"]
        if (current not in self.configs or any(type(values) is not dict or values.keys() != self.configs.keys()
                                              for values in (costs, factors, live))
                or any(not _positive_seconds(f) for f in factors.values())
                or any(type(n) is not int or n < 0 for n in live.values())
                or any(k not in self.configs or type(n) is not int or not 0 <= n <= state["requests"]
                       for k, n in rejected.items())):
            raise ValueError("invalid width model")
        prices = state["switch_seconds"]
        if any(src not in self.configs or any(dst not in self.configs or not _positive_seconds(price)
                                              for dst, price in targets.items()) for src, targets in prices.items()):
            raise ValueError("invalid switch timings")
        history, observations = state["history"], state["observations"]
        if (type(history) is not list or len(history) > 20 or any(type(h) is not dict for h in history)
                or type(observations) is not list or len(observations) > LIVE_WINDOWS
                or any(w["config"] not in self.configs or type(w["scope"]) is not list
                       or type(w["requests"]) is not int or not 0 <= w["requests"] <= state["requests"]
                       or not _positive_seconds(w["tok_s"]) or type(w["ttft"]) not in (float, int)
                       or not 0 <= w["ttft"] < 1e15 for w in observations)):
            raise ValueError("invalid width history")
        incomplete = state["incomplete_intervals"]
        if type(incomplete) is not int or incomplete < 0:
            raise ValueError("invalid incomplete interval count")
        self.incomplete_intervals = incomplete
        self.current, self.recovery, self.costs = current, recovery, costs
        self.live, self.factors, self.rejected = live, factors, rejected
        self.switch_seconds, self.history = prices, history
        self.observations.extend(observations)


def anchors_of(config: dict[str, Any]) -> list[tuple[int, int, int, float]]:
    """(rows, prompt tokens, attended KV tokens, seconds) the startup measurement observed for a configuration."""
    width, short, long = int(config["seqs"]), int(config.get("short_ctx", 64)), int(config.get("long_ctx", 0))
    points = [(1, 0, short, float(config["step_one"])), (width, 0, width * short, float(config["step_full"]))]
    if (point := config.get("workload_step")) is not None:
        points.append((point["rows"], 0, point["kv"], point["seconds"]))
    if config.get("prefill_per_1k"):  # a prompt of 1,000 tokens alone: without it a configuration that never served
        # would dream its prefill free (seen live on 2026-11-13: it switched to the narrower width for that)
        points.append((0, 1000, 0, float(config["prefill_per_1k"])))
    if config.get("step_long") is not None and long > short:
        points.append((width, 0, width * long, float(config["step_long"])))
    elif config.get("kv_per_1k"):
        points.append((width, 0, width * 1024, float(config["step_full"]) + float(config["kv_per_1k"]) * width
                       * (1024 - short) / 1000.0))
    return points


def _positive_seconds(value: Any) -> bool:
    return type(value) in (int, float) and value > 0 and math.isfinite(value)


def configs_from_measurement(measured: Iterable[dict[str, Any]], seq_ctx: int) -> dict[str, dict[str, Any]]:
    """Configurations from `ggml_engine.choose_sequences`'s measured rows: one per (settings, width)."""
    out = {}
    for row in measured:
        settings = {k: bool(v) for k, v in dict(row["settings"]).items() if v}
        for width, full in row["step_s"].items():
            one = row.get("step_one_s", {}).get(width, full)
            long = row.get("step_long_s", {}).get(width)
            extra = (int(row.get("long_ctx", 0)) - int(row.get("short_ctx", 0))) * int(width) / 1000.0
            kv = max(0.0, (float(long) - float(full)) / extra) if long is not None and extra > 0 else 0.0
            name = f"w{width}" + "".join(f"-{tag}" for key, tag in (("flash_attn", "fa"), ("kv_unified", "uni"),
                                                                     ("kv_f32", "f32"), ("kv_q8", "kv8"))
                                         if settings.get(key))
            prefill = row.get("prefill_per_1k", 0.0)
            prefill = prefill.get(width, 0.0) if isinstance(prefill, dict) else prefill
            out[name] = {"seqs": int(width), "settings": settings, "seq_ctx": seq_ctx, "step_full": float(full),
                         "step_one": float(one), "kv_per_1k": kv, "prefill_per_1k": float(prefill),
                         "short_ctx": int(row.get("short_ctx", 64)), "long_ctx": int(row.get("long_ctx", 0)),
                         "step_long": None if long is None else float(long)}
            for key in ("context_build_s", "context_release_s"):
                price = row.get(key, {}).get(width)
                if _positive_seconds(price):
                    out[name][key] = price
            if point := row.get("workload_steps", {}).get(width):
                out[name]["workload_step"] = point
    return out


__all__ = ["GgmlAgent", "StepCost", "configs_from_measurement", "dream", "simulate", "windows"]
