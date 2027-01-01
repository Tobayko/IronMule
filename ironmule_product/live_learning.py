"""RSI3-LIVE: the serving scheduler's opt-in learner (cost model, sequential RL, dreaming).

One decision owner. When ``ironmule serve --learning active|paused`` attaches this object, every
group the scheduler starts is decided here: a group width limit and a gather wait from a fixed
catalogue (action 0 is the service's own reference schedule). Nothing else changes: the model,
numeric plan, outputs, isolation and caches follow the existing grouped batch-1 contract, and an
execution path that cannot group requests keeps the reference with a stated reason.

``active``: the reference (or a qualified policy) serves; a bounded share of decisions explores
another catalogue action unless a recent decision failed, was slow, or the queue is near its limit.
Each finished group closes one real transition (state before the decision, the action actually
executed, outcomes, the state after). It updates the native cost model and two Q-learners fed the
same transitions: the main learner, which also dreams (bounded rollouts through the model) while
nothing waits, and a twin that never dreams (the "RL without dreaming" comparison arm).

After enough real updates the main learner's greedy policy is frozen as a versioned candidate. It
is qualified while the server is idle: A/B/AA windows replay one held-out trace (arrival times,
prompt sizes and output limits recorded after the freeze; prompts are a fixed filler, never user
text) through the real backend, judged by the optimizer's independent rule on measured cost, with
identical outputs required. New demand cancels a window, which is discarded. Only a qualified
candidate serves; failed requests under it or an operator rollback withdraw it. ``compare`` runs
reference, best fixed, a queue rule, RL and RL with dreaming on further held-out traces.
``paused`` records, explores, dreams and qualifies nothing and keeps whatever already serves.
Prompts and responses are never stored; experience is metadata bound to hardware, model, plan,
catalogue, reward contract and learner library.
"""

from __future__ import annotations

import base64
from collections import deque
import ctypes as C
import json
import math
import os
from pathlib import Path
import statistics
import sys
import threading
import time
from typing import Any, Callable, NamedTuple

from friday_evidence.canonical import canonical_sha256
from ironmule.experience import Memory, directory

from . import learning_store, live_watcher
from .code_identity import sources_digest
from .errors import NativeInstallError, StateError
from .serving_policy import ServingLog

SCHEMA = "ironmule.live_learning.v1"
MAX_ACTIONS = 12
STATES = 30
MODES = ("active", "paused")

# Restoring verified observations does not grant permission to serve a policy.
# Check all decision state together, including the age and rollback chain.
_DECISIONS = frozenset({"saved_unix", "active", "stable", "candidate", "compare",
                        "active_window", "active_failed_windows", "frozen"})
ARMS = ("reference", "best_fixed", "queue_rule", "rl", "rl_dream")
CONTRACT = {
    "schema": "ironmule.live_learning.contract.v5",
    "watcher": live_watcher.RULE,
    # Reward per decision interval, lower cost is better: request-seconds in the system, plus
    # ttft_weight x summed time to first content, plus a penalty per failed, cancelled, timed-out
    # or rejected request. The penalty exceeds (1 + ttft_weight) x the request deadline, so
    # dropping work is never cheaper than serving it.
    "reward": {"ttft_weight": 1.0, "penalty": "(1 + ttft_weight) x request_timeout_s + 1", "scale_s": 10.0,
               "discount": "exp(-interval_s / tau_s)", "tau_s": 30.0},
    "actions": {"widths": [1, 2, 4, 8], "gather_ms": [0, 50, 150], "reference": "service policy",
                "join": "off; learning is unavailable while join is on"},
    # The native state bins: queue ranges x arrival rate (<0.1, <1, >=1 per s) x prompt (<=2000 chars).
    "state_bins": {"queue": [[1, 1], [2, 2], [3, 4], [5, 8], [9, 4096]], "rate": 3, "prompt": 2},
    # The contextual bandit (P3 comparison arm) is the same native learner with a vanishing time
    # constant: it values an action by its immediate cost alone, no bootstrapped future.
    "bandit": {"tau_s": 1e-9},
    "learner": {"min_support": 3, "horizon": 6, "alpha_min": 0.05, "synthetic_weight": 0.5,
                "max_rel_std": 0.5, "ring": 4096},
    "exploration": {"share": 0.25, "cooldown_decisions": 3, "queue_guard": 0.75, "ttft_slo_s": 10.0},
    # Hourly caps unchanged from P1. Planning is coupled to new information: a real transition
    # the model did not support, or missed by more than one predictive standard deviation, adds
    # 50 steps to an allowance; one it forecast within that adds 10; one without first content
    # adds nothing (cap 2,000). The hour is also paced: steps so far may not exceed the hourly
    # cap times the elapsed share of the hour plus the allowance cap. Counters survive pause
    # and restart.
    "dreaming": {"slice_ms": 10, "rollouts_per_slice": 32, "idle_call_ms": 50, "empty_slice_limit": 3,
                 "cpu_s_per_hour": 60, "rollout_steps_per_hour": 20000,
                 "grant_new_information": 50, "grant_expected": 10, "allowance_cap": 2000},
    # First content = known waiting (ages of the waiting members, gather) + expected members x the
    # model's dispatch-to-first-content time. Forecasts are scored before their update, per
    # segment of 100 transitions. Criterion kept from RSI3-LIVE (b): mean relative error of the
    # summed first content (denominator max(|actual|, 1 ms)) below 1.0 on the latest segment.
    "model": {"segment": 100, "criterion": {"metric": "ttft_sum mean relative error", "below": 1.0},
              "diagnostics": "absolute error, relative error with a 50 ms floor, two-sigma coverage, by group size"},
    # RSI3-LIVE (d): a real request must not wait for replay. Extra wait = when the scheduler takes it
    # up minus its arrival, when it arrived during a replay window (the schedule's own gather wait
    # after take-up is reported apart); above 100 ms at the 95th percentile of the
    # last 64 such requests, replay qualification and comparison are suspended for this identity.
    "preemption": {"p95_limit_s": 0.1, "samples": 64},
    "qualification": {"protocol": 2, "pairs": 8, "min_gain": 0.03, "max_regression": 0.10,
                      "family_alpha": 0.05, "max_trials": 4, "candidate_every": 40, "min_coverage": 0.2,
                      "candidate": "greedy supported policy; actions that behave like the reference over a "
                                   "state's whole queue range count as the reference",
                      "order": "A,B,AA then B,A,AA; AA last", "window": "one replayed held-out trace",
                      "trace_requests": 16, "max_gap_s": 2.0, "max_tokens_cap": 128,
                      "holdout": "arrivals recorded after the candidate froze",
                      "cost": "mean per request of e2e + ttft_weight x ttft + penalty x failed",
                      "correct": "matched text, token ids, prompt and completion counts, finish reason in all arms",
                      "dispatch": "ordered group membership or applied gather must differ from each control",
                      "replay_s_per_hour": 600, "start_after_idle_s": 5.0},
    "compare": {"holdout_traces": 4, "selection": "one window per fixed catalogue action on the last trace "
                "recorded before the request", "queue_rule": "width 1 alone, else min(4, capacity); no gather",
                "release": "rl_dream beats the better simple arm by min_gain on every holdout trace with "
                "identical outputs"},
    "withdrawal": {"failed_windows_in_a_row": 2, "window_decisions": 4, "window_requests": 24},
    "retention": {"days": 14, "experience_log_bytes": 2 * 1024 * 1024, "checkpoint_bytes": 8 * 1024 * 1024,  # three learners with full rings fit
                  "arrivals": 2048},
    "save_every_s": 30,
    "archive_every_s": 3600,
}
VERDICT_REASONS = {0: None, 1: "correctness", 2: "regression", 3: "noisy or unstable reference windows",
                   4: "drift between reference windows", 5: "no qualified gain", 6: "invalid measurement"}
FILLER = ("Describe how a local language model server can schedule many chat requests fairly while keeping "
          "the first visible answer quick and the total throughput high. ")


class LearningUnavailable(RuntimeError):
    """The learner cannot run here; the reference schedule serves and the reason is shown."""


class Decision(NamedTuple):
    width: int
    gather_ms: int
    action: int
    source: str


WAITING = 8  # waiting requests a decision state describes (the widest catalogue action)


class _State(C.Structure):
    _fields_ = [("queue", C.c_double), ("arrival_rate", C.c_double), ("prompt_chars", C.c_double),
                ("max_tokens", C.c_double), ("age_cum", C.c_double * WAITING), ("chars_cum", C.c_double * WAITING)]


class _Config(C.Structure):
    _fields_ = [("abi_version", C.c_uint32), ("action_count", C.c_uint32),
                ("widths", C.c_uint32 * MAX_ACTIONS), ("gather_s", C.c_double * MAX_ACTIONS),
                ("max_pending", C.c_uint32), ("min_support", C.c_uint32), ("ring_capacity", C.c_uint32),
                ("horizon", C.c_uint32), ("tau_s", C.c_double), ("alpha_min", C.c_double), ("epsilon", C.c_double),
                ("synthetic_weight", C.c_double), ("ttft_weight", C.c_double), ("failure_penalty_s", C.c_double),
                ("reward_scale_s", C.c_double), ("max_rel_std", C.c_double), ("seed", C.c_uint64)]


class _Transition(C.Structure):
    _fields_ = [("state", _State), ("next", _State), ("action", C.c_uint32), ("served", C.c_uint32),
                ("ok", C.c_uint32), ("bad", C.c_uint32), ("first_known", C.c_uint32), ("duration_s", C.c_double), ("service_s", C.c_double),
                ("ttft_sum_s", C.c_double), ("first_exec_s", C.c_double), ("area_s", C.c_double),
                ("unix_s", C.c_double)]


class _Decision(C.Structure):
    _fields_ = [("action", C.c_uint32), ("explored", C.c_uint32), ("state_bin", C.c_uint32),
                ("supported_mask", C.c_uint32), ("q", C.c_double * MAX_ACTIONS),
                ("predicted_service_s", C.c_double), ("predicted_service_std", C.c_double),
                ("predicted_first_s", C.c_double), ("predicted_first_std", C.c_double),
                ("expected_members", C.c_double), ("known_wait_s", C.c_double),
                ("predicted_ttft_sum_s", C.c_double), ("predicted_ttft_std", C.c_double), ("supported", C.c_uint32)]


class _Dream(C.Structure):
    _fields_ = [(name, C.c_uint32) for name in ("rollouts", "steps", "stopped_unsupported", "stopped_uncertain",
                                                 "stopped_idle", "stopped_horizon", "budget_exhausted")] + [
        ("elapsed_ns", C.c_uint64)]


class _Status(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in (
        "ring_len", "real_updates", "synthetic_updates", "rollouts", "rollout_steps", "stopped_unsupported",
        "stopped_uncertain", "decisions", "explorations", "policy_changes", "drift_resets", "pruned",
        "model_observations")] + [("mean_abs_rel_error", C.c_double * 2), ("within_2sigma", C.c_double),
                                  ("mean_reward", C.c_double), ("last_td_error", C.c_double),
                                  ("state_bytes", C.c_uint64), ("depth_hist", C.c_uint64 * 8)]


class _Verdict(C.Structure):
    _fields_ = [("status", C.c_uint32), ("reason", C.c_uint32), ("mean_ratio", C.c_double),
                ("mean_noise", C.c_double), ("upper_bound", C.c_double)]


def default_library_path() -> Path:
    if os.environ.get("IRONMULE_NATIVE_DIR"):
        from .native_install import library
        return library("serving_learner")
    suffix = ".dylib" if sys.platform == "darwin" else ".dll" if sys.platform == "win32" else ".so"
    name = ("" if sys.platform == "win32" else "lib") + "ironmule_serving_learner" + suffix
    return Path(__file__).resolve().parents[1] / "native" / "serving_learner" / "target" / "release" / name


def _load(path: Path):
    lib = C.PyDLL(str(path))  # short CPU calls; keeping the GIL as the existing controller binding does
    p = C.c_void_p
    signatures = {
        "isl_create": ([C.POINTER(_Config)], p), "isl_free": ([p], None),
        "isl_decide": ([p, C.POINTER(_State), C.c_uint32, C.c_uint32, C.POINTER(_Decision)], C.c_int32),
        "isl_observe": ([p, C.POINTER(_Transition)], C.c_int32),
        "isl_predict": ([p, C.POINTER(_State), C.c_uint32, C.POINTER(_Decision)], C.c_int32),
        "isl_dream": ([p, C.c_uint32, C.c_uint64, C.POINTER(_Dream)], C.c_int32),
        "isl_policy": ([p, C.POINTER(C.c_uint32)], C.c_int32),
        "isl_bin": ([p, C.POINTER(_State)], C.c_uint32),
        "isl_status": ([p, C.POINTER(_Status)], C.c_int32),
        "isl_prune": ([p, C.c_double], C.c_uint32),
        "isl_checkpoint": ([p, C.POINTER(C.c_uint8), C.c_size_t, C.POINTER(C.c_size_t)], C.c_int32),
        "isl_restore": ([C.POINTER(_Config), C.POINTER(C.c_uint8), C.c_size_t], p),
        "isl_judge": ([C.c_uint32, C.c_double, C.c_double, C.c_uint32, C.c_double, C.c_uint32,
                       C.POINTER(C.c_double), C.POINTER(C.c_double), C.POINTER(C.c_double),
                       C.POINTER(C.c_uint8), C.c_uint32, C.POINTER(_Verdict)], C.c_int32),
    }
    for name, (args, result) in signatures.items():
        function = getattr(lib, name)
        function.argtypes, function.restype = args, result
    return lib


def catalogue(capacity: int, reference_width: int, reference_gather_ms: int) -> list[tuple[int, int]]:
    """Action 0 is the reference; the rest are distinct width/gather pairs the backend can run.
    Width one never waits for company. Empty below a capacity of two: nothing to choose."""
    if capacity < 2:
        return []
    out = [(min(reference_width, capacity), reference_gather_ms)]
    for width in CONTRACT["actions"]["widths"]:
        for gather in CONTRACT["actions"]["gather_ms"]:
            pair = (width, gather)
            if width <= capacity and not (width == 1 and gather) and pair not in out:
                out.append(pair)
    return out[:MAX_ACTIONS]


def judge(lib, triplets: list[dict[str, Any]], *, pairs: int | None = None) -> dict[str, Any]:
    """The optimizer's protocol over measured window costs; predictions never enter here."""
    q = CONTRACT["qualification"]
    n = len(triplets)
    arrays = [(C.c_double * max(n, 1))(*[t[key] for t in triplets]) for key in ("a", "b", "aa")]
    correct = (C.c_uint8 * max(n, 1))(*[1 if t["correct"] else 0 for t in triplets])
    out = _Verdict()
    code = lib.isl_judge(q["protocol"], q["min_gain"], q["max_regression"], pairs or q["pairs"], q["family_alpha"],
                         q["max_trials"], *arrays, correct, n, C.byref(out))
    if code != 0:
        raise ValueError("invalid qualification input")
    status = {0: "incomplete", 1: "qualified", 2: "rejected"}[out.status]
    finite = lambda v: v if math.isfinite(v) else None  # noqa: E731
    return {"status": status, "reason": VERDICT_REASONS.get(out.reason), "mean_ratio": finite(out.mean_ratio),
            "mean_noise": finite(out.mean_noise), "upper_bound": finite(out.upper_bound), "triplets": n}


def filler(chars: int) -> str:
    """A fixed synthetic prompt of the recorded length; replay never carries user text."""
    chars = max(1, int(chars))
    return (FILLER * (chars // len(FILLER) + 1))[:chars]


class ModelEvaluation:
    """Forecast quality, scored before each transition is learned (prequential), overall, by
    actual group size and per segment of transitions. Unsupported forecasts are counted apart:
    they are not usable and are not scored."""

    TARGETS = ("service_s", "first_s", "ttft_sum_s")

    def __init__(self, data: dict[str, Any] | None = None) -> None:
        self.data = data if isinstance(data, dict) and "overall" in data else {
            "overall": {}, "by_members": {}, "current": {}, "current_n": 0, "segments": []}

    @staticmethod
    def _bucket(members: int) -> str:
        return "1" if members <= 1 else "2" if members == 2 else "3-4" if members <= 4 else "5-8" if members <= 8 else "9+"

    @staticmethod
    def _add(cell: dict, key: str, predicted: float, std: float, actual: float, supported: bool) -> None:
        c = cell.setdefault(key, {"n": 0, "abs": 0.0, "rel": 0.0, "rel_floor": 0.0, "small": 0, "inside": 0,
                                  "unsupported": 0})
        if not supported:
            c["unsupported"] += 1
            return
        error = abs(predicted - actual)
        c["n"] += 1
        c["abs"] += error
        c["rel"] += error / max(abs(actual), 1e-3)
        c["rel_floor"] += error / max(abs(actual), 0.05)
        c["small"] += abs(actual) < 0.05
        c["inside"] += error <= 2.0 * std

    def add(self, forecast: Any, *, service: float, first: float | None, ttft_sum: float, members: int,
            clean: bool) -> None:
        supported = bool(forecast.supported)
        values = [("service_s", forecast.predicted_service_s, forecast.predicted_service_std, service)]
        if first is not None:
            values.append(("first_s", forecast.predicted_first_s, forecast.predicted_first_std, first))
        if clean:  # a failed or rejected request has no first content to compare
            values.append(("ttft_sum_s", forecast.predicted_ttft_sum_s, forecast.predicted_ttft_std, ttft_sum))
        cells = (self.data["overall"], self.data["by_members"].setdefault(self._bucket(members), {}),
                 self.data["current"])
        for key, predicted, std, actual in values:
            for cell in cells:
                self._add(cell, key, predicted, std, actual, supported)
        self.data["current_n"] += 1
        if self.data["current_n"] >= CONTRACT["model"]["segment"]:
            self.data["segments"] = (self.data["segments"] + [self._summarize(self.data["current"])])[-20:]
            self.data["current"], self.data["current_n"] = {}, 0

    @staticmethod
    def _summarize(cell: dict) -> dict[str, Any]:
        out = {}
        for key, c in cell.items():
            n = c["n"]
            out[key] = {"n": n, "unsupported": c["unsupported"],
                        "mean_abs_s": c["abs"] / n if n else None, "mean_rel": c["rel"] / n if n else None,
                        "mean_rel_floor_50ms": c["rel_floor"] / n if n else None,
                        "share_below_50ms": c["small"] / n if n else None,
                        "coverage_2sigma": c["inside"] / n if n else None}
        return out

    def summary(self) -> dict[str, Any]:
        return {"overall": self._summarize(self.data["overall"]),
                "by_members": {k: self._summarize(v) for k, v in sorted(self.data["by_members"].items())},
                "segments": self.data["segments"][-5:], "segments_total": len(self.data["segments"])}

    def criterion(self) -> dict[str, Any]:
        rule = CONTRACT["model"]["criterion"]
        last = self.data["segments"][-1].get("ttft_sum_s") if self.data["segments"] else None
        value = last["mean_rel"] if last and last["n"] else None
        return {**rule, "value": value, "met": None if value is None else value < rule["below"],
                "basis": "latest complete segment, supported forecasts only"}


class LiveLearning:
    """The learner one service owns. All native calls run under one lock; arrival bookkeeping
    has its own lock so admission never waits for a dream slice or a replay window."""

    def __init__(self, root: Path, binding: dict[str, Any], *, capacity: int, reference_width: int,
                 reference_gather_ms: int, join: bool, max_pending: int, request_timeout_s: float | None,
                 mode: str = "active", dreaming: bool = True, library_path: Path | None = None,
                 replay: bool = True,
                 clock_ns: Callable[[], int] = time.monotonic_ns, wall: Callable[[], float] = time.time) -> None:
        if mode not in MODES:
            raise ValueError("learning mode must be active or paused")
        self.mode = mode
        self.dreaming = bool(dreaming)
        self.replay_enabled = bool(replay)  # off: qualification is left to an external harness (P3)
        self.evaluating: str | None = None  # P3: a frozen arm serves, nothing is learned
        self.frozen: dict[str, Any] | None = None
        self.clock_ns, self.wall = clock_ns, wall
        self._lock = threading.RLock()
        self._track = threading.Lock()
        self._live: dict[str, list[int | None]] = {}
        self._rejections: list[int] = []
        self._arrivals: deque[tuple[int, int, int]] = deque(maxlen=CONTRACT["retention"]["arrivals"])
        self._last_arrival: int | None = None
        self._gap_s: float | None = None
        self.max_pending = max_pending
        self.capacity = capacity
        self.actions = catalogue(capacity, reference_width, reference_gather_ms)
        self.reason: str | None = None
        self._blocker: str | None = None
        if join:
            self._blocker = "joining"
            self.reason = "joining running groups is on; learning covers group width and gather wait only"
        elif not self.actions:
            self._blocker = "capacity"
            self.reason = ("this execution path cannot group requests (capacity 1); the reference schedule "
                           "serves. Use at least two slots for GGUF or `--engine tuned` for MLX.")
        elif binding.get("worker_sources_sha256") is None:
            self._blocker = "worker_identity"
            self.reason = "the model worker did not report its source identity; the reference schedule serves"
        timeout = float(request_timeout_s) if request_timeout_s else 120.0
        self.penalty_s = (1.0 + CONTRACT["reward"]["ttft_weight"]) * timeout + 1.0
        self.binding = {**binding, "schema": SCHEMA, "actions": [list(a) for a in self.actions],
                        "capacity": capacity, "max_pending": max_pending, "penalty_s": self.penalty_s,
                        "contract_sha256": canonical_sha256(CONTRACT),
                        # Every source file the server and its worker actually loaded (RSI3-LIVE (f)):
                        # any change starts fresh, never with old experience or qualifications.
                        "code": {"server_sources_sha256": sources_digest(),
                                 "worker_sources_sha256": binding.get("worker_sources_sha256")}}
        self.root = Path(root) / "live-learning" / learning_store.FOLDER
        self._experience_root = directory(root)
        self.journal_id: str | None = None
        self.journal_error: str | None = None
        self._journal_digest = self._journal_history = self._journal_time = None
        self.lib = None
        self.handle = self.twin = self.bandit = None
        self.binding_sha256 = canonical_sha256(self.binding)
        self.quarantined: str | None = None
        self.restored = False
        self.last_save_unix: float | None = None
        self._dirty = False
        self._last_save_ns = clock_ns()
        self._pending: dict[str, Any] | None = None
        self._save_lock = threading.Lock()
        # A review may finish while our own background writer is committing.
        # Serialize just the local receipt exchanges, never take _lock in the writer.
        self._receipt_lock = threading.Lock()
        self._receipt = None
        self._save_job: tuple | None = None
        self._writer: threading.Thread | None = None
        self.save_error: str | None = None
        self._last_activity_ns = clock_ns()
        self._recent_bins: deque[int] = deque(maxlen=512)
        self._cooldown = 0
        self.counters = {"transitions": 0, "dropped": 0, "overridden": 0, "rejections": 0, "explorations": 0,
                         "dream_cpu_ns_hour": 0, "dream_steps_hour": 0, "replay_ns_hour": 0,
                         "hour_start_unix": wall(), "learning_cpu_ns": 0, "aborted_windows": 0, "withdrawals": 0,
                         "replay_windows": 0}
        self.candidate: dict[str, Any] | None = None
        self.active: dict[str, Any] | None = None
        self.compare: dict[str, Any] | None = None
        self.history: list[dict[str, Any]] = []
        self.trials_used = 0
        self.promotions = 0
        self.review_error: str | None = None
        self._stable: list[dict[str, Any]] = []
        self._observed_version: str | None = None
        self._active_failed_windows = 0
        self._active_window: dict[str, Any] | None = None
        self.last_dream: dict[str, Any] | None = None
        self.dream_state = "not run since start"  # set by the first idle call; never a guess
        self._dream_allowance = 0
        self._empty_dreams: list[str] = []
        self.evaluation = ModelEvaluation()
        self.preemptions: list[dict[str, Any]] = []
        self.replay_suspended: str | None = None
        self.replay_blocked: str | None = None  # set by the service while old replay work is not settled
        self.log: ServingLog | None = None
        if self.reason is not None:
            return
        try:
            path = Path(library_path or default_library_path())
        except NativeInstallError as exc:
            self._blocker = "library_invalid"
            self.reason = f"{exc}. The reference schedule serves."
            return
        if not path.is_file():
            self._blocker = "library_missing"
            self.reason = ("the native serving learner is not built. On Linux see `ironmule native build --help`. "
                           "In a checkout run `cargo build --offline --release "
                           "--manifest-path native/serving_learner/Cargo.toml`")
            return
        try:
            self.binding["library_sha256"] = canonical_sha256(path.read_bytes())
            self.binding_sha256 = canonical_sha256(self.binding)
            self.lib = _load(path)
            self.config = self._config()
            self.bandit_config = self._config(CONTRACT["bandit"]["tau_s"])
            learning_store.prepare(self.root)
            self.path = self.root / f"state-{self.binding_sha256[:16]}.json"
            self.log = ServingLog(self.root, max_bytes=CONTRACT["retention"]["experience_log_bytes"],
                                  name=f"experience-{self.binding_sha256[:16]}.jsonl")
            self._restore()
        except (OSError, AttributeError, LearningUnavailable, ValueError, StateError) as exc:
            # A broken library or state never stops serving: the reference schedule serves.
            self.handle = self.twin = self.bandit = None
            detail = self.review_error or type(exc).__name__
            self._blocker = "review_state" if self.review_error else "startup"
            self.reason = f"the serving learner could not start ({detail}). The reference schedule serves."

    # ---- native state ----

    def _config(self, tau_s: float | None = None) -> _Config:
        cfg = _Config()
        cfg.abi_version = 3
        cfg.action_count = len(self.actions)
        for index, (width, gather) in enumerate(self.actions):
            cfg.widths[index] = width
            cfg.gather_s[index] = gather / 1000.0
        learner, reward = CONTRACT["learner"], CONTRACT["reward"]
        cfg.max_pending = self.max_pending
        cfg.min_support = learner["min_support"]
        cfg.ring_capacity = learner["ring"]
        cfg.horizon = learner["horizon"]
        cfg.tau_s = reward["tau_s"] if tau_s is None else tau_s
        cfg.alpha_min = learner["alpha_min"]
        cfg.epsilon = CONTRACT["exploration"]["share"]
        cfg.synthetic_weight = learner["synthetic_weight"]
        cfg.ttft_weight = reward["ttft_weight"]
        cfg.failure_penalty_s = self.penalty_s
        cfg.reward_scale_s = reward["scale_s"]
        cfg.max_rel_std = learner["max_rel_std"]
        cfg.seed = int(self.binding_sha256[:16], 16)
        return cfg

    def _native(self, encoded: str | None, config: _Config | None = None):
        config = self.config if config is None else config
        if encoded is None:
            handle = self.lib.isl_create(C.byref(config))
        else:
            payload = base64.b64decode(encoded, validate=True)
            buffer = (C.c_uint8 * len(payload)).from_buffer_copy(payload)
            handle = self.lib.isl_restore(C.byref(config), buffer, len(payload))
        if not handle:
            raise ValueError("native learner state is corrupt")
        return handle

    def _valid_policy(self, policy) -> bool:
        return (type(policy) is list and len(policy) == STATES
                and all(type(a) is int and 0 <= a < len(self.actions) for a in policy))

    def _validate_serving_state(self) -> None:
        max_trials = CONTRACT["qualification"]["max_trials"]
        if (type(self.promotions) is not int or type(self.trials_used) is not int
                or not 0 <= self.promotions <= self.trials_used <= max_trials or type(self._stable) is not list
                or (self.active is None and self._stable)
                or type(self._active_failed_windows) is not int
                or not 0 <= self._active_failed_windows < CONTRACT["withdrawal"]["failed_windows_in_a_row"]):
            raise ValueError("invalid serving state")
        entries = self._stable + ([self.active] if self.active is not None else [])
        if len(entries) > self.promotions:
            raise ValueError("invalid rollback stack")
        baseline = "reference"
        last_promotion = 0
        versions = {baseline}
        for entry in entries:
            if (type(entry) is not dict or type(entry.get("version")) is not str or not entry["version"]
                    or entry["version"] in versions or entry.get("baseline") != baseline
                    or type(entry.get("promotion")) is not int
                    or not last_promotion < entry["promotion"] <= self.promotions
                    or not self._valid_policy(entry.get("policy"))):
                raise ValueError("invalid serving policy")
            if learning_store.revoked(self.path, canonical_sha256(entry["version"])):
                raise ValueError("checkpoint contains a withdrawn serving policy")
            proof = entry["proof"]
            if entry["proof_sha256"] != self._proof_digest(entry):
                raise ValueError("qualification receipt digest mismatch")
            required = live_watcher.requirements(CONTRACT["qualification"]["pairs"], entry["promotion"] - 1)
            if type(proof) is not list or len(proof) != required["pairs"]:
                raise ValueError("invalid qualification receipt")
            checked = []
            for triplet in proof:
                checked.append(self._check_triplet(triplet["windows"], triplet["order"], checked,
                                                   gain_bp=required["gain_bp"]))
            verdict = judge(self.lib, checked, pairs=required["pairs"]) | {"watcher": required}
            if verdict["status"] != "qualified" or verdict != entry["verdict"]:
                raise ValueError("invalid qualification verdict")
            promoted_unix = entry.get("promoted_unix")
            if type(promoted_unix) not in (int, float) or not 0 <= promoted_unix < 1e15:
                raise ValueError("invalid promotion time")
            if "canary" in entry:
                canary = entry["canary"]
                if (entry is not self.active or "stable_unix" in entry or type(canary) is not dict
                        or set(canary) != {"offered", "clean_groups"}
                        or any(type(v) is not int or v < 0 for v in canary.values())
                        or canary["clean_groups"] >= live_watcher.RULE["canary_groups"]
                        or canary["clean_groups"] > -(-canary["offered"] // live_watcher.RULE["canary_every"])):
                    raise ValueError("invalid canary state")
            elif type(entry.get("stable_unix")) not in (int, float) or not promoted_unix <= entry["stable_unix"] < 1e15:
                raise ValueError("serving policy lacks a completed canary")
            versions.add(entry["version"])
            baseline, last_promotion = entry["version"], entry["promotion"]
        window = self._active_window
        if window is not None and (type(window) is not dict or set(window) != {"failed", "decisions", "requests"}
                or any(type(v) is not int or v < 0 for v in window.values())
                or not 0 < window["decisions"] <= window["requests"]
                or window["failed"] > window["requests"] + window["decisions"]
                or (window["decisions"] >= CONTRACT["withdrawal"]["window_decisions"]
                    and window["requests"] >= CONTRACT["withdrawal"]["window_requests"])):
            raise ValueError("invalid serving window")
        if (window is not None or self._active_failed_windows) and (
                self.active is None or "canary" in self.active):
            raise ValueError("orphaned serving window")

    def _reset_qualification(self) -> None:
        self.active = self.candidate = self.compare = self.frozen = None
        self._stable = []
        self._active_window, self._active_failed_windows = None, 0

    def _restore_qualification(self, envelope) -> None:
        saved_unix = envelope["saved_unix"]
        now = self.wall()
        if (type(saved_unix) not in (int, float)
                or not now - CONTRACT["retention"]["days"] * 86400 <= saved_unix <= now):
            raise ValueError("stale qualification checkpoint")
        if (envelope["trials_used"], envelope["promotions"]) != (self.trials_used, self.promotions):
            raise ValueError("checkpoint predates a completed review")
        self.active = envelope["active"]
        self._stable = envelope["stable"]
        self._active_window = envelope["active_window"]
        self._active_failed_windows = envelope["active_failed_windows"]
        self._validate_serving_state()
        # A restart discards qualification in flight and its process-local
        # replay clock. A fresh candidate needs fresh held-out traffic.
        candidate = envelope.get("candidate")
        if type(candidate) is dict and candidate.get("state") == "qualifying":
            self.counters["aborted_windows"] += int(bool(candidate.get("current")))
            self.history.append({"version": str(candidate.get("version", "")), "state": "aborted",
                                 "reason": "restart interrupted qualification", "decided_unix": self.wall()})
        elif (type(candidate) is dict and candidate.get("state") in ("qualified", "rejected", "aborted")
              and {"version", "created_unix", "training", "simulator", "triplets"} <= candidate.keys()
              and type(candidate["training"]) is dict and type(candidate["training"].get("real_updates")) is int
              and type(candidate["triplets"]) is list and type(candidate.get("requirements", {})) is dict
              and type(candidate.get("requirements", {"pairs": 1}).get("pairs")) is int):
            self.candidate = candidate
        compare = envelope.get("compare")
        if type(compare) is dict and compare.get("state") == "done" and type(compare.get("results")) is list:
            self.compare = compare
        frozen = envelope.get("frozen")
        if type(frozen) is dict and frozen.get("binding_sha256") == self.binding_sha256:
            arms = frozen.get("arms")
            if (type(arms) is dict and set(arms) == {"bandit", "rl", "rl_dream"} and "frozen_unix" in frozen
                    and all(type(arm) is dict and self._valid_policy(arm.get("policy"))
                            and {"version", "checkpoint_sha256", "real_updates", "synthetic_updates"} <= arm.keys()
                            and arm["version"] == canonical_sha256({
                                "policy": arm["policy"], "checkpoint_sha256": arm["checkpoint_sha256"],
                                "binding_sha256": self.binding_sha256})[:16] for arm in arms.values())):
                self.frozen = frozen

    def _quarantine(self, reason: str) -> None:
        learning_store.quarantine(self.path, self.wall())
        self.quarantined = reason

    def _free_native(self) -> None:
        for handle in (self.handle, self.twin, self.bandit):
            if handle:
                self.lib.isl_free(handle)
        self.handle = self.twin = self.bandit = None

    def _restore(self) -> None:
        with learning_store.checkpoint_lock(self.path):
            self._restore_locked()
            if self._receipt:
                self._receipt.restore_usage(self.counters, restored=self.restored)

    def _restore_locked(self) -> None:
        errors = (*learning_store.ERRORS, KeyError, AttributeError)
        try:
            self._receipt = learning_store.current_receipt(self.path)
            self.trials_used, self.promotions = learning_store.review_counts(
                self.path, CONTRACT["qualification"]["max_trials"])
        except learning_store.ERRORS as exc:
            self.review_error = "unreadable local review counters"
            raise LearningUnavailable(self.review_error) from exc
        if os.path.lexists(self.path):
            try:
                envelope = learning_store.read(self.path)
                expected = envelope.pop("sha256")
                if expected != canonical_sha256(envelope):
                    raise ValueError("checkpoint digest mismatch")
                envelope, decision_ok = learning_store.verify(self.path, envelope, decisions=_DECISIONS)
                if envelope.get("schema") != SCHEMA or envelope.get("binding") != self.binding:
                    raise ValueError("checkpoint belongs to another hardware, model, plan or learner")
                if envelope["trials_used"] > self.trials_used or envelope["promotions"] > self.promotions:
                    # Preserve both files for recovery. Never overwrite evidence of a spent trial.
                    self.review_error = "missing local review counters"
                    raise LearningUnavailable(self.review_error)
                main, twin, bandit = (envelope[key] for key in ("payload", "twin_payload", "bandit_payload"))
                if not all(type(payload) is str and payload for payload in (main, twin, bandit)):
                    raise ValueError("checkpoint is missing native learner state")
                self.handle = self._native(main)
                self.twin = self._native(twin)
                self.bandit = self._native(bandit, self.bandit_config)
            except errors as exc:
                self._free_native()
                self._quarantine(str(exc) if isinstance(exc, ValueError) else "unreadable checkpoint")
            else:
                history = envelope.get("history")
                if type(history) is list:
                    self.history = [row for row in history[-32:] if type(row) is dict
                                    and type(row.get("version")) is str and type(row.get("state")) is str
                                    and type(row.get("reason", "")) is str]
                for key, default in self.counters.items():
                    counters = envelope.get("counters")
                    value = counters.get(key) if type(counters) is dict else None
                    if type(value) is type(default) and 0 <= value < 1e30:
                        self.counters[key] = value
                evaluation = ModelEvaluation(envelope.get("evaluation"))
                try:
                    evaluation.summary()
                    evaluation.criterion()
                except errors:
                    pass
                else:
                    self.evaluation = evaluation
                records = envelope.get("preemptions")
                if type(records) is list:
                    self.preemptions = records[-CONTRACT["preemption"]["samples"]:]
                reason = envelope.get("replay_suspended")
                self.replay_suspended = reason if type(reason) is str else None
                try:
                    self.preemption_summary()
                except errors:
                    self.preemptions = []
                allowance = envelope.get("dream_allowance")
                if type(allowance) is int and 0 <= allowance <= CONTRACT["dreaming"]["allowance_cap"]:
                    self._dream_allowance = allowance
                stops = envelope.get("empty_dreams")
                if (type(stops) is list and len(stops) <= CONTRACT["dreaming"]["empty_slice_limit"]
                        and all(reason in ("model too uncertain", "no state with enough real support")
                                for reason in stops)):
                    self._empty_dreams = stops
                try:
                    if not decision_ok:
                        raise ValueError("unauthenticated serving decision")
                    self._restore_qualification(envelope)
                    if self._receipt is None or self._receipt.digest != expected:
                        raise ValueError("superseded or interrupted qualification checkpoint")
                except errors as exc:
                    self._reset_qualification()
                    self._quarantine(str(exc) if isinstance(exc, ValueError) else "invalid qualification state")
                    self.history = [{k: row[k] for k in ("version", "state", "reason", "decided_unix") if k in row}
                                    for row in self.history]
                self.restored = True
        if not self.handle:
            try:
                self.handle = self._native(None)
                self.twin = self._native(None)
                self.bandit = self._native(None, self.bandit_config)
            except ValueError as exc:
                self._free_native()
                raise LearningUnavailable("the serving learner refused its configuration") from exc
        cutoff = self.wall() - CONTRACT["retention"]["days"] * 86400.0
        for handle in (self.handle, self.twin, self.bandit):
            self.lib.isl_prune(handle, cutoff)

    def _checkpoint(self, handle) -> bytes:
        needed = C.c_size_t(0)
        self.lib.isl_checkpoint(handle, None, 0, C.byref(needed))
        buffer = (C.c_uint8 * needed.value)()
        if self.lib.isl_checkpoint(handle, buffer, needed.value, C.byref(needed)) != 0:
            raise LearningUnavailable("checkpoint failed")
        return bytes(buffer)

    def save(self, *, wait: bool = True) -> None:
        """Persist atomically. Under the lock only a consistent snapshot is taken (native state
        bytes, a JSON copy of the rest); encoding, digest, write and fsync run in a writer thread
        unless ``wait`` (shutdown, explicit control), so serving never waits for the disk."""
        with self._lock:
            if self.handle is None or self._blocker == "superseded":
                return
            main, twin, bandit = (self._checkpoint(self.handle), self._checkpoint(self.twin),
                                  self._checkpoint(self.bandit))
            if len(main) + len(twin) + len(bandit) > CONTRACT["retention"]["checkpoint_bytes"]:
                raise LearningUnavailable("learner state exceeds its storage budget")
            rest = json.loads(json.dumps({
                "candidate": self.candidate, "active": self.active, "compare": self.compare,
                "stable": self._stable, "promotions": self.promotions,
                "active_window": self._active_window, "active_failed_windows": self._active_failed_windows,
                "history": self.history[-32:], "trials_used": self.trials_used, "counters": self.counters,
                "evaluation": self.evaluation.data, "preemptions": self.preemptions[-CONTRACT["preemption"]["samples"]:],
                "replay_suspended": self.replay_suspended, "dream_allowance": self._dream_allowance,
                "empty_dreams": self._empty_dreams,
                "frozen": self.frozen, "bandit_payload": base64.b64encode(bandit).decode("ascii")}))
            saved_unix = self.wall()
            self._dirty = False
            self._last_save_ns = self.clock_ns()
            with self._save_lock:
                force = wait or bool(self._save_job and self._save_job[-1])
                self._save_job = (main, twin, rest, saved_unix, force)
                writer = self._writer
                if writer is None or not writer.is_alive():
                    writer = self._writer = threading.Thread(target=self._write_loop, name="ironmule-learning-save",
                                                             daemon=True)
                    writer.start()
        if wait:
            writer.join()

    def _write_loop(self) -> None:
        while True:
            with self._save_lock:
                job, self._save_job = self._save_job, None
                if job is None:
                    self._writer = None
                    return
            main, twin, rest, saved_unix, force = job
            envelope = {"schema": SCHEMA, "binding": self.binding, "saved_unix": saved_unix,
                        "payload": base64.b64encode(main).decode("ascii"),
                        "twin_payload": base64.b64encode(twin).decode("ascii"), **rest}
            try:
                signed = learning_store.seal(self.path, envelope, decisions=_DECISIONS)
                signed["sha256"] = canonical_sha256(signed)
                with self._receipt_lock:
                    self._receipt = learning_store.write_reviewed(
                        self.path, signed, CONTRACT["qualification"]["max_trials"], self._receipt)
                self.last_save_unix, self.save_error = saved_unix, None
            except learning_store.Superseded:
                self._superseded()
                self.save_error = self.reason
                continue  # never append an obsolete snapshot as the latest experience
            except learning_store.ERRORS:
                self.save_error = "the learning state could not be written"
                self._dirty = True  # retried at the next save point
            # The shared journal is an independent copy. Its writer never
            # touches a native handle or holds the scheduler's lock.
            try:
                history = canonical_sha256(rest["history"])
                if (not force and self.journal_error is None and history == self._journal_history
                        and self._journal_time is not None and saved_unix - self._journal_time < CONTRACT["archive_every_s"]):
                    continue
                digest = canonical_sha256({k: v for k, v in envelope.items() if k not in ("sha256", "saved_unix")})
                if digest == self._journal_digest:
                    continue
                # The research archive contains no local authority to restore a scheduler.
                checkpoint = json.dumps({**envelope, "sha256": canonical_sha256(envelope)},
                                        sort_keys=True, allow_nan=False).encode()
                active = rest["active"]
                payload = {"saved_unix": saved_unix, "checkpoint_sha256": canonical_sha256(checkpoint),
                           "version": active["version"] if active else "reference",
                           "promotions": rest["promotions"], "history": rest["history"],
                           "transitions": rest["counters"]["transitions"]}
                self.journal_id = Memory(self._experience_root).append(
                    "live_checkpoint", self.binding, payload, artifacts={"checkpoint.json": checkpoint})
                self.journal_error = None
                self._journal_digest, self._journal_history, self._journal_time = digest, history, saved_unix
            except Exception:  # noqa: BLE001 - an unavailable journal must not stop local serving
                self.journal_error = "the live checkpoint could not be archived"
                self._dirty = True

    def _native_status(self, handle) -> _Status:
        out = _Status()
        self.lib.isl_status(handle, C.byref(out))
        return out

    def _policy(self, handle) -> list[int]:
        out = (C.c_uint32 * STATES)()
        self.lib.isl_policy(handle, out)
        return list(out)

    # ---- request bookkeeping (any thread) ----

    def arrived(self, request_id: str, t_ns: int, request: Any = None) -> None:
        if not self.eligible:
            return  # nothing would ever close these entries
        with self._track:
            self._live[request_id] = [t_ns, None]
            if request is not None:  # metadata only: when, how long a prompt, how many tokens allowed
                self._arrivals.append((t_ns, sum(len(content) for _, content in request.messages),
                                       int(request.max_tokens)))
            if self._last_arrival is not None:
                gap = max((t_ns - self._last_arrival) / 1e9, 1e-3)
                self._gap_s = gap if self._gap_s is None else 0.8 * self._gap_s + 0.2 * gap
            self._last_arrival = t_ns
            self._last_activity_ns = max(self._last_activity_ns, t_ns)

    def rejected(self, t_ns: int) -> None:
        if not self.eligible:
            return
        with self._track:
            self._rejections.append(t_ns)
            self.counters["rejections"] += 1

    def ended(self, request_id: str, t_ns: int) -> None:
        with self._track:
            entry = self._live.get(request_id)
            if entry is not None and entry[1] is None:
                entry[1] = t_ns

    def _rate(self, now_ns: int) -> float:
        with self._track:
            if self._gap_s is None or self._last_arrival is None:
                return 0.0
            idle = max((now_ns - self._last_arrival) / 1e9, 0.0)
            return 1.0 / max(self._gap_s, idle, 1e-3)

    @staticmethod
    def _state(queue: int, waiting: list[tuple[int, Any]], rate: float, now_ns: int) -> _State:
        """Decision-time metadata: queue size, arrival rate, and for the oldest waiting requests
        their ages and prompt sizes (cumulative, so a width k reads the first k). Never text."""
        head = waiting[0][1] if waiting else None
        prompt = sum(len(content) for _, content in head.messages) if head is not None else 0
        state = _State(float(queue), rate, float(prompt), float(head.max_tokens if head is not None else 0))
        age = chars = 0.0
        for k in range(WAITING):
            if k < len(waiting):
                submitted, request = waiting[k]
                age += max(0.0, (now_ns - submitted) / 1e9)
                chars += sum(len(content) for _, content in request.messages)
            state.age_cum[k], state.chars_cum[k] = age, chars
        return state

    # ---- decisions (scheduler thread) ----

    @property
    def eligible(self) -> bool:
        return self.reason is None and self.handle is not None

    def _table_action(self, table: list[int] | None, state: _State) -> int:
        if table is None:
            return 0
        index = self.lib.isl_bin(self.handle, C.byref(state))
        return int(table[index]) if index < STATES and int(table[index]) < len(self.actions) else 0

    def decide(self, queue: int, waiting: list[tuple[int, Any]], explore: bool = True) -> Decision | None:
        """The group to start now, or None when the reference path is not learnable here.
        ``waiting``: (submitted_ns, request) of the oldest waiting requests, head first."""
        if not self.eligible:
            return None
        now = self.clock_ns()
        with self._lock:
            state = self._state(queue, waiting, self._rate(now), now)
            self._observed_version = None
            if self.evaluating is not None:  # P3: a frozen arm serves; nothing is learned or explored
                self._pending = None
                arm = self.evaluating
                action = self._arm_action(arm, queue, state)
                width, gather = self.actions[action]
                return Decision(width, gather, action, f"evaluate:{arm}")
            serving = self.active
            canary = serving.get("canary") if serving else None
            if canary:
                # No exploration during a canary. The remaining decisions
                # still use the previous stable scheduler.
                if canary["offered"] % live_watcher.RULE["canary_every"]:
                    serving = self._stable[-1] if self._stable else None
                canary["offered"] += 1
            action = self._table_action(serving["policy"] if serving else None, state)
            source = "learned" if serving else "reference"
            guard = CONTRACT["exploration"]["queue_guard"] * self.max_pending
            if not canary and explore and self.mode == "active" and self._cooldown == 0 and queue < guard:
                out = _Decision()
                started = time.perf_counter_ns()
                mask = (1 << len(self.actions)) - 1
                if self.lib.isl_decide(self.handle, C.byref(state), mask, 1, C.byref(out)) == 0 and out.explored:
                    action, source = int(out.action), "explore"
                    self.counters["explorations"] += 1
                self.counters["learning_cpu_ns"] += time.perf_counter_ns() - started
            if serving is not None and source == "learned":
                self._observed_version = serving["version"]
            self._pending = ({"t0": now, "state": state, "action": action, "source": source}
                             if self.mode == "active" else None)
            width, gather = self.actions[action]
            return Decision(width, gather, action, source)

    def complete(self, sessions: list[Any], *, refused: bool, gather_waited_ns: int, queue_after: int,
                 next_waiting: list[tuple[int, Any]]) -> None:
        """Close the interval opened by the last decision with what actually happened."""
        if not self.eligible:
            return
        now = self.clock_ns()
        self._last_activity_ns = max(self._last_activity_ns, now)
        with self._lock:
            pending, self._pending = self._pending, None
            observed, self._observed_version = self._observed_version, None
            if self.active is not None:
                if observed == self.active["version"]:
                    self._watch_active(sessions, refused=refused)
                elif self.active.get("canary") and self._stable and observed == self._stable[-1]["version"]:
                    if self._serving_failures(sessions, refused):
                        self._withdraw("previous stable policy deteriorated during canary", reference=True)
            if pending is None or self.mode != "active":
                self._forget(now)
                return
            action = pending["action"]
            if refused and self.actions[action][0] > 1:
                # The backend's gate ran this group alone: credit what ran, never what was proposed.
                self.counters["overridden"] += 1
                single = (1, 0) if gather_waited_ns == 0 else None
                action = self.actions.index(single) if single in self.actions else None
            t0 = pending["t0"]
            rows = [self._row(item, now) for item in sessions]
            ok = [r for r in rows if r["outcome"] == "ok"]
            failed = sum(r["outcome"] == "failed" for r in rows)
            with self._track:
                rejected = sum(1 for t in self._rejections if t <= now)  # since the last closed interval
                area = sum(max(0, min(end if end is not None else now, now) - max(arrive, t0)) / 1e9
                           for arrive, end in self._live.values() if arrive < now)
            self._forget(now)
            bad = len(rows) - len(ok) + rejected
            ttft_sum = sum(r["ttft_s"] or 0.0 for r in ok)
            dispatched = [item.dispatched_ns for item in sessions if item.dispatched_ns is not None]
            ends = [item.end_ns for item in sessions if item.end_ns is not None]
            service = max(0.0, (max(ends) - min(dispatched)) / 1e9) if dispatched and ends else 0.0
            successes = [item for item in sessions if (item.outcome or "failed") == "ok"]
            # RSI3-LIVE (f): known only if every successful member has one; missing is never zero.
            first_known = bool(successes) and bool(dispatched) and all(item.first_ns is not None for item in successes)
            firsts = [(item.first_ns - min(dispatched)) / 1e9 for item in successes] if first_known else []
            first_exec = max(0.0, sum(firsts) / len(firsts)) if firsts else 0.0
            cost = area + CONTRACT["reward"]["ttft_weight"] * ttft_sum + self.penalty_s * bad
            record = {"unix": self.wall(), "source": pending["source"], "proposed": pending["action"],
                      "executed": action, "queue": pending["state"].queue,
                      "arrival_rate": pending["state"].arrival_rate, "next_queue": queue_after,
                      "interval_s": (now - t0) / 1e9, "gather_waited_s": gather_waited_ns / 1e9,
                      "service_s": service, "area_s": area, "ttft_sum_s": ttft_sum, "rejected": rejected,
                      "failed": failed, "cost": cost, "requests": rows}
            if action is None:
                self.counters["dropped"] += 1
            else:
                nxt = self._state(queue_after, next_waiting, self._rate(now), now)
                transition = _Transition(pending["state"], nxt, action, len(rows), len(ok), bad, int(first_known),
                                         (now - t0) / 1e9, service, ttft_sum, first_exec, area, self.wall())
                started = time.perf_counter_ns()
                # Predicted before this transition is learned: an out-of-sample forecast.
                forecast = _Decision()
                grant = 0
                if self.lib.isl_predict(self.handle, C.byref(pending["state"]), action, C.byref(forecast)) == 0:
                    self.evaluation.add(forecast, service=service, first=first_exec if firsts else None,
                                        ttft_sum=ttft_sum, members=len(rows), clean=not bad)
                    record["forecast"] = {"service_s": forecast.predicted_service_s,
                                          "first_s": forecast.predicted_first_s,
                                          "known_wait_s": forecast.known_wait_s,
                                          "ttft_sum_s": forecast.predicted_ttft_sum_s,
                                          "ttft_sum_std": forecast.predicted_ttft_std,
                                          "supported": bool(forecast.supported)}
                    surprised = (not forecast.supported or abs(service - forecast.predicted_service_s)
                                 > forecast.predicted_service_std)
                    grant = (0 if not firsts else CONTRACT["dreaming"]["grant_new_information"] if surprised
                             else CONTRACT["dreaming"]["grant_expected"])
                accepted = [self.lib.isl_observe(h, C.byref(transition)) == 0
                            for h in (self.handle, self.twin, self.bandit)]
                self._recent_bins.append(self.lib.isl_bin(self.handle, C.byref(pending["state"])))
                self.counters["learning_cpu_ns"] += time.perf_counter_ns() - started
                if all(accepted):
                    self._dream_allowance = min(self._dream_allowance + grant, CONTRACT["dreaming"]["allowance_cap"])
                    self._empty_dreams.clear()
                    self.counters["transitions"] += 1
                    self._dirty = True
                else:
                    self.counters["dropped"] += 1
            slow = any((r["ttft_s"] or 0.0) > CONTRACT["exploration"]["ttft_slo_s"] for r in ok)
            if bad or slow:
                self._cooldown = CONTRACT["exploration"]["cooldown_decisions"]
            elif self._cooldown:
                self._cooldown -= 1
            if self.log is not None:
                self.log.append(record)
            if self._dirty and now - self._last_save_ns >= CONTRACT["save_every_s"] * 1e9:
                self.save(wait=False)  # busy servers persist too; the disk work is off this thread

    @staticmethod
    def _row(item: Any, now: int) -> dict[str, Any]:
        end = item.end_ns or now
        first, tokens = item.first_ns, int(getattr(item, "tokens", 0) or 0)
        return {"queue_s": ((item.dispatched_ns or end) - item.submitted_ns) / 1e9,
                "ttft_s": None if first is None else (first - item.submitted_ns) / 1e9,
                "itl_s": None if first is None or tokens < 2 else (end - first) / 1e9 / (tokens - 1),
                "e2e_s": (end - item.submitted_ns) / 1e9, "tokens": tokens, "outcome": item.outcome or "failed"}

    def _forget(self, now: int) -> None:
        with self._track:
            for key in [k for k, (_, end) in self._live.items() if end is not None and end <= now]:
                del self._live[key]
            self._rejections = [t for t in self._rejections if t > now]

    # ---- withdrawal of a qualified policy: ordinary observations may only take it away ----

    @staticmethod
    def _serving_failures(sessions, refused: bool) -> int:
        failures = sum(item.outcome not in ("ok", "cancelled") for item in sessions)
        slow = any(item.outcome == "ok" and (item.first_ns is None
                   or not 0 <= item.first_ns - item.submitted_ns <= CONTRACT["exploration"]["ttft_slo_s"] * 1e9)
                   for item in sessions)
        return max(failures, int(refused)) + int(slow)

    def _watch_active(self, sessions: list[Any], *, refused: bool = False) -> None:
        if self.active is None or not sessions:
            return
        failures = self._serving_failures(sessions, refused)
        self._dirty = True
        canary = self.active.get("canary")
        if canary:
            if failures:
                self._withdraw("canary failure or first-token SLO breach")
            elif all(item.outcome == "ok" for item in sessions):
                canary["clean_groups"] += 1
                if canary["clean_groups"] == live_watcher.RULE["canary_groups"]:
                    self.active.pop("canary")
                    self.active["stable_unix"] = max(self.wall(), self.active["promoted_unix"])
                    self.history.append({"version": self.active["version"], "state": "stable",
                                         "decided_unix": self.active["stable_unix"]})
                    self.save(wait=False)
            return
        rule = CONTRACT["withdrawal"]
        window = self._active_window = self._active_window or {"failed": 0, "decisions": 0, "requests": 0}
        window["failed"] += failures
        window["decisions"] += 1
        window["requests"] += len(sessions)
        if window["decisions"] >= rule["window_decisions"] and window["requests"] >= rule["window_requests"]:
            self._active_failed_windows = self._active_failed_windows + 1 if window["failed"] else 0
            self._active_window = None
            if self._active_failed_windows >= rule["failed_windows_in_a_row"]:
                self._withdraw("failed requests or first-token SLO breaches under the learned policy in "
                               f"{self._active_failed_windows} windows in a row")

    def _revocation_path(self, version: str) -> Path:
        return learning_store.marker(self.path, canonical_sha256(version))

    def _withdraw(self, reason: str, *, reference: bool = False) -> None:
        if self.candidate and self.candidate["state"] == "qualifying":
            self.candidate.update(state="aborted", current=None, waiting=None)
            self.history.append({"version": self.candidate["version"], "state": "aborted", "reason": reason,
                                 "decided_unix": self.wall()})
        if self.active is None:
            return
        revoked = [self.active, *self._stable] if reference else [self.active]
        # A small durable marker invalidates a stale asynchronous checkpoint
        # even if the process exits before the full snapshot is written.
        try:
            for entry in revoked:
                learning_store.revoke(self.path, canonical_sha256(entry["version"]))
        except learning_store.ERRORS:
            self._quarantine("withdrawal marker could not be written")
        if reference:
            self._stable.clear()
        previous = self._stable.pop() if self._stable else None
        self.history.append({"version": self.active["version"], "state": "withdrawn", "reason": reason,
                             "restored": previous["version"] if previous else "reference", "decided_unix": self.wall()})
        self.counters["withdrawals"] += 1
        self.active = previous
        self._active_window = None
        self._active_failed_windows = 0
        self._dirty = True
        self.save(wait=False)

    def _requirements(self):
        return live_watcher.requirements(CONTRACT["qualification"]["pairs"], self.promotions)

    def _superseded(self) -> None:
        # Never withdraw or overwrite a decision owned by the other server.
        self._blocker = "superseded"
        self.reason = "another worker saved newer learning state. Restart this server to resume."
        self.review_error = self.reason

    def _record_review(self, *, passed: bool) -> None:
        try:
            with self._receipt_lock:
                learning_store.record_review(self.path, CONTRACT["qualification"]["max_trials"],
                                             self.trials_used, self.promotions, passed=passed, expected=self._receipt)
        except learning_store.Superseded as exc:
            self._superseded()
            raise ValueError(self.review_error) from exc
        except learning_store.ERRORS as exc:
            self.review_error = "qualification paused because local review counters could not be committed"
            raise ValueError(self.review_error) from exc
        self.trials_used += 1

    def _proof_digest(self, entry):
        return canonical_sha256({"binding_sha256": self.binding_sha256, **{
            key: entry[key] for key in ("version", "policy", "proof", "baseline", "promotion")}})

    def _promote(self, policy, version, verdict, proof, **extra):
        if self.active:
            self._stable.append(self.active)
        self.active = {"version": version, "policy": list(policy), "verdict": verdict, "promoted_unix": self.wall(),
                       "canary": {"offered": 0, "clean_groups": 0}, "proof": proof,
                       "baseline": self._stable[-1]["version"] if self._stable else "reference",
                       "promotion": self.promotions + 1, **extra}
        self.active["proof_sha256"] = self._proof_digest(self.active)
        self.promotions += 1
        self._active_failed_windows, self._active_window = 0, None
        self._dirty = True

    # ---- candidates, replay qualification and comparison (idle, scheduler thread) ----

    def _normalized(self, policy: list[int]) -> list[int]:
        """Map an action to the reference where it behaves the same over the bin's whole queue range."""
        bins = CONTRACT["state_bins"]
        per_queue = bins["rate"] * bins["prompt"]
        ref_width, ref_gather = self.actions[0]
        out = []
        for index, action in enumerate(policy):
            low, high = bins["queue"][index // per_queue]
            width, gather = self.actions[action]
            same = gather == ref_gather and all(min(q, width) == min(q, ref_width) for q in range(low, min(high, 64) + 1))
            out.append(0 if same else action)
        return out

    def _maybe_candidate(self) -> None:
        q = CONTRACT["qualification"]
        if (self.review_error or self.trials_used >= q["max_trials"] or self.active and self.active.get("canary")
                or (self.candidate is not None and self.candidate.get("state") == "qualifying")):
            return
        native = self._native_status(self.handle)
        since = self.candidate["training"]["real_updates"] if self.candidate else 0
        if native.real_updates < since + q["candidate_every"]:
            return
        policy = self._normalized(self._policy(self.handle))
        known = {tuple(h["policy"]) for h in self.history if "policy" in h}
        if self.active:
            known.add(tuple(self.active["policy"]))
        coverage = (sum(1 for b in self._recent_bins if b < STATES and policy[b]) / len(self._recent_bins)
                    if self._recent_bins else 0.0)
        if coverage < q["min_coverage"] or tuple(policy) in known:
            return  # it would act like the reference on most real decisions: no trial spent on it
        checkpoint = canonical_sha256(self._checkpoint(self.handle))
        version = canonical_sha256({"policy": policy, "checkpoint_sha256": checkpoint,
                                    "binding_sha256": self.binding_sha256})[:16]
        if learning_store.revoked(self.path, canonical_sha256(version)):
            return
        self.candidate = {
            "version": version,
            "policy": policy, "coverage": coverage, "state": "qualifying", "triplets": [], "current": None,
            "baseline": self.active["version"] if self.active else "reference",
            "requirements": self._requirements(),
            "verdict": None,
            "created_unix": self.wall(), "frozen_ns": self.clock_ns(), "waiting": None,
            "training": {"real_updates": native.real_updates, "experience": native.ring_len,
                         "checkpoint_sha256": checkpoint},
            "simulator": {"model_observations": native.model_observations, "drift_resets": native.drift_resets,
                          "synthetic_updates": native.synthetic_updates, "rollouts": native.rollouts,
                          "dreaming": self.dreaming},
        }
        self.history.append({"version": self.candidate["version"], "state": "created", "policy": policy,
                             "decided_unix": self.wall()})
        self._dirty = True

    def _traces(self, *, after_ns: int | None = None, before_ns: int | None = None,
                ends: list[int] | None = None) -> list[list[tuple]]:
        """Consecutive recorded arrivals as replay traces: offsets with gaps capped, prompt sizes and
        output limits capped, never text."""
        q = CONTRACT["qualification"]
        with self._track:
            rows = [r for r in self._arrivals
                    if (after_ns is None or r[0] > after_ns) and (before_ns is None or r[0] < before_ns)]
        size, out = q["trace_requests"], []
        for start in range(0, len(rows) - size + 1, size):
            chunk, offset, trace = rows[start:start + size], 0.0, []
            for index, (t, chars, max_tokens) in enumerate(chunk):
                if index:
                    offset += min((t - chunk[index - 1][0]) / 1e9, q["max_gap_s"])
                trace.append((offset, chars, min(max_tokens, q["max_tokens_cap"])))
            out.append(trace)
            if ends is not None:
                ends.append(chunk[-1][0])
        return out

    ARMS_P3 = ("reference", "queue_rule", "bandit", "rl", "rl_dream")

    def _arm_action(self, arm: str, queue: int, state: _State) -> int:
        """The catalogue action a named P3 arm takes: reference, queue_rule, fixed:<index>, or a
        frozen learned table (bandit, rl, rl_dream)."""
        if arm == "reference":
            return 0
        if arm == "queue_rule":
            pair = (1, 0) if queue <= 1 else (min(4, self.capacity), 0)
            return self.actions.index(pair) if pair in self.actions else 0
        if arm.startswith("fixed:"):
            return int(arm.split(":", 1)[1])
        return self._table_action(self.frozen["arms"][arm]["policy"], state)

    def _valid_arm(self, arm: str) -> bool:
        if arm in ("reference", "queue_rule"):
            return True
        if arm.startswith("fixed:"):
            index = arm.split(":", 1)[1]
            return index.isdigit() and int(index) < len(self.actions)
        return self.frozen is not None and arm in self.frozen["arms"]

    def _chooser(self, arm: str | list[int] | int) -> Callable[..., tuple[int, int]]:
        """(queue, waiting [(submitted_ns, request)], arrival rate, now_ns) -> (width, gather_ms)."""
        def choose(queue: int, waiting: list[tuple[int, Any]], rate: float, now_ns: int) -> tuple[int, int]:
            if arm == "reference":
                return self.actions[0]
            if arm == "queue_rule":
                return (1, 0) if queue <= 1 else (min(4, self.capacity), 0)
            if isinstance(arm, int):
                return self.actions[arm]
            with self._lock:
                return self.actions[self._table_action(arm, self._state(queue, waiting, rate, now_ns))]
        return choose

    def _window(self, result: dict[str, Any]) -> dict[str, Any]:
        return live_watcher.measure(result, CONTRACT["reward"]["ttft_weight"], self.penalty_s)

    def _replay_budget_left(self) -> bool:
        return (self.counters["replay_ns_hour"] < CONTRACT["qualification"]["replay_s_per_hour"] * 1e9
                and self.replay_suspended is None and self.replay_blocked is None)

    def preempted(self, record: dict[str, Any]) -> None:
        """A real request that arrived during a replay window (RSI3-LIVE (d)): its timeline in
        seconds from arrival. Above the preemption limit at the 95th percentile, replay stops."""
        with self._lock:
            self.preemptions = (self.preemptions + [record])[-CONTRACT["preemption"]["samples"]:]
            waits = sorted(r["extra_wait_s"] for r in self.preemptions)
            p95 = waits[min(len(waits) - 1, math.ceil(0.95 * len(waits)) - 1)]
            limit = CONTRACT["preemption"]["p95_limit_s"]
            if p95 > limit and self.replay_suspended is None:
                self.replay_suspended = (f"real requests waited {p95 * 1000:.0f} ms (p95 of {len(waits)}) for replay "
                                         f"to yield, above {limit * 1000:.0f} ms; replay qualification is suspended")
                self.history.append({"version": "replay", "state": "suspended", "reason": self.replay_suspended,
                                     "decided_unix": self.wall()})
            self._dirty = True

    def preemption_summary(self) -> dict[str, Any]:
        records = self.preemptions
        def p95(values):
            values = sorted(values)
            return values[min(len(values) - 1, math.ceil(0.95 * len(values)) - 1)] if values else None
        out = {"samples": len(records), "p95_extra_wait_s": p95([r["extra_wait_s"] for r in records]),
               "limit_s": CONTRACT["preemption"]["p95_limit_s"], "suspended": self.replay_suspended,
               "blocked": self.replay_blocked, "by_phase": {}}
        for phase in ("prestart", "prefill", "decode", "drain"):
            rows = [r for r in records if r["phase"] == phase]
            if rows:
                out["by_phase"][phase] = {
                    "samples": len(rows), "p95_extra_wait_s": p95([r["extra_wait_s"] for r in rows]),
                    "max_extra_wait_s": max(r["extra_wait_s"] for r in rows),
                    "median_detect_s": statistics.median(r["detect_s"] for r in rows),
                    "median_drain_s": statistics.median(r["drain_s"] for r in rows),
                    "median_handoff_s": statistics.median(r["handoff_s"] for r in rows),
                    "max_schedule_to_dispatch_s": max(r.get("schedule_to_dispatch_s", 0.0) for r in rows),
                    "median_first_after_dispatch_s": statistics.median(
                        r["first_after_dispatch_s"] for r in rows if r["first_after_dispatch_s"] is not None)
                    if any(r["first_after_dispatch_s"] is not None for r in rows) else None}
        return out

    def _run_window(self, replay: Callable, trace: list[tuple], arm: Any, preempted: Callable[[], bool]):
        started = time.monotonic_ns()
        self._lock.release()  # admission and status stay responsive while the backend runs the window
        try:
            result = replay(trace, self._chooser(arm), preempted)
        finally:
            self._lock.acquire()
        self.counters["replay_ns_hour"] += time.monotonic_ns() - started
        if self.handle is None:
            return None  # closed while the window ran: nothing native may be touched any more
        if result is None:
            self.counters["aborted_windows"] += 1
            return None
        self.counters["replay_windows"] += 1
        return dict(self._window(result), trace_sha256=canonical_sha256(trace))

    def _qualify_step(self, replay: Callable, preempted: Callable[[], bool]) -> None:
        candidate = self.candidate
        current = candidate["current"]
        if current is None:
            # Consume each block of post-freeze arrivals once, including
            # across ring wraparound. Repeating a trace adds no evidence.
            ends = []
            traces = self._traces(after_ns=candidate["frozen_ns"], ends=ends)
            used = {t["trace_sha256"] for t in candidate["triplets"]}
            for end, trace in zip(ends, traces, strict=True):
                candidate["frozen_ns"] = end
                if canonical_sha256(trace) not in used:
                    break
            else:
                candidate["waiting"] = "new, distinct held-out traffic recorded after the freeze"
                return
            candidate["waiting"] = None
            current = candidate["current"] = {"order": live_watcher.order(len(used)), "windows": {}, "trace": trace}
        arm = current["order"][len(current["windows"])]
        baseline = self.active["policy"] if self.active else "reference"
        window = self._run_window(replay, [tuple(row) for row in current["trace"]],
                                  candidate["policy"] if arm == "B" else baseline, preempted)
        if self.candidate is not candidate or candidate.get("current") is not current:
            return  # paused or rolled over while the window ran
        if window is None:
            candidate["current"] = None  # an interrupted triplet is discarded
            return
        current["windows"][arm] = window
        self._dirty = True
        if len(current["windows"]) == 3:
            candidate["current"] = None
            self._close_triplet(current["windows"], current["order"])

    def _check_triplet(self, windows, order, previous, *, gain_bp=None):
        return live_watcher.check(windows, order, previous, requests=CONTRACT["qualification"]["trace_requests"],
                                  weight=CONTRACT["reward"]["ttft_weight"],
                                  gain_bp=self._requirements()["gain_bp"] if gain_bp is None else gain_bp)

    def _close_triplet(self, windows: dict[str, dict[str, Any]], order: list[str]) -> None:
        triplets = self.candidate["triplets"]
        try:
            if self.candidate.get("baseline", "reference") != (self.active["version"] if self.active else "reference"):
                raise ValueError("changed serving version")
            if learning_store.revoked(self.path, canonical_sha256(self.candidate["version"])):
                raise ValueError("candidate version was withdrawn")
            triplets.append(self._check_triplet(windows, order, triplets))
            verdict = judge(self.lib, triplets, pairs=self._requirements()["pairs"])
        except ValueError as exc:
            verdict = {"status": "rejected", "reason": str(exc), "triplets": len(triplets)}
        verdict["watcher"] = self._requirements()
        self.candidate["verdict"] = verdict
        if verdict["status"] == "incomplete":
            return
        try:
            self._record_review(passed=verdict["status"] == "qualified")
        except ValueError as exc:
            verdict = self.candidate["verdict"] = {"status": "aborted", "reason": str(exc)}
        self.candidate["state"] = verdict["status"]
        self.candidate["decided_unix"] = self.wall()
        self.history.append({k: self.candidate[k] for k in ("version", "state", "verdict", "decided_unix")})
        if verdict["status"] == "qualified":
            self._promote(self.candidate["policy"], self.candidate["version"], verdict, triplets)
        self.save(wait=False)

    def _compare_step(self, replay: Callable, preempted: Callable[[], bool]) -> None:
        job = self.compare
        if job["selection_windows"] is None:
            traces = self._traces(before_ns=job["frozen_ns"])
            if not traces:
                job.update(state="failed", reason="no recorded traffic before the request to select the best fixed arm")
                return
            job["selection_windows"], job["selection_trace"] = {}, traces[-1]
        if len(job["selection_windows"]) < len(self.actions):
            index = len(job["selection_windows"])
            window = self._run_window(replay, [tuple(r) for r in job["selection_trace"]], index, preempted)
            if window is not None:
                job["selection_windows"][str(index)] = window
                if len(job["selection_windows"]) == len(self.actions):
                    job["best_fixed"] = min(range(len(self.actions)),
                                            key=lambda i: job["selection_windows"][str(i)]["cost"])
            return
        needed = CONTRACT["compare"]["holdout_traces"]
        if job.get("holdout") is None:
            traces = self._traces(after_ns=job["frozen_ns"])
            if len(traces) < needed:
                job.update(state="waiting", reason=f"held-out traffic: {len(traces)} of {needed} traces recorded")
                return
            job["holdout"] = traces[:needed]  # frozen: every arm replays the same arrivals
        traces = [[tuple(r) for r in trace] for trace in job["holdout"]]
        job.update(state="running", reason=None)
        k = len(job["results"])
        if k == needed:
            return
        rotation = ARMS[k % len(ARMS):] + ARMS[:k % len(ARMS)]
        done = job.setdefault("current", {})
        arm = rotation[len(done)]
        frozen = {"best_fixed": job["best_fixed"], "rl": job["policies"]["rl"], "rl_dream": job["policies"]["rl_dream"]}
        window = self._run_window(replay, traces[k], frozen.get(arm, arm), preempted)
        if window is None:
            job["current"] = {}  # an interrupted trace is repeated from its first arm
            return
        done[arm] = window
        if len(done) == len(ARMS):
            job["results"].append(done)
            job["current"] = {}
            if len(job["results"]) == needed:
                job.update(state="done", report=self._report(job["results"]), finished_unix=self.wall())
                self.history.append({"version": "compare", "state": "done", "decided_unix": self.wall()})
        self._dirty = True

    def _report(self, results: list[dict[str, dict[str, Any]]]) -> dict[str, Any]:
        gain = CONTRACT["qualification"]["min_gain"]
        out: dict[str, Any] = {"traces": len(results), "arms": {}}
        for arm in ARMS:
            costs = [r[arm]["cost"] for r in results]
            out["arms"][arm] = {
                "mean_cost": statistics.fmean(costs),
                "cost_ratio_vs_reference": statistics.fmean(r[arm]["cost"] / r["reference"]["cost"] for r in results),
                "p95_ttft_s": statistics.fmean(r[arm]["p95_ttft_s"] or 0.0 for r in results),
                "tok_s": statistics.fmean(r[arm]["tok_s"] for r in results),
                "failed": sum(r[arm]["failed"] for r in results),
                "outputs_match_reference": all(r[arm]["outputs_sha256"] and
                                               r[arm]["outputs_sha256"] == r["reference"]["outputs_sha256"]
                                               for r in results)}
        simple = [min(r["best_fixed"]["cost"], r["queue_rule"]["cost"]) for r in results]
        for arm in ("rl", "rl_dream"):
            out["arms"][arm]["beats_best_simple"] = sum(r[arm]["cost"] < (1 - gain) * s for r, s in zip(results, simple))
        out["dreaming_vs_rl"] = statistics.fmean(r["rl_dream"]["cost"] / r["rl"]["cost"] for r in results)
        out["release"] = (out["arms"]["rl_dream"]["beats_best_simple"] == len(results)
                          and out["arms"]["rl_dream"]["outputs_match_reference"]
                          and out["arms"]["rl_dream"]["failed"] == 0)
        return out

    # ---- idle work (scheduler thread, nothing waiting) ----

    def idle(self, preempted: Callable[[], bool], replay: Callable | None = None) -> None:
        """Dream in bounded slices, freeze candidates, run one replay window, save. Demand preempts."""
        if not self.eligible or self.mode != "active" or self.evaluating is not None:
            return  # an evaluated arm serves alone: no dreams, replay or saves compete with it
        outer = preempted
        preempted = lambda: outer() or self.mode != "active"  # noqa: E731 - a pause also stops idle work
        dreaming = CONTRACT["dreaming"]
        with self._lock:
            now_unix = self.wall()
            if now_unix - self.counters["hour_start_unix"] >= 3600:
                self.counters.update(hour_start_unix=now_unix, dream_cpu_ns_hour=0, dream_steps_hour=0,
                                     replay_ns_hour=0)
            deadline = time.perf_counter_ns() + dreaming["idle_call_ms"] * 1_000_000
            total = {"rollouts": 0, "steps": 0, "stopped_unsupported": 0, "stopped_uncertain": 0}
            state = ("dreaming disabled" if not self.dreaming
                     else "no experience yet" if self._native_status(self.handle).ring_len == 0 else None)
            blocked = state is not None
            while not blocked and time.perf_counter_ns() < deadline:
                if preempted():
                    state = "paused for demand"
                    break
                # The native API accepts a rollout count, not a step count. Reserve the
                # full horizon per rollout and charge only the steps actually executed.
                horizon = CONTRACT["learner"]["horizon"]
                cpu_left = dreaming["cpu_s_per_hour"] * 10**9 - self.counters["dream_cpu_ns_hour"]
                used = self.counters["dream_steps_hour"]
                hour_left = dreaming["rollout_steps_per_hour"] - used
                if cpu_left <= 0 or hour_left < horizon:
                    state = "hourly budget exhausted"
                    break
                if self._dream_allowance < horizon:
                    state = "waiting for new experience"
                    break
                elapsed = min(1.0, max(0.0, (now_unix - self.counters["hour_start_unix"]) / 3600))
                pace_left = int(dreaming["rollout_steps_per_hour"] * elapsed) + dreaming["allowance_cap"] - used
                if pace_left < horizon:
                    state = "paced over the hour"
                    break
                if len(self._empty_dreams) >= dreaming["empty_slice_limit"]:
                    state = self._empty_dreams[-1]
                    break  # Only the simulator waits. Replay, saving and serving remain available.
                steps = min(self._dream_allowance, hour_left, pace_left)
                duration = min(cpu_left, dreaming["slice_ms"] * 1_000_000, deadline - time.perf_counter_ns())
                if duration <= 0:
                    break
                out = _Dream()
                code = self.lib.isl_dream(self.handle, min(dreaming["rollouts_per_slice"], steps // horizon),
                                          duration, C.byref(out))
                self._dirty = True  # persist elapsed time and unsuccessful attempts as well
                self.counters["dream_cpu_ns_hour"] += out.elapsed_ns
                self.counters["dream_steps_hour"] += out.steps  # a rollout stopped before its first step is free
                self._dream_allowance = max(0, self._dream_allowance - out.steps)
                for key in total:
                    total[key] += getattr(out, key)
                if code == 3:
                    state = "no experience yet"
                    break
                if code:
                    raise LearningUnavailable("native dreaming failed")
                if out.steps == 0:
                    if not out.rollouts or out.stopped_uncertain + out.stopped_unsupported != out.rollouts:
                        state = "time slice exhausted"
                        break
                    state = ("model too uncertain" if out.stopped_uncertain >= out.stopped_unsupported
                             else "no state with enough real support")
                    self._empty_dreams.append(state)
                    break
                self._empty_dreams.clear()
                state = "dreaming"
            if state is not None:
                self.dream_state = state
            if total["rollouts"]:
                self.last_dream = {**total, "unix": now_unix, "state": self.dream_state}
            if preempted():
                return
            if self.replay_enabled:  # without replay nothing could qualify a candidate here
                self._maybe_candidate()
            quiet = (self.clock_ns() - self._last_activity_ns) / 1e9 >= CONTRACT["qualification"]["start_after_idle_s"]
            if replay is not None and self.replay_enabled and quiet and self._replay_budget_left() and not preempted():
                if self.compare is not None and self.compare.get("state") not in ("done", "failed"):
                    self._compare_step(replay, preempted)
                elif self.candidate is not None and self.candidate.get("state") == "qualifying":
                    self._qualify_step(replay, preempted)
            if preempted():
                return  # a real request waits: nothing more on this thread now
            if self._dirty and self.clock_ns() - self._last_save_ns >= CONTRACT["save_every_s"] * 1e9:
                self.save(wait=False)

    # ---- control and status (any thread) ----

    def _freeze(self) -> dict[str, Any]:
        """P3: freeze the bandit, RL and RL-with-dreaming tables with their versions and the
        simulator's use, bound to this identity. Frozen arms never learn."""
        arms = {}
        for name, handle in (("bandit", self.bandit), ("rl", self.twin), ("rl_dream", self.handle)):
            native = self._native_status(handle)
            policy = self._normalized(self._policy(handle))
            checkpoint = canonical_sha256(self._checkpoint(handle))
            arms[name] = {"policy": policy, "checkpoint_sha256": checkpoint,
                          "version": canonical_sha256({"policy": policy, "checkpoint_sha256": checkpoint,
                                                       "binding_sha256": self.binding_sha256})[:16],
                          "real_updates": native.real_updates, "synthetic_updates": native.synthetic_updates,
                          "rollouts": native.rollouts, "rollout_steps": native.rollout_steps,
                          "depth_hist": list(native.depth_hist),
                          "stopped_outside_support": native.stopped_unsupported,
                          "stopped_uncertain": native.stopped_uncertain}
        return {"arms": arms, "frozen_unix": self.wall(), "binding_sha256": self.binding_sha256}

    def _activate(self, arm, evidence):
        """Recompute the two gates locally. An operator's verdict alone cannot install a table."""
        if (arm not in ("bandit", "rl", "rl_dream") or self.frozen is None or type(evidence) is not dict
                or evidence.get("binding_sha256") != self.binding_sha256
                or evidence.get("version") != self.frozen["arms"][arm]["version"]
                or type(evidence.get("verdict")) is not dict or evidence["verdict"].get("status") != "qualified"
                or evidence.get("baseline") != (self.active["version"] if self.active else "reference")
                or self.review_error or self.trials_used >= CONTRACT["qualification"]["max_trials"]
                or self.active and self.active.get("canary")
                or self.candidate and self.candidate.get("state") == "qualifying"
                or self.evaluating is not None):
            raise ValueError("activation needs qualified evidence for a frozen arm and the current serving version")
        rows = evidence.get("triplets")
        required = self._requirements()
        if type(rows) is not list or len(rows) != required["pairs"]:
            raise ValueError("activation needs matched measurement triplets")
        checked = []
        for item in rows:
            if type(item) is not dict or set(item) != {"windows", "order"}:
                raise ValueError("invalid external qualification record")
            checked.append(self._check_triplet(item["windows"], item["order"], checked))
        verdict = judge(self.lib, checked, pairs=required["pairs"])
        if verdict["status"] != "qualified":
            raise ValueError("external measurements failed the native judge")
        verdict["watcher"] = required
        version = evidence["version"]
        if learning_store.revoked(self.path, canonical_sha256(version)) or any(
                row["version"] == version for row in self.history if row["state"] in ("activated", "qualified")):
            raise ValueError("this version has already served")
        self._record_review(passed=True)
        self._promote(self.frozen["arms"][arm]["policy"], version, verdict, checked,
                      arm=arm, evidence_sha256=canonical_sha256(checked))
        self.history.append({"version": version, "state": "activated", "arm": arm, "verdict": verdict,
                             "decided_unix": self.wall()})

    def control(self, action: str, arm: str | None = None, evidence: dict[str, Any] | None = None) -> dict[str, Any]:
        if action not in ("pause", "resume", "rollback", "compare", "freeze", "evaluate", "activate"):
            raise ValueError("action must be pause, resume, rollback, compare, freeze, evaluate or activate")
        with self._lock:
            if action == "freeze":
                self.frozen = self._freeze()
            elif action == "evaluate":
                if arm is not None and not self._valid_arm(arm):
                    raise ValueError("unknown or unfrozen arm")
                self.evaluating = arm
                self._pending = None
            elif action == "activate":
                self._activate(arm, evidence)
            elif action == "rollback":
                if arm not in (None, "reference"):
                    raise ValueError("rollback target must be the previous stable version or reference")
                self.evaluating = None
                self._withdraw("operator rollback", reference=arm == "reference")
            elif action == "compare":
                if self.compare is not None and self.compare.get("state") not in ("done", "failed"):
                    raise ValueError("a comparison is already running")
                self.compare = {"state": "waiting", "reason": "held-out traffic after the request",
                                "requested_unix": self.wall(), "frozen_ns": self.clock_ns(),
                                "policies": {"rl": self._policy(self.twin), "rl_dream": self._policy(self.handle)},
                                "selection_windows": None, "best_fixed": None, "results": [], "current": {},
                                "report": None}
            elif action == "pause":
                self.mode = "paused"
                self._pending = None
                if self.candidate is not None and self.candidate.get("current"):
                    self.candidate["current"] = None  # an interrupted comparison is discarded, not resumed
                    self.counters["aborted_windows"] += 1
            else:
                self.mode = "active"
            self._dirty = True
        self.save()  # never wait on the journal with a live decision lock held
        return self.status()

    def summary(self) -> dict[str, Any]:
        """Lock-free on purpose: readiness checks before admission never wait for a dream slice."""
        candidate, active = self.candidate, self.active
        return {"mode": self.mode if self.eligible else "unavailable",
                "strategy": "learned" if active and self.eligible else "reference",
                "candidate": None if candidate is None else candidate.get("state")}

    def monitor_progress(self) -> dict[str, Any]:
        """Approximate progress for /live. Never take the decision lock or call native code here."""
        if not self.eligible:
            return {"mode": "unavailable", "blocker": self._blocker or "startup"}
        active, candidate, counters = self.active, self.candidate or {}, self.counters
        mode = "evaluating" if self.evaluating is not None else self.mode
        strategy = "canary" if active and active.get("canary") else "learned" if active else "reference"
        return {"mode": mode, "strategy": "frozen" if mode == "evaluating" else strategy,
                "started_from": "restored" if self.restored else "reset" if self.quarantined else "new",
                "save_error": bool(self.save_error), "journal_error": bool(self.journal_error),
                "review_error": bool(self.review_error),
                "candidate": candidate.get("state"), "triplets": len(candidate.get("triplets", [])),
                "triplets_needed": candidate.get("requirements", {}).get("pairs"),
                "transitions": counters.get("transitions"), "withdrawals": counters.get("withdrawals"),
                "dream_steps_hour": counters.get("dream_steps_hour"), "promotions": self.promotions,
                "waiting_for_observation": len(self._empty_dreams) >= CONTRACT["dreaming"]["empty_slice_limit"],
                "dream": self.dream_state if self.dreaming else "dreaming disabled"}

    def status(self) -> dict[str, Any]:
        with self._lock:
            out: dict[str, Any] = {"schema": SCHEMA, "mode": self.mode if self.eligible else "unavailable",
                                   "eligible": self.eligible, "reason": self.reason,
                                   "actions": [{"width": w, "gather_ms": g} for w, g in self.actions]}
            if self.active and self.eligible:
                out["strategy"] = {"active": "learned", "version": self.active["version"],
                                   "verdict": self.active["verdict"], "reason": None,
                                   "canary": dict(self.active.get("canary", {})) or None}
            else:
                out["strategy"] = {"active": "reference", "version": None, "reason": self._reference_reason()}
            c = self.candidate
            out["candidate"] = None if c is None else {
                "version": c["version"], "state": c["state"], "verdict": c.get("verdict"), "waiting": c.get("waiting"),
                "created_unix": c["created_unix"], "training": c["training"], "simulator": c["simulator"],
                "triplets": len(c["triplets"]), "triplets_needed": c.get("requirements", self._requirements())["pairs"]}
            out["watcher"] = {**self._requirements(), "promotions": self.promotions,
                              "previous": [entry["version"] for entry in self._stable]}
            out["compare"] = None if self.compare is None else {
                k: self.compare.get(k) for k in ("state", "reason", "best_fixed", "report", "requested_unix")} | {
                "holdout_traces_done": len(self.compare.get("results", []))}
            out["history"] = [{k: v for k, v in h.items() if k != "policy"} for h in self.history[-8:]]
            if self.handle is None:
                return out
            native, twin = self._native_status(self.handle), self._native_status(self.twin)
            out["learning"] = {"real_transitions": native.ring_len, "real_updates": native.real_updates,
                               "policy_changes": native.policy_changes, "explorations": self.counters["explorations"],
                               "dropped": self.counters["dropped"], "overridden": self.counters["overridden"],
                               "rejections_seen": self.counters["rejections"], "mean_reward": native.mean_reward,
                               "last_td_error": native.last_td_error, "pruned": native.pruned,
                               "learning_cpu_ms": self.counters["learning_cpu_ns"] / 1e6,
                               "twin_without_dreaming": {"real_updates": twin.real_updates,
                                                         "policy_changes": twin.policy_changes}}
            out["model"] = {"observations": native.model_observations,
                            # native running errors of the two model targets (not summed first content,
                            # which `forecasts` and `criterion` report)
                            "mean_abs_rel_error": {"service": native.mean_abs_rel_error[0],
                                                   "dispatch_to_first": native.mean_abs_rel_error[1]},
                            "within_2sigma": native.within_2sigma, "drift_resets": native.drift_resets}
            out["model"]["forecasts"] = self.evaluation.summary()
            out["model"]["criterion"] = self.evaluation.criterion()
            out["replay"] = self.preemption_summary()
            out["dreaming"] = {"enabled": self.dreaming, "state": self.dream_state if self.mode == "active" else
                               "learning paused", "allowance_steps": self._dream_allowance,
                               "synthetic_updates": native.synthetic_updates,
                               "rollouts": native.rollouts, "rollout_steps": native.rollout_steps,
                               "stopped_outside_support": native.stopped_unsupported,
                               "stopped_uncertain": native.stopped_uncertain, "last": self.last_dream,
                               "empty_slices": len(self._empty_dreams),
                               "waiting_for_observation": len(self._empty_dreams) >= CONTRACT["dreaming"]["empty_slice_limit"]}
            d, q = CONTRACT["dreaming"], CONTRACT["qualification"]
            out["budgets"] = {"dream_cpu_s_hour": [self.counters["dream_cpu_ns_hour"] / 1e9, d["cpu_s_per_hour"]],
                              "dream_steps_hour": [self.counters["dream_steps_hour"], d["rollout_steps_per_hour"]],
                              "replay_s_hour": [self.counters["replay_ns_hour"] / 1e9, q["replay_s_per_hour"]],
                              "qualification_trials": [self.trials_used, q["max_trials"]],
                              "state_bytes": [native.state_bytes + twin.state_bytes,
                                              CONTRACT["retention"]["checkpoint_bytes"]],
                              "experience": [native.ring_len, CONTRACT["learner"]["ring"]]}
            bandit = self._native_status(self.bandit)
            out["learning"]["bandit"] = {"real_updates": bandit.real_updates, "policy_changes": bandit.policy_changes}
            out["dreaming"]["depth_hist"] = list(native.depth_hist)
            out["evaluating"] = self.evaluating
            out["replay_enabled"] = self.replay_enabled
            out["frozen"] = None if self.frozen is None else {
                "frozen_unix": self.frozen["frozen_unix"],
                "arms": {k: {kk: vv for kk, vv in v.items() if kk != "policy"} for k, v in self.frozen["arms"].items()}}
            out["persistence"] = {"restored": self.restored, "quarantined": self.quarantined,
                                  "review_error": self.review_error,
                                  "journal_id": self.journal_id, "journal_error": self.journal_error,
                                  "last_save_unix": self.last_save_unix, "save_error": self.save_error, "identity": self.binding_sha256[:16], "binding_sha256": self.binding_sha256,
                                  "binding": {k: self.binding.get(k) for k in (
                                      "model", "device", "plan", "runtime", "capacity", "library_sha256",
                                      "contract_sha256", "code")},
                                  "hour_start_unix": self.counters["hour_start_unix"],
                                  "replay_windows": self.counters["replay_windows"],
                                  "aborted_windows": self.counters["aborted_windows"]}
            return out

    def _reference_reason(self) -> str:
        if self.reason:
            return self.reason
        if self.review_error:
            return self.review_error
        if self.replay_suspended:
            return self.replay_suspended
        c = self.candidate
        if c is not None and c.get("state") == "qualifying":
            return "a candidate is being qualified against the reference" + (
                f" (waiting for {c['waiting']})" if c.get("waiting") else "")
        if self.history and self.history[-1].get("state") == "withdrawn":
            return "the learned policy was withdrawn: " + self.history[-1].get("reason", "")
        if c is not None and c.get("state") == "rejected":
            reason = (c.get("verdict") or {}).get("reason") or "no qualified gain"
            return f"the last candidate was rejected ({reason})"
        if self.trials_used >= CONTRACT["qualification"]["max_trials"]:
            return "the qualification budget is spent"
        return "no candidate has qualified yet; learning gathers experience"

    def close(self) -> None:
        with self._lock:
            if self.handle is not None:
                try:
                    self.save()
                finally:
                    for handle in (self.handle, self.twin, self.bandit):
                        self.lib.isl_free(handle)
                    self.handle = self.twin = self.bandit = None
