"""Bounded product scheduling around a persistent, isolated model backend.

Only counters and timings are retained by the service. Prompt and response text
exist solely in the in-flight request and are never written to product state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
import os
import queue
import threading
import time
from typing import Any, Iterator

from .errors import (BackendUnavailable, EngineLimitExceeded, InvalidRequest, StateError,
                     Overloaded, ProductError, RequestCancelled, RequestTimeout)
from .serving_policy import ServingLog, ServingPolicy, serving_policy
from .types import MAX_OUTPUT_TOKENS, GenerationRequest, ModelSpec, model_catalog

STABILITY_LOG = "stability-log.jsonl"  # STAB1: admission, groups, ends, worker exits; bounded like the serving log
MAX_RESTARTS, RESTART_WINDOW_S = 3, 600.0  # STAB1: a fourth worker loss within ten minutes stops recovery
MAX_GROUP_MEMBERS = 32  # initial requests per batch command
_STREAM_AFTER_WAIT = object()  # paid window closed before any suffix was inspected
RESTART_BACKOFF_S = (0.0, 5.0, 20.0)  # before the 1st, 2nd and 3rd attempt: device memory may free late
# What a replacement must report as the first worker did; `engine` holds the tuned profile the learner is bound to.
_IDENTITY_KEYS = ("model_id", "revision", "device", "execution_variant", "sources_sha256", "allocation_sha256", "engine")


def _identity_of(backend: Any) -> dict[str, Any]:
    payload = getattr(backend, "ready_payload", None) or {}
    return {key: payload.get(key) for key in _IDENTITY_KEYS}


def _set_replay_phase(state: dict, phase: str) -> bool:
    """Move a replay window to `phase` unless it is already being cancelled (RSI3-LIVE (f)).

    Cancellation ("drain") is final: a token or a group boundary arriving afterwards must not
    relabel the window, or a request that arrives next would be recorded in the wrong phase."""
    with state["lock"]:
        if phase == "drain":
            if state["cancel_ns"] is None:
                state["cancel_ns"] = time.monotonic_ns()
            state["phase"] = "drain"
            return True
        if state["cancel_ns"] is not None:
            return False
        state["phase"] = phase
        return True


def _replay_phase(state: dict) -> str:
    with state["lock"]:
        return state["phase"]


class StopFilter:
    """Suppress stop strings, including strings spanning stream chunks."""

    def __init__(self, stops: tuple[str, ...]):
        self.stops = stops
        self.pending = ""
        self.stopped = False

    def feed(self, text: str) -> str:
        if self.stopped:
            return ""
        self.pending += text
        matches = [self.pending.find(stop) for stop in self.stops if stop in self.pending]
        if matches:
            visible = self.pending[:min(matches)]
            self.pending = ""
            self.stopped = True
            return visible
        hold = 0
        for stop in self.stops:
            for size in range(min(len(stop) - 1, len(self.pending)), hold, -1):
                if self.pending.endswith(stop[:size]):
                    hold = size
                    break
        if hold:
            visible, self.pending = self.pending[:-hold], self.pending[-hold:]
        else:
            visible, self.pending = self.pending, ""
        return visible

    def finish(self) -> str:
        visible, self.pending = self.pending, ""
        return "" if self.stopped else visible


@dataclass
class _Session:
    request: GenerationRequest
    deadline: float | None
    submitted_ns: int = field(default_factory=time.monotonic_ns)
    events: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=32))
    cancelled: threading.Event = field(default_factory=threading.Event)
    backend_cancel: threading.Event = field(default_factory=threading.Event)
    terminal_seen: bool = False
    dispatched_ns: int | None = None
    first_ns: int | None = None  # RSI4's log: first token delivered
    width: int = 1               # streams in its group when it started (or joined)
    joined: bool = False         # SERVE8: joined a running group
    replay: dict | None = None   # RSI3-LIVE-P2: arrived during a replay window (window id, phase)
    first_after_replay: bool = False
    taken_ns: int | None = None  # when the scheduler took up its group (before any gather wait)
    enqueued_ns: int | None = None  # instrumented Dream FIFO only
    end_ns: int | None = None    # RSI3-LIVE: when the scheduler retired it
    outcome: str | None = None   # RSI3-LIVE: ok, cancelled, else failed
    tokens: int = 0              # RSI3-LIVE: completion tokens delivered
    prompt_tokens: int = 0       # AG1: the prompt's tokens, as the worker reported them
    group: int | None = None     # STAB1: the scheduler group that served it
    error: str | None = None     # STAB1: the error code delivered to the caller, if any
    order_values: dict | None = None  # AG2, replay only: the recorded limit and prediction it is sorted by
    replay_token_ids: list[int] | None = None  # ephemeral, replay only, before text filtering
    replay_finish: str | None = None


def _is_foreground(session):
    return not getattr(session.request, "hardware_probe", False)


class ProductService:
    """One loaded reference model with bounded FIFO admission.

    This is the portable reference path. Optimized grouping is not claimed to
    exist here or enabled without a separately qualified configuration.
    """

    policy: ServingPolicy = ServingPolicy()   # RSI4; __init__ loads the stored one
    serving_log: ServingLog | None = None
    learning: Any = None  # RSI3-LIVE: an attached live_learning.LiveLearning owns each group decision
    dispatch: Any = None  # LD1: an evidence-bound learned_dispatch.LearnedDispatch; None keeps FIFO order
    agent: Any = None  # AG1: an agent.Agent, also attached as `dispatch`, which decides and learns each group
    backend: Any = None
    _group_refused = False
    _gather_waited_ns = 0
    _arrival_log = None
    stability_log: ServingLog | None = None  # STAB1: bounded lifecycle events, no prompt text
    _groups = 0
    _in_flight: dict[str, Any] | None = None
    _progress_ns: int | None = None
    _exit_logged: Any = None
    # STAB1: builds an unstarted replacement worker; None keeps a lost worker lost (the pre-STAB1 contract).
    make_backend: Any = None
    _restarting = False
    _starting: Any = None
    _recovery_refused: str | None = None
    _restarts: list[float] = []  # replaced per instance before any append
    # STAB3: restarts since a request last completed. Only a served request proves a recovery, so the budget is
    # not given back by time alone (a slow-failing start took longer than the window and the budget never ran out).
    _unproven_restarts = 0

    def __init__(self, store, *, backend=None, spec: ModelSpec | None = None):
        self.store = store
        self.settings = store.settings()
        self.backend = backend
        self.spec = spec
        if os.environ.get("IRONMULE_MOE_ARRIVALS") or "IRONMULE_MOE_EARLY" in os.environ:
            from .queue_arrivals import recording

            self._arrival_log = recording()
        limit = self.settings["max_pending"]
        self._pending: queue.Queue = (self._arrival_log.pending(limit) if self._arrival_log is not None
                                      else queue.Queue(maxsize=limit))
        self._sessions: dict[str, _Session] = {}
        self._hardware_probes = 0
        # A session removed from the stdlib queue has acquired one queue task.
        # Keep it here, rather than putting it back, so each acquisition has
        # exactly one matching task_done().
        self._carry: deque[_Session] = deque()
        self._lock = threading.RLock()
        self._closed = threading.Event()
        self._active: set[str] = set()
        self._completed = self._failed = self._cancelled = 0
        self._live_samples: deque[dict] = deque(maxlen=32)
        self._last_batch_size: int | None = None
        self._batch_count = 0
        self._joined = 0  # requests that joined a running group (SERVE8, the dense plan's slot reuse)
        # START1: work the scheduler may run while nothing is waiting, given a "preempted" check.
        # It runs on this thread, so no request can reach the backend while it does.
        self.idle_task = None
        self.idle_after_s = 30.0
        # RSI4: the scheduling policy (default = SERVE8) and the log `ironmule dream` learns it from.
        root = getattr(store, "root", None)
        self.policy = serving_policy(root) if root is not None else ServingPolicy()
        self.serving_log = ServingLog(root) if root is not None else None
        self.stability_log = ServingLog(root, 4 << 20, STABILITY_LOG) if root is not None else None
        self._identity = _identity_of(backend)  # a replacement must match it
        self._restarts: list[float] = []
        self._thread = threading.Thread(target=self._run, name="ironmule-scheduler", daemon=True)
        self._thread.start()

    def health(self) -> dict[str, Any]:
        try:
            optimization = self.store.optimization_status()
        except StateError:
            # Corrupt optimizer diagnostics disable optimization, not a healthy
            # stock model. Model-registration admission remains independently
            # validated for every actual request.
            optimization = {"stage": "unavailable", "engine_started": False,
                            "activation_allowed": False, "error_code": "optimization_status_invalid"}
        with self._lock:
            accepting = bool(not self._closed.is_set() and self._backend_ready())
            # STAB3: `ready` is a worker that answered its ready handshake (or idle work between workers, START1),
            # not a worker being replaced; `accepting` says whether a request is admitted now.
            result = {"service": "ironmule", "accepting": accepting,
                    "ready": bool(accepting and (getattr(self, "_idle_busy", False)
                                                 or (self.backend is not None and self.backend.ready))),
                    "mode": self.settings["mode"],
                    "execution": ("numeric@dense" if getattr(self.backend, "engine_configuration", None) == "dense_stacked"
                                  # GG1: a gated Q8_0 GGUF on llama.cpp; its answers may differ from the MLX plans
                                  else "numeric@ggml" if getattr(self.backend, "engine_configuration", None) == "ggml"
                                  else "exact" if getattr(self.backend, "compute_dtype", None) is None
                                  else f"exact@{self.backend.compute_dtype}"),
                    "backend": ("mlx_lm_reference" if getattr(self.backend, "execution_variant", "reference") == "reference"
                                else getattr(self.backend, "execution_variant", "reference")),
                    "loaded_model": self.spec.model_id if self.spec else None,
                    "queued_requests": self._pending.qsize() + len(self._carry), "active_requests": len(self._active),
                    "completed_requests": self._completed, "failed_requests": self._failed,
                    "cancelled_requests": self._cancelled, "joined_requests": self._joined,
                    "optimization": optimization}
            if self._last_batch_size is not None:
                result.update(last_batch_size=self._last_batch_size, batch_count=self._batch_count)
            result["device"] = getattr(self.backend, "device", None)  # OPS1: what the worker reported
            blas = (getattr(self.backend, "ready_payload", None) or {}).get("cpu_blas")
            if getattr(self.backend, "cpu_blas", None) is not None or blas is not None:  # CPU6: asked for, and serving
                result["cpu_blas"] = {"requested": getattr(self.backend, "cpu_blas", None),
                                      "serving": (blas or {}).get("serving", "stock"),
                                      "reason": (getattr(self.backend, "cpu_blas_record", None) or {}).get("reason")}
            if getattr(self.backend, "ggml_gate", None) is not None:  # GG1: the gate the engine passed at its start
                result["ggml"] = {"gate": {k: self.backend.ggml_gate.get(k) for k in ("ratio", "interval", "passes")},
                                  "answers": "may differ from the MLX plans, within the gate"}
                engine = (getattr(self.backend, "ready_payload", None) or {}).get("engine") or {}
                meta = engine.get("ggml") or {}
                result["ggml"].update({k: meta.get(k) for k in ("gguf_sha256", "gpu_layers", "settings")})
                if meta.get("trial_native"):
                    result["ggml"]["trial_native"] = meta["trial_native"]
                if "strategy" in meta:
                    result["ggml"]["strategy"] = dict(meta["strategy"])
                result["ggml"]["trial"] = getattr(self.backend, "ggml_trial_status", None) or meta.get("trial")
                trial = self.backend.ggml_gate.get("prefill_trial")
                if isinstance(trial, dict):
                    # Only report the qualified method. Paths and device-specific plan identifiers stay local.
                    mode = trial.get("rotation")
                    projections = {1: "up_gate", 2: "up", 3: "gate", 4: "ffn", 5: "ffn_and_query", 6: "ffn_bounded",
                                   7: "ffn_down_from_256", 8: "ffn_shared_input"}
                    result["ggml"]["prefill_trial"] = {
                        "int8": projections.get(mode) if type(mode) is int else None,
                        "cublas_lt": bool(trial.get("lt_plan")),
                    }
                if self.backend.ggml_gate.get("diagnostic"):
                    from ironmule.ggml_gate_diagnostics import sanitize

                    diagnostic = sanitize(self.backend.ggml_gate["diagnostic"])
                    if diagnostic:
                        result["ggml"]["gate"]["diagnostic"] = diagnostic
                streams = self.backend.ggml_gate.get("streams")
                if isinstance(streams, dict):
                    from ironmule.ggml_gate_diagnostics import sanitize

                    check = {"passes": streams.get("passes") is True}
                    grouped = streams.get("prefill_batch")
                    if isinstance(grouped, dict):
                        check["grouped_greedy_match"] = grouped.get("matches") is True
                        count = grouped.get("calls")
                        if type(count) is int and count >= 0:
                            check["grouped_calls"] = count
                    diagnostic = sanitize(streams.get("diagnostic"))
                    if diagnostic:
                        check["diagnostic"] = diagnostic
                    result["ggml"]["stream_qualification"] = check
                fallback = self.backend.ggml_gate.get("kernel_fallback")
                if fallback:
                    result["ggml"]["kernel_fallback"] = fallback
                generation = self.backend.ggml_gate.get("kernel_generation")
                if generation:
                    result["ggml"]["kernel_generation"] = generation
                memory = self.backend.ggml_gate.get("w4_memory")
                if memory:
                    # The gate carries private bindings. Publish counts and the actual mode only.
                    proposal = memory["proposal"]
                    result["ggml"]["w4_memory"] = {
                        "mode": proposal["mode"] if memory.get("library") else "stock",
                        "repacked_bytes_at_start": meta.get("w4_repacked_bytes_at_start"),
                        "proposed": {k: proposal[k] for k in (
                            "mode", "initial_shapes", "retained_shapes", "initial_repack", "repack",
                            "initial_physical", "physical", "workspace", "reserve", "kv", "width_limit",
                            "initial_workspace", "free_bucket", "total", "model", "context", "gate_width", "other"
                        ) if k in proposal},
                    }
                    capacity = self.backend.ggml_gate.get("w4_capacity")
                    if capacity:
                        result["ggml"]["w4_memory"]["capacity"] = {
                            k: capacity[k] for k in ("policy", "observed_bucket", "ceiling")
                        }
                width = self.backend.ggml_gate.get("sequences")
                if getattr(self, "ggml_width_selection", None):
                    result["ggml"]["width_selection"] = self.ggml_width_selection
                if isinstance(width, dict):  # SEQ1: the width the engine chose on this machine, and why
                    result["ggml"]["sequences"] = {k: width.get(k) for k in ("sequences", "fitting", "rates", "reason")}
                pool = self.backend.ggml_gate.get("shared_serving")
                if isinstance(pool, dict):  # SP1: one KV pool with shared prefixes, its gate and how many run at once
                    result["ggml"]["shared_pool"] = {k: pool.get(k) for k in ("cap", "ratio", "interval")}
                pilot = getattr(self.backend, "pilot_status", None)
                if isinstance(pilot, dict):  # PI1: what the Pilot decides on this machine, and how fast
                    result["ggml"]["pilot"] = dict(pilot)
                drafting = getattr(self.backend, "draft_model_status", None)
                if isinstance(drafting, dict):  # DM1: the draft model's calibration, costs and what it brought
                    result["ggml"]["draft_model"] = dict(drafting)
                agent = getattr(self.backend, "ggml_agent_status", None)
                comparison = getattr(self.backend, "ggml_experiment_binding", None)
                admission = getattr(self.backend, "admission_learning_status", None)
                if admission:
                    result["ggml"]["admission_learning"] = admission
                if comparison:
                    result["ggml"]["experiment_binding"] = dict(comparison)
                if isinstance(agent, dict):  # AG10: what the engine's agent serves, its models and its last decisions
                    result["ggml"]["agent"] = dict(agent)
                kg4 = getattr(self.backend, "ggml_kg4_scope", None)
                if kg4 is not None:
                    result["ggml"]["kg4_scope"] = dict(kg4)
                placement = getattr(self.backend, "ggml_kg4_placement", None)
                if placement is not None:
                    result["ggml"]["kg4_placement"] = dict(placement)
                prefill = getattr(self.backend, "ggml_prefill_status", None)
                if prefill is not None:
                    result["ggml"]["prefill_batch"] = dict(prefill)
            if getattr(self.backend, "speculate", False) is True:  # SP2: asked for; what serves and what it learned
                engine = (getattr(self.backend, "ready_payload", None) or {}).get("engine") or {}
                dense = engine.get("dense_plan") or engine.get("ggml") or {}  # GG1: the ggml engine says it there
                learned = getattr(self.backend, "speculation_status", None)
                result["speculation"] = {"requested": "context", "serving": dense.get("speculation", "off"),
                                         **({"reason": dense["speculation_refused"]}
                                            if dense.get("speculation_refused") else {}),
                                         **({"learned": dict(learned)} if isinstance(learned, dict) else {})}
            result.update(self._stability())
        if self.learning is not None:  # outside the service lock: admission never waits on the learner
            result["learning"] = self.learning.summary()
        if getattr(self, "agent_setup", None) is not None:  # AG4: the plan and engine the agent chose, and why
            result["agent_setup"] = self.agent_setup
        if self.agent is not None:
            result["agent"] = self.agent.status()
        elif self.dispatch is not None:
            result["learned_dispatch"] = self.dispatch.status()
        policy = self.policy
        result["schedule"] = {"max_width": policy.max_width, "gather_ms": policy.gather_ms, "order": policy.order,
                              "source": policy.source}
        if self._arrival_log is not None:
            with self._lock:
                result["schedule"]["arrivals"] = self._arrival_log.snapshot()
        if (strategy_gather := self._strategy_gather()) is not None:
            result["schedule"].update(strategy_gather_ms=strategy_gather,
                                      strategy_gather_last_ms=getattr(self, "_strategy_gather_last_ms", 0),
                                      strategy_waits=getattr(self, "_strategy_waits", 0),
                                      strategy_joins=getattr(self, "_strategy_joins", 0))
        engine = (getattr(self.backend, "ready_payload", None) or {}).get("engine")
        if isinstance(engine, dict) and isinstance(engine.get("selected_knobs"), dict):  # KP1: which knobs serve
            from .knob_profile import class_a_knobs

            result["knobs"] = {"source": engine.get("profile_source"), "values": engine["selected_knobs"],
                               "class_a": class_a_knobs(engine["selected_knobs"]) is not None}
        return result

    def live_samples(self) -> list[dict]:
        """Recent completed real requests, limited to timings and counts."""
        samples = self._recent_completions()
        for sample in samples:
            sample.pop("_span_ns", None)
        return samples

    def _recent_completions(self) -> list[dict]:
        """Only the in-process monitor needs the monotonic clock to merge concurrent workers."""
        with self._lock:
            return [sample.copy() for sample in self._live_samples]

    def accepting(self) -> bool:
        """HW1: whether `stream` would admit a request now (open, and a worker ready or being replaced)."""
        with self._lock:
            return not self._closed.is_set() and self._backend_ready()

    def outstanding(self) -> int:
        """HW1: admitted requests not yet retired, queued or in flight; what a device pool balances."""
        with self._lock:
            return len(self._sessions)

    def foreground_outstanding(self) -> int:
        with self._lock:
            return len(self._sessions) - self._hardware_probes

    def holds(self, request_id: str) -> bool:
        """HW1: whether this request id is admitted here and not yet retired."""
        with self._lock:
            return request_id in self._sessions

    def admitted_requests(self) -> list[GenerationRequest]:
        """LD1: the requests admitted here and not yet retired, which a learned placement reads."""
        with self._lock:
            return [session.request for session in self._sessions.values()]

    def note(self, event: str, **fields: Any) -> None:
        """STAB1: one lifecycle event: ids, counts, times and codes, never prompt or answer text. A worker
        exit adds the worker's last stderr (4 KiB), which can hold library output: the log is private
        state like the serving log, and published summaries leave that tail out."""
        log = self.stability_log
        if log is not None:  # STAB3: a pool's shards share one log, so each line names its shard
            label = getattr(self, "label", None)
            log.append({"t": round(time.monotonic(), 4), "unix": round(time.time(), 3), "event": event,
                        **({"shard": label} if label is not None else {}), **fields})

    def _stability(self) -> dict[str, Any]:
        """STAB1: what tells a dead worker, a worker without progress, an incomplete group and blocked
        admission apart. Called under the service lock."""
        now = time.monotonic_ns()
        backend = self.backend
        exit_ = getattr(backend, "last_exit", None)
        process = getattr(backend, "_process", None)
        ready = bool(getattr(backend, "ready", False))
        worker = {"state": ("ready" if ready else "restarting" if self._restarting else
                            "refused" if self._recovery_refused else "lost" if exit_ is not None else "unavailable"),
                  "ready": ready, "pid": getattr(process, "pid", None), "restarts": len(self._restarts),
                  "scheduler_alive": self._thread.is_alive() if getattr(self, "_thread", None) else None,
                  "memory": getattr(backend, "last_memory", None),
                  "refused": self._recovery_refused,
                  "exit": None if exit_ is None else {k: exit_.get(k) for k in ("reason", "exit_status", "reaped")}}
        flight = self._in_flight
        if flight is not None:
            members = flight["members"]
            flight = {"group": flight["group"], "width": len(members),
                      "open": sum(1 for item in members if item.end_ns is None and item.outcome is None),
                      "age_s": (now - flight["started_ns"]) / 1e9,
                      "last_progress_age_s": None if self._progress_ns is None or self._progress_ns < flight["started_ns"]
                      else (now - self._progress_ns) / 1e9}
        oldest = [item.submitted_ns for item in list(self._carry)[:1]]
        with self._pending.mutex:
            oldest += [item.submitted_ns for item in list(self._pending.queue)[:1]]
        return {"worker": worker, "in_flight": flight, "groups_started": self._groups,
                "oldest_queued_s": (now - min(oldest)) / 1e9 if oldest else None}

    def _note_worker_exit(self) -> None:
        exit_ = getattr(self.backend, "last_exit", None)
        if exit_ is not None and exit_ is not self._exit_logged:
            self._exit_logged = exit_
            self.note("worker_exit", **exit_)

    def learning_status(self) -> dict[str, Any]:
        """RSI3-LIVE status for the API and chat page: serving, learning, candidate, strategy."""
        health = self.health()
        replay = getattr(self, "_replay_state", None)
        serving = {"ready": health["ready"], "device": health.get("device"), "backend": health["backend"],
                   "loaded_model": health["loaded_model"], "queued_requests": health["queued_requests"],
                   "replay_phase": None if replay is None else _replay_phase(replay)}
        if self.learning is None:
            return {"schema": "ironmule.live_learning.v1", "mode": "off", "eligible": False,
                    "reason": "learning is off; start the server with `--learning active`",
                    "strategy": {"active": "reference", "version": None, "reason": "learning is off"},
                    "candidate": None, "serving": serving}
        return {**self.learning.status(), "serving": serving}

    def learning_control(self, action: str, arm: str | None = None, evidence: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.learning is None:
            raise InvalidRequest("learning is off; start the server with `--learning active`")
        if not self.learning.eligible:
            raise InvalidRequest("learning is unavailable here: " + str(self.learning.reason))
        try:
            self.learning.control(action, arm=arm, evidence=evidence)
        except ValueError as exc:
            raise InvalidRequest(str(exc)) from exc
        return self.learning_status()

    def dispatch_status(self) -> dict[str, Any]:
        from .learned_dispatch import status_of
        return status_of(self.dispatch)

    def dispatch_control(self, action: str) -> dict[str, Any]:
        from .learned_dispatch import control
        try:
            if self.agent is not None:  # AG1: "off" withdraws and pauses, "on" resumes learning
                return self.agent.control(action)
            return control(self.dispatch, action)
        except ValueError as exc:
            raise InvalidRequest(str(exc)) from exc

    def _agent_observe(self, group: list[_Session], replay: bool = False) -> None:
        """AG1: a finished group's timings, in seconds (arrivals on the wall clock), and no text."""
        agent = self.agent
        if agent is None:
            return
        wall = time.time() - time.monotonic()
        starts = [item.dispatched_ns for item in group if item.dispatched_ns is not None]
        if not starts:
            return
        start = min(starts)
        if any(item.first_ns is None or item.end_ns is None or item.joined for item in group):
            # Not the one-group-at-a-time model the agent prices (a request joined it, or one failed before its
            # first token), but its outcomes still reach the live monitor (review of 2026-11-08).
            if not replay:
                try:
                    agent.observe_outcomes([item.outcome == "ok" for item in group])
                except Exception:  # noqa: BLE001 - the agent never stops serving
                    agent.reason = "the agent failed while learning; the reference schedule serves"
            return
        members = []
        length_of = None if replay else getattr(agent, "length_of", None)
        for item in group:
            messages = item.request.messages or ()
            member = {"arrive": wall + item.submitted_ns / 1e9, "start": start / 1e9,
                      "first": item.first_ns / 1e9, "end": item.end_ns / 1e9,
                      "prompt_tokens": item.prompt_tokens,
                      "prompt_chars": len(messages[-1][1]) if messages else 0,
                      "max_tokens": item.request.max_tokens, "tokens": item.tokens,
                      "ok": item.outcome == "ok"}
            if length_of is not None:  # AG2: hashed features and the prediction made when it arrived; no text
                try:
                    member["length"], member["request_id"] = length_of(item.request), item.request.request_id
                except Exception:  # noqa: BLE001 - a prediction fault only costs this lesson
                    pass
            members.append(member)
        try:
            agent.observe_group(members, replay=replay)
        except Exception:  # noqa: BLE001 - the agent never stops serving
            agent.reason = "the agent failed while learning; the reference schedule serves"

    def models(self) -> list[dict[str, Any]]:
        return model_catalog(self.store.models(), self.spec, self.health()["ready"])

    def stream(self, request: GenerationRequest) -> Iterator[dict[str, Any]]:
        # Validate direct Python callers as well as the HTTP boundary. No
        # request id or execution switch comes from a remote payload.
        payload = request.as_dict()
        payload.pop("request_id", None)
        GenerationRequest.from_payload(payload, exact=True)
        with self._lock:
            if self._closed.is_set():
                raise BackendUnavailable("service is closed")
            # GG4: the model this service loaded answers to its id even when it is a GGUF served on its own
            registered = (self.spec if self.spec is not None and request.model == self.spec.model_id
                          else self.store.model(request.model))
            if self.spec is None or not self._backend_ready():
                raise BackendUnavailable("no model worker is ready")
            if registered != self.spec:
                raise BackendUnavailable("requested model is registered but not loaded by this service")
            if request.request_id in self._sessions:
                raise InvalidRequest("duplicate request id")
            timeout = self.settings["request_timeout_s"]
            session = _Session(
                request,
                None if timeout is None else time.monotonic() + timeout,
            )
            try:
                # The bound is on every waiting request: a shortest-first order moves waiting work from the queue
                # to the carry, which the queue's own bound does not see (review of 2026-11-08).
                if self._pending.qsize() + len(self._carry) >= self._pending.maxsize > 0:
                    raise queue.Full
                self._pending.put_nowait(session)
            except queue.Full:
                if self.learning is not None:
                    self.learning.rejected(time.monotonic_ns())  # a rejection costs the policy (RSI3-LIVE)
                session = None
            if session is not None:
                self._sessions[request.request_id] = session
                if request.hardware_probe:
                    self._hardware_probes += 1
                queued = self._pending.qsize() + len(self._carry)
                replay = getattr(self, "_replay_state", None)
                if replay is not None:  # RSI3-LIVE-P2: real demand cancels replay the moment it is admitted
                    session.replay = {"window": replay["id"], "phase": _replay_phase(replay)}
                    self._replay_cancel()
                if self.learning is not None:
                    self.learning.arrived(request.request_id, session.submitted_ns, request)
        if session is None:  # logged outside the service lock
            self.note("reject", id=request.request_id, reason="queue_full")
            raise Overloaded("request queue is full; retry later")
        self.note("admit", id=request.request_id, queued=queued, deadline_s=self.settings["request_timeout_s"])
        return self._events(session)

    def cancel(self, request_id: str) -> bool:
        with self._lock:
            session = self._sessions.get(request_id)
            if session is None:
                return False
            session.cancelled.set()
            session.backend_cancel.set()
            return True

    def _events(self, session: _Session) -> Iterator[dict[str, Any]]:
        try:
            while True:
                if session.cancelled.is_set() or self._closed.is_set():
                    raise RequestCancelled("request cancelled")
                remaining = None if session.deadline is None else session.deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    raise RequestTimeout("request deadline exceeded")
                try:
                    event = session.events.get(timeout=0.1 if remaining is None else min(remaining, 0.1))
                except queue.Empty:
                    continue
                if isinstance(event, ProductError):
                    raise event
                yield event
                if event.get("type") == "done":
                    return
        finally:
            self.cancel(session.request.request_id)

    def _emit(self, session: _Session, event: Any) -> bool:
        if isinstance(event, ProductError):
            session.error = event.code
        while not self._closed.is_set() and not session.cancelled.is_set():
            remaining = None if session.deadline is None else session.deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                session.backend_cancel.set()
                return False
            try:
                session.events.put(event, timeout=0.1 if remaining is None else min(remaining, 0.1))
                return True
            except queue.Full:
                continue
        return False

    def _backend_ready(self) -> bool:
        """Ready, or between workers while idle work runs (START1) or a lost worker is being replaced
        (STAB1): requests then wait in the queue under their own deadlines. Never without a scheduler."""
        thread = getattr(self, "_thread", None)
        if thread is not None and not thread.is_alive() and not self._closed.is_set():
            return False
        if getattr(self, "_idle_busy", False) or self._restarting:
            return True
        if self.backend is not None and self.backend.ready:
            return True
        return self._lost_worker()

    def _lost_worker(self) -> bool:
        """STAB1: the worker is gone and a replacement may be started."""
        return (self.make_backend is not None and self._recovery_refused is None and self.backend is not None
                and not getattr(self, "_idle_busy", False) and not self.backend.ready)

    def _recover(self) -> None:
        """STAB1: replace a lost worker, at most MAX_RESTARTS times within RESTART_WINDOW_S.

        Runs on the scheduler thread, so no group is in flight. The old worker must have been reaped
        (one that died between groups is retired here first), and so must every failed replacement,
        or recovery stops for good: two workers would share one device. A replacement must report the
        identity the service runs with, or it is closed and counts as a failed attempt: it would serve
        under qualifications it never earned. Requests that were in flight already received their
        error; none is retried."""
        old = self.backend
        if getattr(old, "last_exit", None) is None:  # died while idle: no call has retired it yet
            try:
                old.close("exited between groups")
            except Exception:  # noqa: BLE001 - the reap check below decides
                pass
        self._note_worker_exit()
        exit_ = getattr(old, "last_exit", None)
        reason = (exit_ or {}).get("reason") or "the worker was not ready"
        refused = None
        self._restarts = [t for t in self._restarts if time.monotonic() - t < RESTART_WINDOW_S]
        if exit_ is None or not exit_.get("reaped"):
            refused = "the old worker's exit is not confirmed"
        elif len(self._restarts) >= MAX_RESTARTS:
            refused = f"{MAX_RESTARTS} worker restarts within {RESTART_WINDOW_S:.0f} s"
        elif self._unproven_restarts >= MAX_RESTARTS:
            refused = f"{MAX_RESTARTS} worker restarts and no request served since the first"
        if refused is not None:
            self._recovery_refused = refused
            self.note("worker_restart", outcome="refused", reason=reason, refused=refused)
            return
        self._restarting = True
        outcome, fresh, pid = "failed", None, None
        started = time.monotonic()
        try:
            if self._closed.wait(RESTART_BACKOFF_S[min(len(self._restarts), len(RESTART_BACKOFF_S) - 1)]):
                outcome = "abandoned: service closed"
                return
            self._restarts.append(time.monotonic())
            self._unproven_restarts += 1
            self.note("worker_restart_start", reason=reason, attempt=len(self._restarts),
                      unproven=self._unproven_restarts)
            with self._lock:
                if self._closed.is_set():
                    outcome = "abandoned: service closed"
                    return
                fresh = self._starting = self.make_backend()
            fresh.start()
            pid = getattr(getattr(fresh, "_process", None), "pid", None)
            identity = _identity_of(fresh)
            with self._lock:  # close() sees either the replacement as the backend or a closed service here
                if self._closed.is_set():
                    outcome = "abandoned: service closed"
                elif identity != self._identity:
                    outcome = "failed: a different identity (" + ", ".join(
                        key for key in _IDENTITY_KEYS if identity[key] != self._identity[key]) + ")"
                else:
                    self.backend, outcome = fresh, "ready"
        except Exception as exc:  # noqa: BLE001 - a failed start counts as an attempt
            outcome = "failed: " + type(exc).__name__
        finally:
            if fresh is not None and outcome != "ready":
                try:
                    fresh.close("replacement not used")
                except Exception:  # noqa: BLE001
                    pass
                left = getattr(fresh, "last_exit", None)
                if left is not None and not left.get("reaped"):
                    self._recovery_refused = "a failed replacement's exit is not confirmed"
            self._restarting, self._starting = False, None
            self.note("worker_restart", outcome=outcome, reason=reason, attempt=len(self._restarts),
                      s=time.monotonic() - started, pid=pid, refused=self._recovery_refused)

    def _backend_timeout(self, deadlines: list[float | None]) -> float | None:
        """STAB1: how long the backend may take for this work. Each request's own deadline cancels only
        that request (its caller gets RequestTimeout and cancels it); the worker is retired only when it
        has not finished a full request timeout after the last deadline, when it no longer answers
        cancellation. Before STAB1 the earliest member's deadline retired the worker for the group."""
        if not deadlines or any(deadline is None for deadline in deadlines):
            return None
        grace = (getattr(self, "settings", None) or {}).get("request_timeout_s") or 0.0
        return max(0.001, max(deadlines) - time.monotonic() + grace)

    def _shortest_first(self) -> Any:
        """Who decides whether a group starts shortest output limit first: an active learned dispatch (LD1),
        a policy that always does (RL6), or nobody (arrival order, None). Read once per decision."""
        dispatch = self.dispatch  # an operator may detach it while this runs
        if dispatch is not None and dispatch.active:
            return lambda requests: bool(dispatch.sjf(requests))
        if self.policy.order == "sjf":
            return lambda requests: True
        return None

    def _next_session(self) -> _Session | None:
        decide = self._shortest_first()
        if decide is not None:
            return self._next_sorted(decide)
        with self._lock:
            if self._carry:
                return self._carry.popleft()
        try:
            return self._pending.get(timeout=0.1)
        except queue.Empty:
            return None

    def _order_waiting(self, decide: Any) -> None:
        """Every waiting request into the carry, then shortest output limit first when `decide` says so for
        this group (LD1's policy, or RL6's fixed schedule), else arrival order. A request waiting longer
        than `SJF_AGE_S` starts by arrival. The caller holds `self._lock`."""
        from .learned_dispatch import SJF_AGE_S

        while True:
            try:
                self._carry.append(self._pending.get_nowait())
            except queue.Empty:
                break
        now = time.monotonic_ns()
        sjf = decide([session.request for session in self._carry])
        dispatch = self.dispatch
        order_key = getattr(dispatch, "order_key", None) if sjf else None

        def value(request: GenerationRequest) -> float:
            """AG2: the agent's predicted answer length when its serving policy orders by it, else the limit."""
            predicted = order_key(request) if order_key is not None else None
            return request.max_tokens if predicted is None else predicted

        def key(session: _Session) -> tuple[bool, float, int]:
            if not sjf:
                return (False, 0, session.submitted_ns)
            aged = now - session.submitted_ns > SJF_AGE_S * 1e9
            return (not aged, 0 if aged else value(session.request), session.submitted_ns)

        waiting = sorted(self._carry, key=key)
        self._carry.clear()
        self._carry.extend(waiting)

    def _next_sorted(self, decide: Any) -> _Session | None:
        with self._lock:
            self._order_waiting(decide)
            if self._carry:
                return self._carry.popleft()
        try:
            first = self._pending.get(timeout=0.1)
        except queue.Empty:
            return None
        with self._lock:
            self._carry.append(first)
            self._order_waiting(decide)
            return self._carry.popleft()

    def _batch_capacity(self) -> int:
        capacity = getattr(self.backend, "batch_capacity", 1)
        capacity = min(capacity, self.policy.max_width) if type(capacity) is int else 1
        return capacity if 2 <= capacity <= 32 else 1

    def _strategy_gather(self, depth=None, capacity=None) -> int | None:
        return self._strategy_choice(depth, capacity)[0]

    def _trial_plan(self):
        log = getattr(self, "_arrival_log", None)
        if log is not None and (log.dual or log.wake_enabled):
            from .backend import MLXWorkerClient

            if type(self.backend) is MLXWorkerClient:
                return self.backend._trial_strategy()
        meta = (getattr(self.backend, "ready_payload", None) or {}).get("engine") or {}
        return (meta.get("ggml") or {}).get("strategy") or {}

    def _strategy_choice(self, depth, capacity):
        """Bind wait and burst to one ready event from the fixed-schedule CUDA trial worker."""
        if (any(getattr(self, name, None) is not None for name in ("agent", "learning", "dispatch"))
                or getattr(self.backend, "engine_configuration", None) != "ggml"
                or not getattr(self.backend, "ready", False)
                or os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") != "1"
                or os.environ.get("IRONMULE_ARGMAX") != "1"):
            return None, False
        strategy = self._trial_plan()
        log = getattr(self, "_arrival_log", None)
        if log is not None and log.dual and strategy.get("layout", {}).get("dual") is not True:
            raise BackendUnavailable("paired dispatch requires the active two-slab layout")
        desired = strategy.get("gather")
        if type(desired) is int and desired in (0, 2, 4) and os.environ.get("IRONMULE_MOE_GATHER") == str(desired):
            if depth is not None and "gather_map" in strategy:
                from ironmule import arrival_policy

                mapping = strategy["gather_map"]
                arrival_policy.validate(mapping, desired)
                desired = arrival_policy.budget(mapping, depth, capacity)
            burst = strategy.get("burst")
            return desired, type(burst) is int and burst == 1
        return None, False

    @staticmethod
    def _can_group(checker, group):
        try:
            return callable(checker) and bool(checker([item.request for item in group]))
        except Exception:  # noqa: BLE001 - a broken metadata gate cannot authorize grouped execution
            return False

    def _wait_for_partner(self, group, limit, started, checker):
        """Admit at most one FIFO neighbour within the group's original time budget."""
        end = started + limit * 1_000_000
        for item in group:
            if item.deadline is not None:
                end = int(min(end, item.deadline * 1e9))

        def valid(extra=()):
            items = (*group, *extra)
            if self._closed.is_set() or any(item.cancelled.is_set() for item in items):
                return False
            now = time.monotonic_ns()
            return now < end and all(item.deadline is None or now < item.deadline * 1e9 for item in items)

        if not valid():
            return
        left = end - time.monotonic_ns()
        if left <= 0:
            return
        self._strategy_gather_last_ms = limit
        self._strategy_waits = getattr(self, "_strategy_waits", 0) + 1
        try:
            other = self._pending.get(timeout=left / 1e9)
        except queue.Empty:
            self._gather_waited_ns = time.monotonic_ns() - started
            return
        allowed = valid((other,)) and self._can_group(checker, (*group, other))
        if allowed and valid((other,)):
            group.append(other)
            return end
        with self._lock:
            self._carry.appendleft(other)
        self._gather_waited_ns = time.monotonic_ns() - started

    def _group_for(self, first: _Session, width: int | None = None, gather_ms: int | None = None) -> list[_Session]:
        """Take only work already admitted, waiting at most the gather time for company.

        ``width``/``gather_ms`` are a learner's decision (RSI3-LIVE); without one, the policy's, or a
        learned dispatch's width (LD1)."""
        self._group_refused, self._gather_waited_ns = False, 0
        self._strategy_gather_last_ms = 0
        # Lightweight policy sessions can omit replay metadata. Only an explicit
        # idle replay state admits the private worker's fixed-schedule options.
        fixed_schedule = gather_ms is None and width is None and getattr(first, "replay", ...) is None
        dispatch, decide = self.dispatch, self._shortest_first()
        if decide is not None:
            with self._lock:
                self._order_waiting(decide)
                if width is None and dispatch is not None and dispatch.active:
                    width = dispatch.width([first.request] + [session.request for session in self._carry])
        capacity = self._batch_capacity() if width is None else min(self._batch_capacity(), width)
        gather_ms = self.policy.gather_ms if gather_ms is None else gather_ms
        if capacity == 1:
            if self._arrival_log is not None:
                self._arrival_log.begin(1, capacity, time.monotonic_ns())
            return [first]
        group = [first]
        with self._lock:
            while self._carry and len(group) < capacity:
                group.append(self._carry.popleft())
        while len(group) < capacity:
            try:
                group.append(self._pending.get_nowait())
            except queue.Empty:
                break
        checker = getattr(self.backend, "can_batch_requests", None)
        started = None
        if self._arrival_log is not None:
            started = time.monotonic_ns()
            self._arrival_log.begin(len(group), capacity, started)
        strategy_gather, burst = self._strategy_choice(len(group), capacity) if fixed_schedule else (None, False)
        join_deadline = None
        if strategy_gather is not None:
            if strategy_gather and len(group) % 2 and len(group) < capacity:
                if started is None:
                    started = time.monotonic_ns()
                join_deadline = self._wait_for_partner(group, strategy_gather, started, checker)
            log = self._arrival_log
            if log is not None and log.native_first and decide is None and capacity == 16:
                strategy = self._trial_plan()
                log.defer_consumers = ("short_bits" in strategy.get("layout", {}) and "gather_map" in strategy)
            if (burst and log is not None and log.dispatch_check and decide is None and len(group) < capacity
                    and (not self._strategy_gather_last_ms or join_deadline is not None)
                    and os.environ.get("IRONMULE_MOE_BURST") == "1"):
                log.arm(join_deadline)
        elif gather_ms > 0 and len(group) < capacity:  # RSI4: wait a little for company before the group starts
            started = time.monotonic_ns()
            until = time.monotonic() + gather_ms / 1000.0
            while len(group) < capacity and (left := until - time.monotonic()) > 0:
                try:
                    group.append(self._pending.get(timeout=left))
                except queue.Empty:
                    break
            self._gather_waited_ns = time.monotonic_ns() - started
        if len(group) < 2:
            return group
        allowed = self._can_group(checker, group)
        if join_deadline is not None:
            cancelled = self._closed.is_set() or any(item.cancelled.is_set() for item in group)
            now = time.monotonic_ns()
            self._gather_waited_ns = now - started
            if (allowed and not cancelled and now < join_deadline
                    and all(item.deadline is None or now < item.deadline * 1e9 for item in group)):
                self._strategy_joins = getattr(self, "_strategy_joins", 0) + 1
                return group
            if self._arrival_log is not None:
                self._arrival_log.armed = False
            with self._lock:
                self._carry.appendleft(group.pop())
            if len(group) == 1:
                return group
            allowed = self._can_group(checker, group)
        if allowed:
            return group
        # The backend's metadata gate is authoritative.  Preserve every later
        # request in FIFO order without re-enqueueing an acquired task.
        self._group_refused = True
        with self._lock:
            self._carry.extendleft(reversed(group[1:]))
        return group[:1]

    def _streams_alone(self, session: _Session) -> bool:
        """SERVE8: on a backend that streams groups, one request still runs as a group, so a
        request arriving while it streams has a group to join."""
        if not getattr(self.backend, "streams_batches", False):
            return False
        try:
            return bool(self.backend.can_batch_requests([session.request]))
        except Exception:
            return False

    def _retire(self, session: _Session) -> None:
        if session.end_ns is None:
            session.end_ns = time.monotonic_ns()
        if session.outcome is None:
            session.outcome = "failed"
        if session.first_after_replay:
            try:
                self._record_preemption(session)
            except Exception:  # noqa: BLE001 - measurement never fails a request
                pass
        if self.learning is not None:
            try:
                self.learning.ended(session.request.request_id, session.end_ns)
            except Exception:  # noqa: BLE001 - a learner error must not stop the scheduler (STAB1)
                self._learning_fault()
        elapsed = (session.end_ns - session.submitted_ns) / 1e9
        first_seconds = (session.first_ns - session.submitted_ns) / 1e9 if session.first_ns is not None else None
        dispatch = session.dispatched_ns
        queue_seconds = (dispatch - session.submitted_ns) / 1e9 if dispatch is not None else None
        with self._lock:
            if _is_foreground(session) and session.outcome == "ok" and elapsed > 0 and session.tokens > 0:
                self._live_samples.append({
                    "_span_ns": (session.submitted_ns, session.end_ns),
                    "at": time.time(), "completion_tokens": session.tokens,
                    "tokens_per_second": session.tokens / elapsed,
                    "ttft_ms": first_seconds * 1000 if first_seconds is not None else None,
                    "prompt_tokens": session.prompt_tokens,
                    "queue_ms": queue_seconds * 1000 if queue_seconds is not None else None,
                    "dispatch_to_first_ms": (session.first_ns - dispatch) / 1e6
                    if dispatch is not None and session.first_ns is not None else None,
                    "first_to_end_ms": (session.end_ns - session.first_ns) / 1e6 if session.first_ns is not None else None,
                })
            retired = self._sessions.pop(session.request.request_id, None)
            if retired is not None and not _is_foreground(retired):
                self._hardware_probes -= 1
            self._active.discard(session.request.request_id)
        self._pending.task_done()
        # A consumer observing the terminal record can now see the retired request in the counters.
        self.note("end", id=session.request.request_id, group=session.group, outcome=session.outcome,
                  error=session.error, tokens=session.tokens,
                  queue_s=queue_seconds, first_s=first_seconds, total_s=elapsed)

    def _queued(self) -> tuple[int, list[tuple[int, GenerationRequest]]]:
        """Waiting requests and the oldest eight as (submitted_ns, request): metadata for RSI3-LIVE."""
        with self._lock:
            oldest = list(self._carry)[:8]
            count = len(self._carry)
        with self._pending.mutex:
            count += len(self._pending.queue)
            oldest += list(self._pending.queue)[:8 - len(oldest)]
        return count, [(item.submitted_ns, item.request) for item in oldest]

    def _replay_window(self, trace: list[tuple[float, int, int]], choose: Any,
                       preempted: Any, skip_idle: bool = False, whole_queue: bool = False) -> dict[str, Any] | None:
        """RSI3-LIVE qualification: replay a metadata trace through the real backend.

        ``trace`` holds (arrival offset s, prompt characters, output limit); prompts are a fixed
        filler, never user text. AG2 rows add (tokens to make, recorded limit, recorded prediction): the
        request makes that many tokens, and ``choose`` may return a fourth element, "limit" or "predicted",
        naming which recorded value shortest-first sorts by. ``choose(queue, waiting, rate, now_ns)`` gives each group's width
        and gather wait; groups run through this scheduler's own group execution. Runs on the
        scheduler thread while nothing waits. A real request cancels the window the moment it is
        admitted (RSI3-LIVE-P2): every replayed request stops at its next token boundary (or before
        its prefill), the window returns None, and that request's timeline is recorded. Request
        counters and the RSI4 log are left untouched. New replay work is refused until every
        replayed request of an earlier window has ended. With ``skip_idle`` (AG1), a stretch in which
        nothing waits and nothing runs is skipped: the next arrival is released at once and the rest of
        the schedule moves up with it. Every time is measured from a request's own scheduled arrival
        and the server is idle in between, so no cost changes; the window only takes less time.
        ``whole_queue`` (AG1) shows ``choose`` every waiting request, as the live schedule sees them, instead
        of the first eight.
        """
        from .learned_dispatch import SJF_AGE_S
        from .live_learning import filler
        from .live_watcher import stream_digest

        if (self.backend is None or not self.backend.ready or self.spec is None
                or (self.learning is not None and self.learning.replay_blocked)
                or getattr(self, "_replay_leftovers", None) is not None):
            return None
        timeout = self.settings["request_timeout_s"] or 120
        deadline = time.monotonic() + timeout + (trace[-1][0] if trace else 0.0)
        sessions = [_Session(GenerationRequest(self.spec.model_id, (("user", filler(row[1])),), max_tokens=row[2],
                                               request_id=f"replay-{index}-{time.monotonic_ns()}"), deadline,
                             order_values=None if len(row) < 5 else {"limit": row[3], "predicted": row[4]},
                             replay_token_ids=[])
                    for index, row in enumerate(trace)]
        texts: dict[str, list[str]] = {item.request.request_id: [] for item in sessions}
        ordinals = {id(item): i for i, item in enumerate(sessions)}
        dispatch = []
        stop, aborted = threading.Event(), threading.Event()
        window = self._replay_windows = getattr(self, "_replay_windows", 0) + 1
        state = {"id": window, "phase": "prestart", "group": set(), "cancel_ns": None, "end_ns": None,
                 "lock": threading.Lock()}

        def cancel() -> None:
            _set_replay_phase(state, "drain")
            aborted.set()
            for item in sessions:
                item.cancelled.set()
                item.backend_cancel.set()

        def drain(item: _Session) -> None:
            while not (stop.is_set() and item.events.empty()):
                try:
                    event = item.events.get(timeout=0.05)
                except queue.Empty:
                    continue
                if event is None:  # the window is over: leave at once, do not wait out a poll
                    return
                if isinstance(event, dict) and event.get("type") == "token":
                    texts[item.request.request_id].append(event.get("text") or "")
                    if item.request.request_id in state["group"] and _replay_phase(state) == "prefill":
                        _set_replay_phase(state, "decode")

        def watch() -> None:
            while not stop.wait(0.01):
                if preempted():
                    cancel()
                    return

        with self._lock:
            saved = (self._completed, self._failed, self._cancelled, self._last_batch_size, self._batch_count)
            self._replay_state, self._replay_cancel = state, cancel  # stream() cancels on admission
        log, self.serving_log = self.serving_log, None
        threads = [threading.Thread(target=drain, args=(item,), daemon=True) for item in sessions]
        threads.append(threading.Thread(target=watch, daemon=True))
        for thread in threads:
            thread.start()
        start = time.monotonic_ns()
        due = [start + int(row[0] * 1e9) for row in trace]
        waiting: list[_Session] = []
        admitted, gap, last = 0, None, None

        def admit() -> None:
            nonlocal admitted, gap, last
            now = time.monotonic_ns()
            while admitted < len(sessions) and due[admitted] <= now:
                item = sessions[admitted]
                item.submitted_ns = due[admitted]
                if last is not None:
                    step = max((due[admitted] - last) / 1e9, 1e-3)
                    gap = step if gap is None else 0.8 * gap + 0.2 * step
                last = due[admitted]
                waiting.append(item)
                admitted += 1

        try:
            if preempted():
                cancel()
            while (admitted < len(sessions) or waiting) and not aborted.is_set():
                admit()
                if not waiting:
                    ahead = due[admitted] - time.monotonic_ns()
                    if skip_idle and ahead > 0:  # the server is idle until then: release it now
                        due[admitted:] = [moment - ahead for moment in due[admitted:]]
                        continue
                    aborted.wait(min(0.01, max(0.0, ahead / 1e9)))
                    continue
                now = time.monotonic_ns()
                idle_s = (now - last) / 1e9 if last is not None else 0.0
                rate = 0.0 if gap is None else 1.0 / max(gap, idle_s, 1e-3)  # the live estimate's formula
                decision = choose(len(waiting), [(item.submitted_ns, item.request)
                                                 for item in (waiting if whole_queue else waiting[:8])], rate, now)
                width, gather_ms = decision[0], decision[1]
                width = max(1, min(width, self._batch_capacity()))
                if len(decision) > 2 and decision[2]:  # AG1: shortest output limit first, as `_order_waiting`
                    order_by = decision[3] if len(decision) > 3 else "limit"  # AG2: or the recorded prediction

                    def recorded(item: _Session, order_by: str = order_by) -> float:
                        values = item.order_values
                        return item.request.max_tokens if values is None else values[order_by]
                    waiting.sort(key=lambda item: (now - item.submitted_ns <= SJF_AGE_S * 1e9,
                                                   recorded(item) if now - item.submitted_ns <= SJF_AGE_S * 1e9
                                                   else 0, item.submitted_ns))
                until = time.monotonic_ns() + gather_ms * 1_000_000
                applied_gather = 0
                while (len(waiting) < width and admitted < len(sessions) and time.monotonic_ns() < until
                       and not aborted.is_set()):
                    wait_ns = min(until, due[admitted]) - time.monotonic_ns()
                    if wait_ns > 0:
                        applied_gather = gather_ms
                        aborted.wait(wait_ns / 1e9)
                    admit()
                if aborted.is_set():
                    break
                group, waiting[:] = waiting[:width], waiting[width:]
                dispatch.append([applied_gather, [ordinals[id(item)] for item in group]])
                for item in group:
                    item.dispatched_ns = time.monotonic_ns()
                    item.width = len(group)
                state["group"] = {item.request.request_id for item in group}
                _set_replay_phase(state, "prefill")
                if len(group) > 1 or self._streams_alone(group[0]):
                    self._perform_batch(group)
                else:
                    self._perform(group[0])
                for item in group:
                    item.end_ns = item.end_ns or time.monotonic_ns()
                    item.outcome = item.outcome or "failed"
                if not aborted.is_set():
                    self._agent_observe(group, replay=True)
                _set_replay_phase(state, "prestart")
        finally:
            if aborted.is_set() or admitted < len(sessions) or waiting:
                cancel()
            stop.set()
            for item in sessions:
                try:
                    item.events.put_nowait(None)
                except queue.Full:
                    pass  # that drain thread ends on its next poll
            for thread in threads:
                thread.join(timeout=5)
            state["end_ns"] = time.monotonic_ns()
            with self._lock:
                self._replay_state = self._replay_cancel = None
                self._replay_log = {**{k: v for k, v in getattr(self, "_replay_log", {}).items() if k > window - 8},
                                    window: {"cancel_ns": state["cancel_ns"], "end_ns": state["end_ns"]}}
                (self._completed, self._failed, self._cancelled, self._last_batch_size, self._batch_count) = saved
            self.serving_log = log
            unsettled = [thread for thread in threads if thread.is_alive()]
            if unsettled:
                # Old model work is not provably over: no new replay until it is.
                self._replay_leftovers = unsettled
                if self.learning is not None:
                    self.learning.replay_blocked = "an earlier replay window has not ended yet"
        if aborted.is_set():
            self._replay_first_pending = window
            return None
        end = max(item.end_ns for item in sessions)
        rows = [{"ttft_s": None if item.first_ns is None else (item.first_ns - item.submitted_ns) / 1e9,
                 "itl_s": (None if item.first_ns is None or item.tokens < 2
                           else (item.end_ns - item.first_ns) / 1e9 / (item.tokens - 1)),
                 "e2e_s": (item.end_ns - item.submitted_ns) / 1e9, "tokens": item.tokens,
                 "token_stream_sha256": stream_digest(item.replay_token_ids, item.prompt_tokens,
                                                      item.tokens, item.replay_finish),
                 "outcome": item.outcome} for item in sessions]
        return {"rows": rows, "texts": ["".join(texts[item.request.request_id]) for item in sessions],
                "span_s": (end - start) / 1e9, "dispatch": dispatch}

    def _record_preemption(self, session: _Session) -> None:
        """RSI3-LIVE (d): how long a real request that arrived during replay waited for it."""
        info = session.replay
        window = getattr(self, "_replay_log", {}).get(info["window"])
        if window is None or session.dispatched_ns is None or session.taken_ns is None or self.learning is None:
            return
        # Extra wait ends when the scheduler takes the request up. A gather wait after that is the
        # schedule's own choice, which it makes with or without replay; it is reported apart.
        arrive, taken, dispatch = session.submitted_ns, session.taken_ns, session.dispatched_ns
        cancel_ns = window["cancel_ns"] or arrive
        self.learning.preempted({
            "phase": info["phase"], "unix": time.time(),
            "extra_wait_s": max(0.0, (taken - arrive) / 1e9),
            "detect_s": max(0.0, (cancel_ns - arrive) / 1e9),
            "drain_s": max(0.0, (window["end_ns"] - max(cancel_ns, arrive)) / 1e9),
            "handoff_s": max(0.0, (taken - window["end_ns"]) / 1e9),
            "schedule_to_dispatch_s": max(0.0, (dispatch - taken) / 1e9),
            "first_after_dispatch_s": None if session.first_ns is None else (session.first_ns - dispatch) / 1e9,
            "outcome": session.outcome})

    def _learning_fault(self) -> None:
        """A learner error never stops serving: the reference schedule takes over, with the reason."""
        learning = self.learning
        if learning is not None:
            learning.reason = "the learner failed; the reference schedule serves until restart"

    def _run(self) -> None:
        idle_since = time.monotonic()
        while not self._closed.is_set():
            if self._lost_worker():
                self._recover()
                continue
            session = self._next_session()
            if session is None:
                if self.agent is not None:  # AG1: plan, explore and qualify while nothing waits; demand preempts
                    leftovers = getattr(self, "_replay_leftovers", None)
                    if leftovers is not None and not any(thread.is_alive() for thread in leftovers):
                        self._replay_leftovers = None
                    try:
                        self.agent.idle(lambda: not self._pending.empty() or self._closed.is_set(),
                                        replay=lambda trace, choose, preempted: self._replay_window(
                                            trace, choose, preempted, skip_idle=True, whole_queue=True))
                    except Exception:  # noqa: BLE001 - the agent never stops serving
                        self.agent.reason = "the agent failed while idle; the reference schedule serves"
                if self.learning is not None:  # RSI3-LIVE: dream while nothing waits; demand preempts
                    leftovers = getattr(self, "_replay_leftovers", None)
                    if leftovers is not None and not any(thread.is_alive() for thread in leftovers):
                        self._replay_leftovers, self.learning.replay_blocked = None, None
                    try:
                        self.learning.idle(lambda: not self._pending.empty() or self._closed.is_set(),
                                           replay=self._replay_window)
                    except Exception:  # noqa: BLE001
                        self._learning_fault()
                if self.idle_task is not None and time.monotonic() - idle_since >= self.idle_after_s:
                    self._idle_busy = True
                    try:
                        self.idle_task(lambda: not self._pending.empty() or self._closed.is_set())
                    except Exception:  # noqa: BLE001 - idle work must never stop the scheduler
                        pass
                    finally:
                        self._idle_busy = False
                    if self.backend is not None and self.backend.ready:  # IdleTuner loaded a new profile
                        self._identity = _identity_of(self.backend)
                    idle_since = time.monotonic()
                continue
            idle_since = float("inf")
            taken = time.monotonic_ns()
            group = [session]
            if self.agent is not None:
                self.agent.busy()
            decision = None
            if self.learning is not None:
                try:
                    waiting, oldest = self._queued()
                    # A request that just displaced replay is served, not explored with (RSI3-LIVE-P2).
                    decision = self.learning.decide(1 + waiting, [(session.submitted_ns, session.request)] + oldest[:7],
                                                    explore=session.replay is None)
                except Exception:  # noqa: BLE001
                    self._learning_fault()
            try:
                group = (self._group_for(session) if decision is None
                         else self._group_for(session, decision.width, decision.gather_ms))
                for item in group:
                    item.taken_ns = taken
                pending_replay = getattr(self, "_replay_first_pending", None)
                if pending_replay is not None:  # the first real group after a cancelled replay window
                    self._replay_first_pending = None
                    for item in group:
                        item.first_after_replay = bool(item.replay and item.replay["window"] == pending_replay)
                with self._lock:
                    self._active.update(item.request.request_id for item in group)
                    self._groups += 1
                    self._in_flight = {"group": self._groups, "members": group, "started_ns": time.monotonic_ns()}
                for item in group:
                    item.width = len(group)
                    item.group = self._groups
                self.note("group", group=self._groups, ids=[item.request.request_id for item in group],
                          width=len(group), pid=getattr(getattr(self.backend, "_process", None), "pid", None))
                if len(group) > 1 or self._streams_alone(group[0]):
                    self._perform_batch(group)
                else:
                    self._perform(group[0])
            finally:
                with self._lock:
                    if self._arrival_log is not None:
                        self._arrival_log.finish(group, self._strategy_gather_last_ms, self._gather_waited_ns)
                    flight, self._in_flight = self._in_flight, None
                if flight is not None:
                    self.note("group_end", group=flight["group"],
                              s=(time.monotonic_ns() - flight["started_ns"]) / 1e9,
                              memory=getattr(self.backend, "last_memory", None))
                self._note_worker_exit()
                for item in group:
                    self._retire(item)
                self._agent_observe(group)
                if decision is not None:
                    try:
                        waiting, oldest = self._queued()
                        self.learning.complete(group, refused=self._group_refused,
                                               gather_waited_ns=self._gather_waited_ns,
                                               queue_after=waiting, next_waiting=oldest)
                    except Exception:  # noqa: BLE001
                        self._learning_fault()
                idle_since = time.monotonic()

    def _drain_cancelled_stream(self, stream: Iterator[dict[str, Any]]) -> bool:
        """Consume a cancelled backend request without delivering its content.

        The backend's cancellation event has already been set.  Reaching its
        terminal event keeps the persistent protocol synchronized; any drain
        failure retires the backend instead of claiming warm recovery.
        """
        try:
            for event in stream:
                if event.get("type") == "done":
                    return True
        except Exception:
            return False
        return False

    def _finish_cancelled(
        self,
        session: _Session,
        stream: Iterator[dict[str, Any]] | None,
        *,
        terminal_seen: bool,
    ) -> None:
        session.backend_cancel.set()
        drained = terminal_seen or stream is None  # without a stream nothing reached the worker
        if stream is not None and not drained:
            drained = self._drain_cancelled_stream(stream)
        if not drained and self.backend is not None:
            # A partial or failed drain leaves protocol synchronization
            # unknown. Retire this worker; the scheduler may replace it (STAB1), never retry here.
            self.note("worker_retire", reason="cancelled stream not drained", id=session.request.request_id)
            try:
                self.backend.close()
            except Exception:
                pass
        self._emit(session, RequestCancelled("request cancelled"))
        session.outcome = "cancelled"
        with self._lock:
            self._cancelled += _is_foreground(session)

    def _consume_events(self, session: _Session, events: Iterator[dict[str, Any]]) -> None:
        """Validate and deliver one request's frames from either backend path."""
        dispatched = session.dispatched_ns if session.dispatched_ns is not None else time.monotonic_ns()
        stop_filter = StopFilter(session.request.stop)
        done = None
        generated = 0
        prompt_tokens = 0
        for event in events:
            self._progress_ns = time.monotonic_ns()  # STAB1: the backend's last sign of life
            if not isinstance(event, dict):
                raise BackendUnavailable("worker emitted an invalid event")
            if session.cancelled.is_set():
                if event.get("type") == "done":
                    done = dict(event)
                    session.terminal_seen = True
                raise RequestCancelled("request cancelled")
            kind = event.get("type")
            if kind == "token":
                if done is not None:
                    raise BackendUnavailable("worker emitted tokens after completion")
                generated += 1
                if generated > session.request.max_tokens:
                    raise BackendUnavailable("worker exceeded the token limit")
                prompt_tokens = event.get("prompt_tokens", prompt_tokens)
                if session.first_ns is None:
                    session.first_ns = time.monotonic_ns()
                if session.replay_token_ids is not None:
                    session.replay_token_ids.append(event.get("token_id"))
                text = stop_filter.feed(event.get("text", ""))
                if text and not self._emit(session, {**event, "text": text}):
                    raise RequestCancelled("response delivery interrupted")
                if stop_filter.stopped:
                    session.backend_cancel.set()
            elif kind == "done":
                if done is not None:
                    raise BackendUnavailable("worker emitted duplicate completion")
                done = dict(event)
                session.terminal_seen = True
            elif kind == "error":
                raise BackendUnavailable("model worker failed")
            elif kind == "rejected" and done is None and generated == 0:
                # The worker rejected this grouped request alone (protocol 2); the single path's answer.
                limit = event.get("limit")
                if event.get("reason") == "context_limit":
                    raise InvalidRequest(f"the prompt and max_tokens exceed the {limit}-token context limit")
                raise EngineLimitExceeded(f"the prompt and max_tokens exceed the {limit}-token "
                                          "limit of this server's engine")
            else:
                raise BackendUnavailable("worker emitted an invalid event")
        if done is None:
            raise BackendUnavailable("worker stream ended without completion")
        if session.cancelled.is_set():
            raise RequestCancelled("request cancelled")
        tail = stop_filter.finish()
        if tail and not self._emit(session, {"type": "token", "text": tail, "token_id": None}):
            raise RequestCancelled("response delivery interrupted")
        finish = "stop" if stop_filter.stopped else done.get("finish_reason")
        if finish not in ("stop", "length"):
            raise RequestCancelled("model generation cancelled")
        if not self._emit(session, {**done, "type": "done", "finish_reason": finish,
                                   "prompt_tokens": done.get("prompt_tokens", prompt_tokens),
                                   "completion_tokens": done.get("completion_tokens", generated),
                                   "queue_ns": dispatched - session.submitted_ns,
                                   "ttft_ns": session.first_ns - session.submitted_ns if session.first_ns else None,
                                   "service_ns": time.monotonic_ns() - session.submitted_ns}):
            raise RequestCancelled("response delivery interrupted")
        with self._lock:
            self._completed += _is_foreground(session)
            self._unproven_restarts = 0  # STAB3: a served request proves the worker serving now
        session.outcome = "ok"
        if session.replay_token_ids is not None:
            session.replay_finish = finish
        session.tokens = int(done.get("completion_tokens", generated) or 0)
        session.prompt_tokens = int(done.get("prompt_tokens", prompt_tokens) or 0)
        session.end_ns = time.monotonic_ns()
        if self.serving_log is not None and _is_foreground(session):
            end = time.monotonic_ns()
            self.serving_log.append({
                "arrive": session.submitted_ns / 1e9, "start": dispatched / 1e9,
                "first": (session.first_ns or end) / 1e9, "end": end / 1e9,
                "prompt_tokens": int(done.get("prompt_tokens", prompt_tokens) or 0),
                "new_tokens": int(done.get("completion_tokens", generated) or 0),
                "width": session.width, "joined": session.joined})

    def _perform(self, session: _Session) -> None:
        stream = None
        try:
            if session.cancelled.is_set():
                self._emit(session, RequestCancelled("request cancelled"))
                with self._lock:
                    self._cancelled += _is_foreground(session)
                return
            remaining = None if session.deadline is None else session.deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise RequestTimeout("request expired in queue")
            if self.backend is None or not self.backend.ready:
                raise BackendUnavailable("model worker is unavailable")
            session.dispatched_ns = time.monotonic_ns()
            stream = self.backend.stream(session.request, cancel=session.backend_cancel,
                                         timeout=self._backend_timeout([session.deadline]))
            self._consume_events(session, stream)
        except RequestCancelled:
            self._finish_cancelled(session, stream, terminal_seen=session.terminal_seen)
        except ProductError as exc:
            if session.cancelled.is_set():
                self._finish_cancelled(session, stream, terminal_seen=session.terminal_seen)
            else:
                self._emit(session, exc)
                with self._lock:
                    self._failed += _is_foreground(session)
        except Exception:
            if session.cancelled.is_set():
                self._finish_cancelled(session, stream, terminal_seen=session.terminal_seen)
            else:
                # Library exceptions can include prompt text. Never reflect
                # their bodies or persist them as metadata.
                self._emit(session, BackendUnavailable("model worker failed"))
                with self._lock:
                    self._failed += _is_foreground(session)
        finally:
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

    def _perform_batch(self, sessions: list[_Session]) -> None:
        """Execute one already-admitted group.  Batch output is buffered only."""
        handled: set[str] = set()
        try:
            if self.backend is None or not self.backend.ready:
                raise BackendUnavailable("model worker is unavailable")
            now = time.monotonic()
            live: list[_Session] = []
            for item in sessions:
                if item.cancelled.is_set():
                    self._finish_cancelled(item, None, terminal_seen=True)
                    handled.add(item.request.request_id)
                elif item.deadline is not None and item.deadline <= now:
                    self._emit(item, RequestTimeout("request expired in queue"))
                    with self._lock:
                        self._failed += _is_foreground(item)
                    handled.add(item.request.request_id)
                else:
                    live.append(item)
            if not live:
                return
            if len(live) == 1 and not getattr(self.backend, "streams_batches", False):
                # Filtering may leave one valid session.  It has not been
                # dispatched as a group, so use the normal single path.
                self._perform(live[0])
                handled.add(live[0].request.request_id)
                return
            timeout = self._backend_timeout([item.deadline for item in live])
            for item in live:
                item.dispatched_ns = time.monotonic_ns()
            if getattr(self.backend, "streams_batches", False):
                self._stream_batch(live, timeout, handled, sessions)
                return
            rows = self.backend.complete_batch(
                [item.request for item in live], cancels=[item.backend_cancel for item in live], timeout=timeout,
            )
            if not isinstance(rows, list) or len(rows) != len(live):
                raise BackendUnavailable("model worker returned an invalid batch")
            expected = [item.request.request_id for item in live]
            if [row.get("request_id") if isinstance(row, dict) else None for row in rows] != expected:
                raise BackendUnavailable("model worker returned an invalid batch")
            with self._lock:
                self._last_batch_size = len(live)
                self._batch_count += 1
            for item, row in zip(live, rows):
                try:
                    frames = row.get("events")
                    if not isinstance(frames, list):
                        raise BackendUnavailable("model worker returned an invalid batch")
                    self._consume_events(item, iter(frames))
                    handled.add(item.request.request_id)
                except RequestCancelled:
                    self._finish_cancelled(item, None, terminal_seen=True)
                    handled.add(item.request.request_id)
                except ProductError as exc:
                    if item.cancelled.is_set():
                        self._finish_cancelled(item, None, terminal_seen=True)
                    else:
                        self._emit(item, exc)
                        with self._lock:
                            self._failed += _is_foreground(item)
                    handled.add(item.request.request_id)
        except Exception:
            # Dispatch happened as one unit: never conceal a failed batch by
            # replaying it serially.
            for item in sessions:
                if item.request.request_id in handled:
                    continue
                if item.cancelled.is_set():
                    self._finish_cancelled(item, None, terminal_seen=True)
                else:
                    self._emit(item, BackendUnavailable("model worker failed"))
                    with self._lock:
                        self._failed += _is_foreground(item)

    def _deliver(self, item: _Session, frames: Iterator[dict[str, Any]], handled: set[str]) -> None:
        """One grouped request's frames to its caller, with the single path's error handling."""
        try:
            self._consume_events(item, frames)
        except RequestCancelled:
            self._finish_cancelled(item, None, terminal_seen=True)
        except ProductError as exc:
            if item.cancelled.is_set():
                self._finish_cancelled(item, None, terminal_seen=True)
            else:
                self._emit(item, exc)
                with self._lock:
                    self._failed += _is_foreground(item)
        handled.add(item.request.request_id)

    def _trial_drain(self, live, sessions, capacity, budget):
        """One snapshot before backend submission. Never skip over a neighbour."""
        log = self._arrival_log
        end = log.join_deadline

        def valid(items, now):
            return (not self._closed.is_set()
                    and all(item.replay is None and not item.cancelled.is_set() and not item.backend_cancel.is_set()
                            and (item.deadline is None or now < item.deadline * 1e9) for item in items))

        # Admission also takes this lock. The snapshot cannot grow during validation
        # and a refused suffix can go back into carry without overrunning max_pending.
        with self._lock:
            scan = time.monotonic_ns()
            if (self._group_refused or self._carry or capacity != log.capacity
                    or len(live) != log.depth + int(end is not None) or not valid(live, scan)):
                log.checked(scan, scan, [])
                return None
            if end is not None and scan >= end:
                # The paid partner is already admitted. No suffix was fetched
                # or refused. Keep the command unchanged and let the normal
                # stream poll validate the FIFO after the command is sent.
                log.checked(scan, scan, [])
                return _STREAM_AFTER_WAIT
            count = min(capacity - len(live), self._pending.qsize())
            extra = []
            accepted = False
            try:
                for _ in range(count):
                    extra.append(self._pending.get_nowait())
                group = live + extra
                allowed = (not extra or (
                    valid(extra, scan) and sum(x.request.max_tokens for x in extra) <= budget
                    and self._can_group(self.backend.can_batch_requests, group)))
                now = time.monotonic_ns()
                if not allowed or not valid(group, now) or (end is not None and now >= end):
                    log.checked(scan, now, [])
                    return None
                if (log.partial_threshold and log.dispatch is not None and log.dual and capacity == 16
                        and end is None and not self._strategy_gather_last_ms and not self._gather_waited_ns
                        and 1 <= log.depth <= 3 and log.partial_threshold <= len(group) < capacity
                        and getattr(self.backend, "reuses_slots", False) is True
                        and all(_is_foreground(item) and item.request.stream is True
                                and type(item.request.max_tokens) is int and 1 <= item.request.max_tokens <= 64
                                for item in group)):
                    # Send the original small prefix. The validated suffix stays first in FIFO
                    # for the normal stream poll, without waiting for any additional arrivals.
                    log.checked(scan, now, [])
                    log.hold(group)
                    return []  # finally restores extra. None would forbid all stream joins.
                log.checked(scan, now, extra)
                if extra:
                    # Preserve one lock from snapshot through admission. The scheduler
                    # owns and retires all initial requests, including this suffix.
                    sessions.extend(extra)
                    live.extend(extra)
                    for item in live:
                        item.width = len(live)
                    for item in extra:
                        item.taken_ns, item.dispatched_ns = scan, now
                        item.group = live[0].group
                        self._active.add(item.request.request_id)
                accepted = True
                return extra
            finally:
                if not accepted:
                    self._carry.extendleft(reversed(extra))

    def _stream_batch(self, live: list[_Session], timeout: float | None, handled: set[str], sessions) -> None:
        """SERVE4: every grouped stream receives its frames as the worker emits them.

        Each session drains its own queue on its own thread through `_consume_events`; a failed
        group ends every queue, and each session reports the failure the way the single path does.
        """
        log = self._arrival_log
        native_first = (log is not None and log.defer_consumers and not self._group_refused
                        and self._strategy_choice(log.depth, log.capacity)[0] is not None
                        and all(item.replay is None for item in live))
        if native_first:
            log.batch()
        queues: dict[str, queue.Queue[dict[str, Any] | None]] = {}
        consumers: list[threading.Thread] = []
        joined: list[_Session] = []
        finished: set[str] = set()
        members = [item.request.request_id for item in live]  # every member over the group's life
        unheard: dict[str, _Session] = {}  # joiners without a frame yet; their consumer starts with the first
        # KB1: the dense plan frees a member's slot when it ends, so a newcomer may take it; every other
        # engine counts members over the group's life, as measured (SERVE8, RL6, LD1-V).
        reuses = getattr(self.backend, "reuses_slots", False) is True

        capacity = self._batch_capacity()
        # GGUF can refill freed sequences while a long answer continues. Bound retained request
        # records to one extra wave and retained token frames to the original 32-request maximum.
        refill = reuses and getattr(self.backend, "engine_configuration", None) == "ggml"
        lifetime = MAX_GROUP_MEMBERS + (capacity if refill else 0)
        tail_started_ns = None
        token_budget = MAX_GROUP_MEMBERS * MAX_OUTPUT_TOKENS - sum(item.request.max_tokens for item in live)
        refused_suffix = False
        stream_after_wait = False
        source, pending = self.backend, self._pending

        def consume(item: _Session) -> None:
            queues.setdefault(item.request.request_id, queue.Queue())
            consumer = threading.Thread(target=self._deliver, name="ironmule-batch-stream", daemon=True,
                                        args=(item, iter(queues[item.request.request_id].get, None), handled))
            consumer.start()
            consumers.append(consumer)

        def join_one(item, taken):
            nonlocal token_budget
            item.dispatched_ns = time.monotonic_ns()
            token_budget -= item.request.max_tokens
            item.joined, item.width = True, len(members) + 1 - (len(finished) if reuses else 0)
            item.group = live[0].group
            self.note("join", id=item.request.request_id, group=item.group)
            with self._lock:
                self._active.add(item.request.request_id)
            queues[item.request.request_id] = queue.Queue()
            unheard[item.request.request_id] = item
            members.append(item.request.request_id)
            joined.append(item)
            taken.append((item.request, item.backend_cancel))

        def same_stream(item):
            # Only a validated held group can use the short path. The other
            # path targets an odd number of already dispatched long requests.
            request = item.request
            return (item.replay is None and _is_foreground(item) and request.stream is True
                    and type(request.max_tokens) is int and 1 <= request.max_tokens <= MAX_OUTPUT_TOKENS
                    and (request.max_tokens <= 64) == bool(log.held))

        def stopped(item):
            return (item.cancelled.is_set() or item.backend_cancel.is_set()
                    or item.deadline is not None and item.deadline <= time.monotonic())

        def poll_after_wait(taken):
            # Validate the first available suffix as one FIFO prefix. Any
            # refusal leaves all its tasks in carry and disables future joins.
            with self._lock:
                if (self._carry or self._group_refused or self._pending is not pending
                        or self.backend is not source or self._closed.is_set()
                        or any(item.replay is not None or stopped(item) for item in live)):
                    return False
                count = min(capacity - len(live), MAX_GROUP_MEMBERS - len(live), pending.qsize())
                if count <= 0:
                    return True
                self._carry.extend(pending.get_nowait() for _ in range(count))
                suffix = tuple(self._carry)
                group = (*live, *suffix)
                checker = getattr(source, "can_batch_requests", None)
                if (sum(item.request.max_tokens for item in suffix) > token_budget
                        or not self._can_group(checker, group)
                        or not all(self._can_group(checker, (live[0], item)) for item in suffix)
                        or self.backend is not source or self._pending is not pending
                        or self._arrival_log is not log or self._batch_capacity() != capacity
                        or _identity_of(source) != source_identity
                        or self._strategy_choice(log.depth, capacity) != (self._strategy_gather_last_ms, True)
                        or os.environ.get("IRONMULE_MOE_BURST") != "1"
                        or self._group_refused or self._closed.is_set()
                        or any(item.replay is not None or stopped(item) for item in group)
                        or len(self._carry) != count or any(self._carry[i] is not r for i, r in enumerate(suffix))):
                    return False
                for _ in suffix:
                    join_one(self._carry.popleft(), taken)
                return True

        def joins() -> list[tuple[GenerationRequest, threading.Event]]:
            """SERVE8: requests waiting now join the running group while fewer than its capacity
            stream at once; the backend's metadata gate decides as for a new group."""
            nonlocal refused_suffix
            taken = []
            # RSI4: a learned policy may queue newcomers instead. SERVE8 killed joining for grouped batch-1, where
            # every joiner slows every step; the dense plan's freed slot costs a newcomer about 3 ms a step (KB1-2)
            # and filling it is the point, so a slot-reusing backend always takes newcomers.
            if refused_suffix or (not self.policy.join and not reuses):
                return taken
            if stream_after_wait and not joined:
                refused_suffix = not poll_after_wait(taken)
                return taken
            early = native_first and log.early_enabled and "ready_us" not in log.dispatch
            if early and (self._closed.is_set() or any(stopped(item) for item in live)):
                refused_suffix = True
                return taken
            if log is not None and log.held and not joined:
                # The command write and consumer startup can race a cancellation or timeout.
                # Revalidate the whole suffix before taking ownership of any member.
                held = log.held
                with self._lock:
                    same = (len(self._carry) >= len(held)
                            and all(self._carry[i] is item for i, item in enumerate(held)))
                    allowed = (same and len(members) + len(held) <= capacity
                               and sum(item.request.max_tokens for item in held) <= token_budget
                               and all(self._can_group(self.backend.can_batch_requests, [live[0], item])
                                       for item in held))
                    now = time.monotonic()
                    if (not allowed or self._closed.is_set()
                            or any(item.cancelled.is_set() or item.backend_cancel.is_set()
                                   or item.deadline is not None and item.deadline <= now for item in held)):
                        refused_suffix = True
                        return taken
                    for _ in held:
                        join_one(self._carry.popleft(), taken)
            while ((len(members) - len(finished) if reuses else len(members)) < capacity
                   and len(members) < lifetime):
                overflow = len(members) >= MAX_GROUP_MEMBERS
                if overflow and tail_started_ns is None:
                    break
                with self._lock:
                    item = self._carry.popleft() if self._carry else None
                if item is None:
                    try:
                        item = self._pending.get_nowait()
                    except queue.Empty:
                        break
                if early:
                    refused_suffix = (self._closed.is_set() or stopped(item)
                                      or not self._can_group(self.backend.can_batch_requests, [live[0], item]))
                    blocked = refused_suffix or not same_stream(item) or item.request.max_tokens > token_budget
                else:
                    blocked = ((overflow and item.submitted_ns > tail_started_ns)
                               or item.cancelled.is_set() or item.request.max_tokens > token_budget
                               or not self.backend.can_batch_requests([live[0].request, item.request]))
                if blocked:
                    with self._lock:
                        self._carry.appendleft(item)  # keeps its place; the scheduler serves it next
                    break
                join_one(item, taken)
            return taken

        def deliver(request_id: str, event: dict[str, Any]) -> None:
            nonlocal tail_started_ns
            if native_first:
                log.first_frame(request_id, token=event.get("type") == "token")
            if request_id in unheard:
                consume(unheard.pop(request_id))
            queues[request_id].put(event)
            # STAB1: a finished member ends now, not when its group does; a rejected one never started.
            if event.get("type") in ("done", "rejected"):
                queues[request_id].put(None)
                finished.add(request_id)
                # Only clear an existing backlog once the first wave has drained to a straggler.
                # Prefilling new arrivals at that point cost throughput on mixed-length CPU traffic.
                if (refill and tail_started_ns is None and len(members) >= MAX_GROUP_MEMBERS
                        and len(members) - len(finished) == 1):
                    tail_started_ns = time.monotonic_ns()
                # STAB4: when the group stops counting it as open, before any join that takes its place; its
                # `end` is written only when the whole group ends.
                self.note("member_done", id=request_id, group=live[0].group)

        # Only the paired trial overlaps setup for an already admitted FIFO
        # suffix with prefill. Stream joiners may still be handed back unused.
        initial = tuple(live)

        def packet_current():
            return not self._closed.is_set() and not any(stopped(item) for item in (*live, *joined))

        def after_send(poll=None, *, coalesced=0):
            log.sent()
            if poll is not None:
                # The initial command is on the pipe. Poll exactly once, with
                # no gather. Keep all joiners unheard until their own frames.
                if full_packet and joined and not packet_current():
                    raise BackendUnavailable("staged stream write is no longer eligible")
                count = poll()
                if count != len(joined):
                    raise BackendUnavailable("incomplete early stream write")
                if count:
                    log.early_written(live, joined)
            elif coalesced:
                if coalesced != len(joined):
                    raise BackendUnavailable("incomplete full packet write")
                log.early_written(live, joined, coalesced=coalesced)
            for item in (tuple(live) if log.dual else initial):
                consume(item)
                unheard.pop(item.request.request_id, None)
            log.consumers_ready(len(consumers))

        try:
            if not native_first:
                for item in initial:
                    consume(item)
            if self._arrival_log is not None and self._arrival_log.armed:
                extra = self._trial_drain(live, sessions, capacity, token_budget)
                # A refused prefix must not get a second chance via the weaker
                # pairwise stream-join gate in this same group.
                refused_suffix = extra is None
                stream_after_wait = extra is _STREAM_AFTER_WAIT
                if stream_after_wait:
                    source_identity = getattr(self, "_identity", None) or _identity_of(source)
                elif extra:
                    for item in extra:
                        rid = item.request.request_id
                        members.append(rid)
                        token_budget -= item.request.max_tokens
                        unheard[rid] = item  # until post-send setup or its first frame
                    timeout = self._backend_timeout([item.deadline for item in live])
                elif log.held:
                    # Preserve the command timeout of the fully validated group.
                    # Individual deadlines are checked again before stream admission.
                    timeout = self._backend_timeout([item.deadline for item in (*live, *log.held)])
            pre_reader = (native_first and log.early_enabled and log.partial_threshold and log.dual
                          and not refused_suffix and refill and capacity == 16 and len(live) < capacity
                          and log.scan_us is not None and not self._strategy_gather_last_ms and not self._gather_waited_ns
                          and (log.held or len(live) % 2) and all(same_stream(item) for item in live))
            full_packet = pre_reader and log.packet_enabled and bool(log.held) and 1 <= len(live) <= 3
            wake = (log is not None and log.wake_enabled and not native_first and not refused_suffix
                    and not self._group_refused and refill and 1 <= len(live) < capacity == 16
                    and self._strategy_choice(log.depth, capacity)[0] == 0
                    and not self._strategy_gather_last_ms and not self._gather_waited_ns
                    and all(item.replay is None and _is_foreground(item) and item.request.stream is True
                            and type(item.request.max_tokens) is int and 1 <= item.request.max_tokens <= 128
                            and not stopped(item) for item in live))
            rows = self.backend.complete_batch(
                [item.request for item in live], cancels=[item.backend_cancel for item in live], timeout=timeout,
                on_event=deliver, joins=joins,
                **({"on_dispatched": after_send} if native_first else {}),
                **({"pre_reader": True} if pre_reader else {}),
                **({"full_packet": True, "packet_current": packet_current} if full_packet else {}),
                **({"fifo_wake": (pending, log)} if wake else {}),
            )
            if native_first and "frame_us" not in log.dispatch:
                raise BackendUnavailable("missing initial stream dispatch")
            if not isinstance(rows, list) or len(rows) != len(live) + len(joined):
                raise BackendUnavailable("model worker returned an invalid batch")
            handed_back = {row.get("request_id") for row in rows if isinstance(row, dict) and row.get("unserved")}
            for item in reversed([item for item in joined if item.request.request_id in handed_back]):
                if unheard.pop(item.request.request_id, None) is None:
                    raise BackendUnavailable("model worker handed back a request it served")
                queues.pop(item.request.request_id)
                joined.remove(item)
                item.joined, item.width, item.group, item.dispatched_ns = False, 1, None, None
                self.note("join_returned", id=item.request.request_id)
                with self._lock:  # it never ran: back to the front of the queue, served by the next group
                    self._active.discard(item.request.request_id)
                    self._carry.appendleft(item)
            if self._arrival_log is not None:
                self._arrival_log.later(joined)
            with self._lock:
                self._last_batch_size = len(live) + len(joined)
                self._batch_count += 1
                self._joined += sum(_is_foreground(item) for item in joined)
        finally:
            for item in list(unheard.values()):  # the run failed before they streamed: they report it too
                consume(unheard.pop(item.request.request_id))
            for request_id in list(queues):
                queues[request_id].put(None)
            for consumer in consumers:
                consumer.join()
            for item in joined:  # taken from the queue here, so retired here
                self._retire(item)

    def close(self) -> None:
        self._closed.set()
        with self._lock:
            for session in self._sessions.values():
                session.cancelled.set()
                session.backend_cancel.set()
        with self._lock:  # STAB1: _recover() publishes a replacement under this lock
            starting, backend, restarting = self._starting, self.backend, self._restarting
        process = getattr(starting, "_process", None)
        if process is not None and process.poll() is None:
            process.terminate()  # a replacement still loading is ours to stop; its start then fails
        if backend is not None:
            backend.close()
        self._thread.join(timeout=30.0 if restarting else 2.0)
        if self.agent is not None:
            try:
                self.agent.close()  # stops its planner, persists what it learned
            except Exception:  # noqa: BLE001
                pass
        if self.learning is not None:
            try:
                self.learning.close()  # persists experience and policy state
            except Exception:  # noqa: BLE001
                pass
        with self._lock:
            self._sessions.clear()
        with self._lock:
            while self._carry:
                self._carry.popleft()
                self._pending.task_done()
        while True:
            try:
                self._pending.get_nowait()
                self._pending.task_done()
            except queue.Empty:
                break
