"""GG1: the worker's bridge to the ggml engine (`ironmule/ggml_engine.py`), with the interface of
`CurrentEngineBridge` that the worker's streamed batch path uses: `generate_many` with per-request token callbacks,
joins (`admit`) and cancellation, `free_slots`, `request_limit`, `eos_ids`, `metadata` and `counters`."""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable, Sequence

from . import width_monitor
from .engine_bridge import EngineBridgeResult


def _cuda_image(engine):
    """Find the loaded backend. A legacy binding handle alone cannot attest a layout."""
    import ctypes

    from ironmule.ggml_binary import _mapped_images

    binding = getattr(engine, "L", None)
    lib = getattr(getattr(binding, "llama_cpp", binding), "_lib", None)
    if not engine.gpu_layers or lib is None:
        return None, False
    try:
        images = list(_mapped_images(lib, only="backend/CUDA"))
    except (OSError, AttributeError):
        return lib, False
    if len(images) > 1:
        raise ValueError("ambiguous CUDA strategy image")
    if not images:
        return lib, False
    _, path, _ = images[0]
    try:
        return ctypes.CDLL(path, mode=os.RTLD_NOLOAD), True
    except (OSError, AttributeError) as exc:
        raise ValueError("cannot inspect loaded CUDA image") from exc


def _native_strategy(engine) -> dict[str, Any] | None:
    """Read the strategy embedded in the running CUDA image."""
    import ctypes
    import json

    flags = {"graph": "GGML_CUDA_GRAPH_OPT", "packed": "IRONMULE_MOE_PACKED", "ordered": "IRONMULE_MOE_ORDERED",
             "burst": "IRONMULE_MOE_BURST", "triple": "IRONMULE_MOE_TRIPLE", "gather": "IRONMULE_MOE_GATHER",
             "short": "IRONMULE_MOE_SHORT", "lead": "IRONMULE_MOE_LEAD", "cohort": "IRONMULE_MOE_COHORT",
             "join": "IRONMULE_MOE_JOIN", "odd_triple": "IRONMULE_MOE_ODD"}
    requested = any(key in os.environ for key in flags.values() if key != "GGML_CUDA_GRAPH_OPT")
    handoff = os.environ.get("IRONMULE_MOE_HANDOFF")
    if getattr(engine, "_moe_handoff", False) is not (handoff is not None):
        raise ValueError("worker cold handoff differs from assignment")
    late = os.environ.get("IRONMULE_MOE_LATE_PAIR")
    if getattr(engine, "_moe_late_pair", False) is not (late is not None):
        raise ValueError("worker late pair mode differs from assignment")
    image, _ = _cuda_image(engine)
    marker = getattr(image, "ironmule_strategy_json", None)
    if marker is None:
        if requested or late is not None:
            raise ValueError("requested CUDA strategy marker missing")
        return None

    from ironmule.evolution import validate

    marker.argtypes, marker.restype = [], ctypes.c_char_p
    raw = marker()
    if not isinstance(raw, bytes) or len(raw) > 512:
        raise ValueError("invalid CUDA strategy marker")
    strategy = json.loads(raw)
    validate(strategy)
    if late is not None:
        from ironmule import wave_policy

        if (late != wave_policy.LATE_PAIR or strategy.get("burst") != 1 or strategy.get("ordered") != 0
                or strategy.get("gather_map") != [0] * 8 or "stripe_map" not in strategy
                or strategy.get("layout", {}).get("dual") is not True
                or {"odd_triple", "join", "short", "lead", "cohort"}.intersection(strategy)):
            raise ValueError("unbound late pair worker")
    if any(os.environ.get(key) != (str(strategy[flag]) if flag in strategy else None)
           for flag, key in flags.items()):
        raise ValueError("CUDA strategy flags differ from loaded image")
    if getattr(engine, "_moe_join", False) is not ("join" in strategy):
        raise ValueError("worker first decode mode differs from loaded image")
    if getattr(engine, "_moe_odd", False) is not ("odd_triple" in strategy):
        raise ValueError("worker odd triple mode differs from loaded image")
    if "cohort" in strategy:
        cohort = getattr(engine, "_moe_cohort", None)
        if type(cohort) is not int or cohort != strategy["cohort"]:
            raise ValueError("worker cohort differs from loaded image")
    return strategy


def _layout_counter(engine, strategy) -> Callable[[], int] | None:
    """Bind the live launch count and the compiled Q4_K digest to the selected plan."""
    import ctypes

    image, mapped = _cuda_image(engine)
    digest = getattr(image, "ironmule_layout_sha256", None)
    calls = getattr(image, "ironmule_layout_calls", None)
    if strategy is None or "layout" not in strategy:
        if digest is not None or calls is not None:
            raise ValueError("unexpected CUDA layout exports")
        return None
    if not mapped or digest is None or calls is None:
        raise ValueError("missing mapped CUDA layout exports")
    expected = strategy["layout"]["sha256"].encode("ascii")
    digest.argtypes, digest.restype = [], ctypes.c_char_p
    calls.argtypes, calls.restype = [], ctypes.c_longlong
    previous = 0
    lock = threading.Lock()

    def read():
        nonlocal previous
        with lock:
            if digest() != expected:
                raise ValueError("CUDA layout digest differs from strategy")
            count = calls()
            if count < previous:
                raise ValueError("negative or decreasing CUDA layout counter")
            previous = count
            return count

    read()
    return read


def _short_counter(engine, strategy) -> Callable[[], int] | None:
    """Bind the J8 device launch count to the same header as the J16 layout."""
    import ctypes

    image, mapped = _cuda_image(engine)
    calls = getattr(image, "ironmule_short_mmq_calls", None)
    layout = (strategy or {}).get("layout", {})
    if "short_bits" not in layout:
        if calls is not None:
            raise ValueError("unexpected CUDA short MMQ export")
        return None
    digest = getattr(image, "ironmule_layout_sha256", None)
    if not mapped or digest is None or calls is None:
        raise ValueError("missing mapped CUDA short MMQ exports")
    expected = layout["sha256"].encode("ascii")
    digest.argtypes, digest.restype = [], ctypes.c_char_p
    calls.argtypes, calls.restype = [], ctypes.c_longlong
    previous = 0
    lock = threading.Lock()

    def read():
        nonlocal previous
        with lock:
            if digest() != expected:
                raise ValueError("CUDA short MMQ digest differs from strategy")
            count = calls()
            if count < previous:
                raise ValueError("negative or decreasing CUDA short MMQ counter")
            previous = count
            return count

    read()
    return read


def _profile_mmq_counter(engine, strategy) -> Callable[[], dict[str, Any]] | None:
    """Bind the combined private image to both device panels and track host submissions."""
    import ctypes
    import re

    panel = os.environ.get("IRONMULE_PROFILE_MMQ")
    paired = os.environ.get("IRONMULE_PROFILE_PAIR")
    prefix = os.environ.get("IRONMULE_PROFILE_PREFIX")
    live = os.environ.get("IRONMULE_PROFILE_LIVE")
    image, mapped = _cuda_image(engine)
    marker = getattr(image, "ironmule_profile_mmq_panel", None)
    row_calls = getattr(image, "ironmule_profile_mmq_rows", None)
    if (marker is None) != (live is None) or (row_calls is None) != (live is None):
        raise ValueError("unassigned live MMQ exports")
    digest = getattr(image, "ironmule_profile_mmq_sha256", None)
    calls = getattr(image, "ironmule_profile_mmq_calls", None)
    copies = getattr(image, "ironmule_profile_pair_calls", None)
    if (calls is None and digest is None and copies is None and prefix is live is None
            and (strategy is None or panel is paired is None)):
        return None
    if (not mapped or calls is None or digest is None or copies is None or panel == paired
            or not all(re.fullmatch("[a-f0-9]{64}", s or "") for s in (panel, paired))
            or type(strategy) is not dict or any(type(strategy.get(k)) is not int or strategy[k] for k in ("triple", "tile"))
            or "layout" in strategy or getattr(image, "ironmule_width8_calls", None) is not None
            or os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") != "1" or getattr(engine, "_argmax_only", None) is None):
        raise ValueError("unbound MMQ profile counter")
    digest.argtypes, digest.restype = [], ctypes.c_char_p
    for counter in (calls, copies):
        counter.argtypes, counter.restype = [], ctypes.c_uint64
    expected = b"98d01cfee900d0e5ed0d1196c7dbbef865d7b6611a77eaf419373d574535f330"
    lock = threading.Lock()
    from ironmule.ttft_policy import PREFIX, SHORT_WAVE, profile_regroup

    regroup = profile_regroup(strategy)
    short = os.environ.get("IRONMULE_PROFILE_SHORT")
    if short is not None and (short != SHORT_WAVE or any(
            type(strategy.get(k)) is not int or strategy[k] for k in ("ordered", "gather"))):
        raise ValueError("unbound short-wave plan")
    if prefix is not None:
        if prefix != PREFIX or short != SHORT_WAVE or not regroup:
            raise ValueError("unbound paired prefix plan")
        expected = b"aa54ef8e9fcfb202e04931825b7b6fc6d277d6179be6a5ca5ed14427981597b3"
    if live is not None:
        if (prefix != PREFIX or not re.fullmatch("[a-f0-9]{64}", live)
                or live in (panel, paired, "0" * 64)):
            raise ValueError("unbound live MMQ review")
        expected = b"166dd96da88fb6f96211ea521f80f00c1a9a0c38d320f473b641ad3c1b9e23ca"
        checked_panel = b"bdd77d9f71154c8b0dce5b3236ff769483347d135b8637007275aa967ae0f1e6"
        marker.argtypes, marker.restype = [], ctypes.c_char_p
        row_calls.argtypes, row_calls.restype = [ctypes.c_int], ctypes.c_uint64
    sizes = (62, 110, 31, 26, 55, 60, 35, 30, 27, 52, 29)
    previous_rows = (0,) * len(sizes)
    previous = (0, 0, 0, 0, 0)

    def read():
        nonlocal previous, previous_rows
        with lock:
            if digest() != expected:
                raise ValueError("MMQ profile header differs from the device-tested header")
            counts = (calls(), copies(), engine.profile_regroups if regroup else 0,
                      engine.profile_short_steps if short else 0, engine.profile_prefix_steps if prefix else 0)
            if (any(type(n) is not int or not old <= n < 2**63 for n, old in zip(counts, previous, strict=True))
                    or counts[4] > counts[3]):
                raise ValueError("invalid or decreasing MMQ profile counter")
            values: dict[str, Any] = {"profile_mmq_sha256": expected.decode("ascii"), "profile_mmq_panel": panel,
                      "profile_pair_panel": paired, "profile_mmq_calls": counts[0], "profile_pair_calls": counts[1]}
            if regroup:
                values["profile_pair_regroups"] = counts[2]
            if short:
                values["profile_pair_short"] = counts[3]
            if prefix:
                values["profile_pair_prefix"] = counts[4]
            if live is not None:
                rows = tuple(row_calls(n) for n in sizes)
                if (marker() != checked_panel
                        or any(type(n) is not int or n < old for n, old in zip(rows, previous_rows, strict=True))
                        or sum(rows) != counts[0] or calls() != counts[0] or copies() != counts[1]):
                    raise ValueError("inconsistent live MMQ submission counters")
                previous_rows = rows
                values.update(profile_mmq_ticket=live, profile_mmq_marker=checked_panel.decode("ascii"),
                              profile_mmq_rows=dict(zip(map(str, sizes), rows, strict=True)))
            previous = counts
            return values

    initial = read()
    if short:
        if initial["profile_pair_short"]:
            raise ValueError("unexpected short-wave history")
        engine.enable_profile_short()
    if regroup:
        if initial["profile_pair_regroups"]:
            raise ValueError("unexpected MMQ regroup history")
        engine.enable_profile_regroup()
    if prefix:
        engine.enable_profile_prefix()
    return read


def _width8_counter(engine, strategy) -> Callable[[], int] | None:
    """Observe successful eight-row compact calls on the loaded private trial image."""
    if os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") != "1":
        return None
    import ctypes

    image, mapped = _cuda_image(engine)
    calls = getattr(image, "ironmule_width8_calls", None)
    if calls is None:
        return None
    if not mapped or not strategy or getattr(engine, "_argmax_only", None) is None:
        raise ValueError("unbound width8 CUDA counter")
    calls.argtypes, calls.restype = [], ctypes.c_uint64
    previous = 0
    lock = threading.Lock()

    def read():
        nonlocal previous
        with lock:
            count = calls()
            if type(count) is not int or not previous <= count < 2**63:
                raise ValueError("invalid or decreasing width8 CUDA counter")
            previous = count
            return count

    read()
    return read


def _scalar_counter(engine, strategy):
    """Read the launch histogram from the live candidate's mapped device image."""
    requested = os.environ.get("IRONMULE_MOE_SCALAR_ROWS")
    if requested is None:
        return None

    import ctypes

    from ironmule import moe_codegen, ttft_policy

    if (not moe_codegen.scalar_plan(strategy) or requested != str(strategy["rows"])
            or os.environ.get("IRONMULE_PROFILE_PREFIX") != ttft_policy.PREFIX):
        raise ValueError("unbound scalar MMVQ worker")
    image, mapped = _cuda_image(engine)
    calls = getattr(image, "ironmule_scalar_mmvq_calls", None)
    if not mapped or calls is None:
        raise ValueError("missing mapped scalar MMVQ counter")
    calls.argtypes, calls.restype = [ctypes.POINTER(ctypes.c_ulonglong)], ctypes.c_int
    width = strategy["rows"]
    lock = threading.Lock()
    previous = [0]*9

    def read():
        with lock:
            data = (ctypes.c_ulonglong * 9)()
            if (calls(data) != width or data[0] or data[1]
                    or any(not a <= b < 2**63 for a, b in zip(previous, data, strict=True))):
                raise ValueError("invalid or decreasing scalar MMVQ counters")
            previous[:] = data
            return {"rows": width, "stripe": 8, "calls": list(data)}

    read()
    return read


def _stripe_counter(engine, mapping):
    """Read device launches of genuine striped grids, including CUDA graph replays."""
    if mapping is None:
        return None
    import ctypes

    from ironmule.wave_policy import COLUMNS

    image, mapped = _cuda_image(engine)
    dispatch = getattr(image, "ironmule_width_stripe", None)
    calls = getattr(image, "ironmule_striped_calls", None)
    if not mapped or dispatch is None or calls is None:
        raise ValueError("missing mapped CUDA column dispatch")
    dispatch.argtypes, dispatch.restype = [ctypes.c_int], ctypes.c_int
    expected = dict(zip(COLUMNS, mapping, strict=True))
    if any(dispatch(width) != expected.get(width, 0) for width in range(17)):
        raise ValueError("CUDA column dispatch differs from strategy")
    calls.argtypes, calls.restype = [ctypes.POINTER(ctypes.c_ulonglong)], ctypes.c_int
    previous = [0]*9
    lock = threading.Lock()

    def read():
        with lock:
            data = (ctypes.c_ulonglong * 9)()
            if calls(data) != 1 or any(not a <= b < 2**63 for a, b in zip(previous, data, strict=True)):
                raise ValueError("invalid or decreasing CUDA column counters")
            previous[:] = data
            return list(data)

    read()
    return read


_PAIR_FIELDS = ("pair_checks", "pair_waits", "pair_caught", "pair_max_us")
_ODD_FIELDS = ("odd_checks", "odd_waits", "odd_caught", "odd_max_us")
_PAIR_MODEL = "3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375"
_PAIR_BUDGET_NS = 2_000_000


def _pair_opt_in():
    return (os.environ.get("IRONMULE_MOE_PAIR") == "first-long-v1"
            and all(os.environ.get(key) == "1" for key in
                    ("IRONMULE_TRIAL_GROUP_PREFILL", "IRONMULE_ARGMAX", "IRONMULE_GGML_REDUCTION_TRIAL")))


def _parity_profile(strategy, gguf_sha256):
    """Bind the initial pipe poll and worker retry to one validated native strategy."""
    from ironmule import arrival_policy

    layout = (strategy or {}).get("layout", {})
    if (os.environ.get("IRONMULE_MOE_PARITY") != arrival_policy.PARITY or not _pair_opt_in()
            or os.environ.get("IRONMULE_MOE_DISPATCH") != arrival_policy.NATIVE_FIRST
            or os.environ.get("IRONMULE_MOE_DUAL") != arrival_policy.DUAL
            or os.environ.get("IRONMULE_MOE_ARRIVALS") != arrival_policy.DRAIN
            or gguf_sha256 != _PAIR_MODEL or layout.get("dual") is not True or "short_bits" not in layout):
        return False
    # A paid wait might precede an additional FIFO drain. Its original
    # depth cannot be recovered from the tokenized worker command.
    arrival_policy.validate(strategy.get("gather_map"), strategy.get("gather"))
    return strategy["gather"] == 0


class _TrialGguf:
    """One mixed-study worker, one local GGUF. Join the full independent read before serving."""

    def __init__(self, path, revision, stack):
        import stat
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path

        from ironmule.ggml_engine import _file_identity, _hash_contents

        if str(Path(path).resolve(strict=True)) != path:
            raise ValueError("expected a direct absolute trial GGUF path")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        stack.callback(os.close, fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
            raise ValueError("expected a nonempty regular trial GGUF")
        self.path, self.revision = path, revision
        self._fd, self._identity = fd, _file_identity(info)
        # Each open of this Linux descriptor path gets its own offset. A path
        # substitution cannot give the vocabulary and engine different files.
        self.native = f"/proc/self/fd/{fd}"
        self.check()
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="gguf-sha"))
        # Bypass the process cache. The parent revision is only a comparison
        # target, never a substitute for reading the weights in the backend.
        self._result = pool.submit(_hash_contents, self.native, self._identity)

    def check_path(self):
        from ironmule.ggml_engine import _file_identity

        if _file_identity(os.lstat(self.path)) != self._identity:
            raise OSError("trial GGUF changed during startup")

    def check(self):
        from ironmule.ggml_engine import _file_identity

        if any(_file_identity(st) != self._identity for st in (os.fstat(self._fd), os.stat(self.native))):
            raise OSError("trial GGUF descriptor changed during startup")
        self.check_path()

    def digest(self):
        digest = self._result.result()
        self.check()
        if self.revision != "sha256:" + digest:
            raise ValueError("the GGUF changed since the server named it")
        return digest


class GgmlBridge:
    configuration = "ggml"
    _context_fault = False
    _width_channel = None

    def __init__(self, gguf: str, tokenizer: Any, *, speculate: bool, gate: dict[str, Any] | None = None,
                 _trial: _TrialGguf | None = None):
        from ironmule.ggml_engine import CHECK_TEXT, GgmlEngine, file_sha256

        from . import w4_startup

        memory = (gate or {}).get("w4_memory")
        w4_startup.verify(memory, gguf)
        settings = {k: bool(v) for k, v in ((gate or {}).get("settings") or {}).items()
                    if k in ("flash_attn", "kv_unified", "kv_f32", "kv_q8")}  # GG1: what the first start measured, and the gate passed
        if bus := (gate or {}).get("placement_rocm_bus"):
            from .placement_devices import verify_rocm_worker
            verify_rocm_worker(bus)
        plan = (gate or {}).get("agent") or {}
        start = (plan.get("configs") or {}).get(plan.get("incumbent")) if os.environ.get(
            "IRONMULE_GGML_AGENT", "1") != "0" else None
        # AG10: the service's capacity is the widest configuration the agent may switch to; the engine starts at the
        # incumbent's width
        shared = (gate or {}).get("shared_serving")  # SP1: the shared pool, when its gate passed and FA1u is loaded
        if shared:
            settings = {**settings, **{k: bool(v) for k, v in shared["settings"].items()
                                       if k in ("flash_attn", "kv_unified", "kv_f32", "kv_q8")}}
        width = int(start["seqs"]) if start else int(((gate or {}).get("sequences") or {}).get("sequences") or 0)
        if _trial is not None and (_trial.path != gguf or speculate):
            raise ValueError("unexpected mixed trial model")
        self._engine = GgmlEngine(gguf if _trial is None else _trial.native, speculate=speculate, **settings,
                                  **({"seqs": width} if width else {}),
                                  **({"shared": True, "cap": int(shared["cap"])} if shared else {}),
                                  **({"draft_gguf": gate["draft"]["gguf"]} if speculate and (gate or {}).get("draft")
                                     else {}))
        try:
            w4_startup.verify(memory, gguf)
            self._w4_bytes = w4_startup.observed(memory)
            self._strategy = _native_strategy(self._engine)
            self._layout_counter = _layout_counter(self._engine, self._strategy)
            self._short_counter = _short_counter(self._engine, self._strategy)
            self._width8_counter = _width8_counter(self._engine, self._strategy)
            self._profile_mmq_counter = _profile_mmq_counter(self._engine, self._strategy)
            self._scalar_counter = _scalar_counter(self._engine, self._strategy)
            self._stripe_counter = _stripe_counter(self._engine, (self._strategy or {}).get("stripe_map"))
            if self._layout_counter is not None:
                self._layout_start = self._layout_counter()
            if self._short_counter is not None:
                self._short_mmq_start = self._short_counter()
            hf = getattr(tokenizer, "_tokenizer", tokenizer)
            if self._engine.tokenize(CHECK_TEXT) != list(hf.encode(CHECK_TEXT, add_special_tokens=False)):
                raise ValueError("the GGUF's tokenizer gives other token ids than the registered model's")
            stops = set(getattr(tokenizer, "eos_token_ids", ()) or ())
            if not stops or not all(self._engine.eog(t) for t in stops):
                raise ValueError("the GGUF's end tokens differ from the registered model's")
            self._eos = tuple(sorted(stops))
            self._gguf_sha256 = file_sha256(gguf) if _trial is None else _trial.digest()
            self._odd_counts = None
            if "IRONMULE_MOE_PARITY" in os.environ:
                if (not _parity_profile(self._strategy, self._gguf_sha256)
                        or self._batch_configuration() != "ggml" or not self._engine.gpu_layers
                        or not self._engine.recurrent or not self._engine.prefill_batch or self._engine.seqs != 16):
                    raise ValueError("unbound odd prefill trial")
                self._odd_counts = dict.fromkeys(_ODD_FIELDS, 0)
        except BaseException:
            self._engine.close()
            raise
        self._tokenizer = tokenizer
        self._gguf = gguf
        self._pair_counts = dict.fromkeys(_PAIR_FIELDS, 0) if _pair_opt_in() else None
        self._gate = dict(gate) if gate else None
        self._speculate = speculate
        if getattr(self._engine, "prefill_batch_long", False):
            from ironmule.long_prefill_study import enable_worker
            enable_worker(self._engine, tokenizer, self._gguf_sha256, self._gate)
        self._run_lock = threading.Lock()  # one run or one reconfiguration at a time
        self._last_run = time.monotonic()
        self._agent = None
        self._stop = threading.Event()
        self._demand_lock = threading.Lock()
        self._demand = 0
        self._arrival_epoch = 0
        self._admission = None
        try:
            self._start_agent()
            self._bind_pilot_learning()
            self._bind_admission_learning()
        except BaseException:
            self._engine.close()
            raise
        self._width_channel = width_monitor.attach()
        self._activation_requests = self._agent.requests if self._agent else 0
        self._publish_width()
        self._idle_thread = None
        if (self._agent is not None or getattr(getattr(self._engine, "pilot", None), "learning", None) is not None
                or self._admission is not None and self._admission.enabled):
            self._idle_thread = threading.Thread(target=self._idle_loop, name="ironmule-ggml-agent", daemon=True)
            self._idle_thread.start()

    def _start_agent(self) -> None:
        """AG10: the agent learns, dreams and switches the engine's configuration among those the cli measured and the
        gate allowed (`gate["agent"]`); IRONMULE_GGML_AGENT=0 turns it off."""
        plan = (self._gate or {}).get("agent")
        if not plan or os.environ.get("IRONMULE_GGML_AGENT", "1") == "0" or len(plan.get("configs", {})) < 2:
            return
        from ironmule.ggml_agent import GgmlAgent
        from ironmule.ggml_engine import ENGINE_VERSION, machine_key
        from ironmule_devices import learning_scope

        configs, incumbent = plan["configs"], plan["incumbent"]
        if incumbent not in configs:
            return
        scope = learning_scope("gpu" if self._engine.gpu_layers else "cpu", threads=getattr(self._engine, "threads", None))
        binding = {"gguf": self._gguf_sha256, "machine": machine_key(), "engine": ENGINE_VERSION, **scope,
                   "gpu_layers": self._engine.gpu_layers}
        if "experience_sha256" in plan:
            binding["width_experience"] = plan["experience_sha256"]
        self._agent = GgmlAgent(plan.get("root"), binding, configs, incumbent,
                                shared_cap=self._engine.cap if getattr(self._engine, "shared", False) else None,
                                price_switches=False)
        if not self._matches_context(self._agent.current):
            self._switch(self._agent.current)
        self._engine.observer = self._agent.observe_step

    def _bind_admission_learning(self):
        root = (self._gate or {}).get("admission_state_root")
        if root:
            from pathlib import Path
            from ironmule.compare_learning import digest, engine_binding
            from .admission_learning import AdmissionLearning

            # A configuration change invalidates the old rule, including when the new binding
            # cannot be inspected. Optional learning never takes the serving engine offline.
            self._engine.admission_budgets = {}
            self._engine.admission_observer = None
            self._experiment_binding = self._admission = None
            try:
                self._experiment_binding = engine_binding(self._engine, self._gguf_sha256)
                self._admission = AdmissionLearning(Path(root), self._gguf, self._engine, self._experiment_binding,
                                                   enabled=os.environ.get("IRONMULE_ADMISSION_LEARN", "1") != "0")
                if os.environ.get("IRONMULE_PREFILL_STUDY") == "1":
                    from ironmule.ggml_binary import identity
                    from ironmule.ggml_engine import ggml_devices
                    from ironmule_devices import runtime_binding

                    native = identity().get("sha256")
                    if native:
                        machine = runtime_binding(ggml_devices(self._engine.L))
                        # Only this opt-in diagnostic view omits the grouped-prefill toggle. The admission
                        # learner retains its original, full binding and never consumes this study field.
                        self._experiment_binding = {**self._experiment_binding,
                            "study_native_runtime_sha256": digest([native, machine])}
            except (OSError, ValueError, RuntimeError):
                return

    def _bind_pilot_learning(self) -> None:
        engine = self._engine
        pilot = getattr(engine, "pilot", None)
        root = (self._gate or {}).get("pilot_state_root")
        enabled = os.environ.get("IRONMULE_PILOT_LEARN", "1" if root is not None else "0") == "1"
        if not enabled or pilot is None or engine.gpu_layers or pilot.cores < 2:
            return
        from pathlib import Path
        from ironmule.ggml_engine import file_sha256
        from ironmule.hw import STORE
        from ironmule.pilot_learning import ThreadLearning

        pilot.learning = ThreadLearning(engine, Path(root) if root else STORE, self._gguf_sha256,
                                        file_sha256(str(pilot.weights_path)))

    def _matches_context(self, name: str) -> bool:
        config = self._agent.configs[name]
        shared = self._agent.switch_scope["shared_cap"]
        wanted = {k for k, v in (config.get("settings") or {}).items() if v}
        if shared is not None:
            wanted.add("shared_prefix")
        return (self._engine.seqs == int(config["seqs"])
                and {k for k, v in self._engine.settings.items() if v} == wanted
                and (self._engine.cap if getattr(self._engine, "shared", False) else None) == shared
                and getattr(self._engine, "seq_ctx", 2048) == config.get("seq_ctx", 2048))

    def _open_context(self, name: str) -> None:
        config = self._agent.configs[name]
        self._engine.reconfigure(int(config["seqs"]), config.get("settings") or {})
        if not self._matches_context(name):
            raise RuntimeError("the opened GGML context does not match the gated configuration")
        self._bind_pilot_learning()
        self._bind_admission_learning()

    def _require_context(self) -> None:
        if self._context_fault:
            raise RuntimeError("no verified GGML context remains, restart the worker")

    def _publish_width(self, phase: str | None = None) -> None:
        if self._agent is None or self._width_channel is None:
            return
        report = self._agent.status()
        if self._context_fault:
            report["serving"] = None
        report["context"] = phase or ("unavailable" if self._context_fault else
                                      "trial" if self._agent.trial else
                                      "recovering" if self._agent.recovery else "serving")
        width_monitor.publish(self._width_channel, report)

    def _switch(self, name: str, *, idle_epoch: int | None = None) -> bool:
        with self._run_lock:
            self._require_context()
            if idle_epoch is not None and (self._interrupted() or idle_epoch != self._arrival_epoch
                                           or time.monotonic() - self._last_run < 3.0):
                return False  # the next idle decision sees the arrivals that interrupted this one
            self._publish_width("switching")
            started = time.perf_counter()
            try:
                self._open_context(name)
            except Exception:
                # reconfigure() frees the old context first. A metadata reset alone could
                # send the next request into a closed handle. Retry once, still under lock.
                self._context_fault = True
                agent = self._agent
                fallback = agent.incumbent if agent.recovery or name == agent.current else agent.current
                agent.switch_failed(name, fallback)
                self._publish_width("restoring")
                try:
                    self._open_context(fallback)
                except Exception:
                    raise RuntimeError("no verified GGML context remains, restart the worker") from None
                self._context_fault = False
                agent.switched(fallback)
                return True
            elapsed = time.perf_counter() - started
            self._agent.switched(name, seconds=elapsed if self._engine.gpu_layers else None)
            return True

    def _idle_loop(self) -> None:
        dreamt_at = getattr(self, "_activation_requests", 0)  # restored traffic alone is not a new arrival
        while not self._stop.wait(1.0):
            if self._context_fault:
                return
            if self._run_lock.locked() or time.monotonic() - self._last_run < 3.0:
                continue
            learning = getattr(getattr(self._engine, "pilot", None), "learning", None)
            if learning is not None and self._run_lock.acquire(blocking=False):
                try:
                    prior_weights = dict(learning.weights)
                    learning.idle(self._interrupted)
                except Exception as exc:  # an unavailable probe cannot supply serving weights
                    learning.weights.clear()
                    learning.last = {"result": "replay failed", "error": type(exc).__name__}
                finally:
                    try:
                        if learning.weights != prior_weights:
                            self._bind_admission_learning()
                    finally:
                        self._run_lock.release()
            admission = self._admission
            if admission is not None and admission.enabled:
                epoch = self._arrival_epoch
                try:
                    admission.idle(lambda: self._interrupted() or epoch != self._arrival_epoch)
                except Exception as exc:  # idle tuning must not stop production serving
                    admission.status = "deferred"
                    admission.last = {"reason": "local trial unavailable", "error": type(exc).__name__}
                    admission._publish()
                if self._interrupted() or time.monotonic() - self._last_run < 3.0:
                    continue
            if self._agent is None or self._agent.requests == dreamt_at:
                continue
            dreamt_at = self._agent.requests
            try:
                epoch = self._arrival_epoch
                target = self._agent.idle()
                if target is not None and target != self._agent.current:
                    if self._run_lock.locked() or not self._switch(target, idle_epoch=epoch):
                        dreamt_at = -1  # an intervening probe may have completed without adding any traffic
            except Exception:  # a failed recovery stays unavailable until the worker is replaced
                if self._context_fault:
                    return
            finally:
                self._publish_width()

    def _interrupted(self) -> bool:
        with self._demand_lock:
            return self._stop.is_set() or self._demand > 0

    @property
    def gguf_sha256(self) -> str:
        return self._gguf_sha256

    def _batch_configuration(self) -> str | None:
        """Return the configuration already attested at ready for this CUDA trial."""
        from ironmule.arrival_policy import NATIVE_FIRST

        if (os.environ.get("IRONMULE_MOE_DUAL") != "paired-first-v1"
                or os.environ.get("IRONMULE_MOE_DISPATCH") != NATIVE_FIRST
                or os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") != "1"
                or os.environ.get("IRONMULE_TRIAL_GROUP_PREFILL") != "1"
                or os.environ.get("IRONMULE_ARGMAX") != "1"
                or not callable(getattr(self, "_short_counter", None))
                or (self._strategy or {}).get("layout", {}).get("dual") is not True
                or "short_bits" not in (self._strategy or {}).get("layout", {})
                or getattr(self._engine, "_argmax_only", None) is None):
            return None
        return "ggml"

    def metadata(self) -> dict[str, Any]:
        """Safe startup metadata; no request data."""
        engine = self._engine
        telemetry = {}
        if hasattr(engine, "compact_rows") and hasattr(engine, "full_fallback_rows"):
            telemetry = {"gpu_layers": engine.gpu_layers,
                         "trial": {"argmax_on_device": getattr(engine, "_argmax_only", None) is not None,
                                   "compact": engine.compact_rows, "fallback": engine.full_fallback_rows}}
        if os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1":
            from ironmule.ggml_binary import identity

            telemetry["trial_native"] = identity().get("sha256")
        if getattr(self, "_strategy", None) is not None:
            telemetry["strategy"] = dict(self._strategy)
        if getattr(self, "_w4_bytes", None) is not None:
            telemetry["w4_repacked_bytes_at_start"] = self._w4_bytes
        return {"configuration": "ggml", "plan": "strict_one_shot",
                "ggml": {"gguf_sha256": self._gguf_sha256, **telemetry,
                         "gate": self._gate, "settings": engine.settings,
                         "speculation": "context" if self._speculate else "off",
                         "answers": "may differ from the MLX plans (a Q8_0 GGUF, and speculation's multi-position "
                                    "decode), within the gate"}}

    def counters(self) -> dict[str, Any]:
        summary = self._engine.summary()
        counter = getattr(self, "_layout_counter", None)
        if counter is not None:
            summary = dict(summary, prefill_batch={**summary.get("prefill_batch", {}),
                                                   "layout_start": self._layout_start, "layout_calls": counter()})
        short = getattr(self, "_short_counter", None)
        if short is not None:
            summary = dict(summary, prefill_batch={**summary.get("prefill_batch", {}),
                                                   "short_mmq_start": self._short_mmq_start,
                                                   "short_mmq_calls": short()})
        striped = getattr(self, "_stripe_counter", None)
        if striped is not None:
            summary = dict(summary, prefill_batch={**summary["prefill_batch"], "stripe_calls": striped()})
        scalar = getattr(self, "_scalar_counter", None)
        if scalar is not None and isinstance(summary.get("prefill_batch"), dict):
            summary = dict(summary, prefill_batch={**summary["prefill_batch"], "scalar_mmvq": scalar()})
        profiled = getattr(self, "_profile_mmq_counter", None)
        if profiled is not None:
            summary = dict(summary, prefill_batch={**summary.get("prefill_batch", {}), **profiled()})
        width8 = getattr(self, "_width8_counter", None)
        if width8 is not None:
            summary = dict(summary, prefill_batch={**summary["prefill_batch"], "width8_calls": width8()})
        paired = getattr(self, "_pair_counts", None)
        if paired is not None:
            summary = dict(summary, prefill_batch={**summary.get("prefill_batch", {}), **paired})
        odd = getattr(self, "_odd_counts", None)
        if odd is not None:
            summary = dict(summary, prefill_batch={**summary["prefill_batch"], **odd})
        return {"ggml_steps": summary["steps"], **({"speculation": summary["speculation"]}
                                                   if isinstance(summary["speculation"], dict) else {}),
                **({"experiment_binding": self._experiment_binding} if getattr(self, "_experiment_binding", None) else {}),
                **({"kg4_scope": summary["kg4_scope"]} if "kg4_scope" in summary else {}),
                **({"prefill_batch": summary["prefill_batch"]} if "prefill_batch" in summary else {}),
                **({"draft_model": summary["draft_model"]} if "draft_model" in summary else {}),
                **({"pilot": summary["pilot"]} if "pilot" in summary else {}),
                **{k: summary[k] for k in ("pack", "kernels", "w4", "argmax_on_device", "argmax_rows") if k in summary},
                **({"ggml_agent": self._agent.status()} if self._agent is not None else {})}

    def eos_ids(self) -> tuple[int, ...]:
        return self._eos

    def request_limit(self) -> int:
        return self._engine.seq_ctx

    def free_slots(self) -> int:
        self._require_context()
        return self._engine.free_slots()

    def generate(self, prompt_ids: Sequence[int], max_tokens: int, on_token=None,
                 boundaries: Sequence[int] | None = None, *, hardware_probe: bool = False) -> EngineBridgeResult:
        return self.generate_many([prompt_ids], max_tokens, on_tokens=[on_token], hardware_probes=[hardware_probe],
                                  boundaries=None if boundaries is None else [boundaries])[0]

    def generate_streamed_batch(self, *args, **kwargs) -> list[EngineBridgeResult]:
        """The grouped worker already emitted the text. Return IDs and stop reasons for its final checks."""
        return self.generate_many(*args, **kwargs, _stream_only=True)

    def _run_jobs(self, jobs, admit):
        """Run under the bridge lock. Private probes can observe an entire admission here."""
        self._require_context()
        return self._engine.run(jobs, admit=admit)

    def generate_many(self, prompt_ids: Sequence[Sequence[int]], max_tokens: int | Sequence[int], on_tokens=None,
                      boundaries=None, admit: Callable[[int], list[Any]] | None = None,
                      cancelled=None, hardware_probes=None, *, _stream_only=False) -> list[EngineBridgeResult]:
        from ironmule.ggml_engine import Job

        if boundaries is not None and any(cuts is not None for cuts in boundaries):
            raise ValueError("the ggml engine serves one-shot prompts")
        limits = [max_tokens] * len(prompt_ids) if type(max_tokens) is int else list(max_tokens)
        emitters = list(on_tokens) if on_tokens is not None else [None] * len(prompt_ids)
        stops = list(cancelled) if cancelled is not None else [None] * len(prompt_ids)
        probes = [False] * len(prompt_ids) if hardware_probes is None else hardware_probes
        jobs = [Job(list(ids), int(limit), emit, stop, hardware_probe=probe)
                for ids, limit, emit, stop, probe in zip(prompt_ids, limits, emitters, stops, probes, strict=True)]
        arrived = {id(job): time.monotonic() for job in jobs}

        engine = self._engine
        width = len(jobs)
        odd = 3 <= width <= 15 and width % 2 == 1
        counts = getattr(self, "_odd_counts" if odd else "_pair_counts", None)
        first = (counts is not None and _stream_only and admit is not None
                 and self._gguf_sha256 == _PAIR_MODEL and (width == 1 or odd)
                 and len(jobs[0].ids) > 64
                 and all(not job.hardware_probe and len(job.ids) == len(jobs[0].ids) for job in jobs)
                 and engine.recurrent and engine.gpu_layers and engine.prefill_batch
                 and engine._argmax_only is not None)
        checks, waits, caught, maximum = _ODD_FIELDS if odd else _PAIR_FIELDS

        def stopped():
            return self._stop.is_set() or any(job.cancelled is not None and job.cancelled() for job in jobs)

        def take(free: int) -> list[Job]:
            nonlocal first
            # At the first call the engine has not claimed the prefix's slots yet.
            eligible, first = first and free > (width if odd else 0) and not stopped(), False
            if eligible:
                counts[checks] += 1
            rows = admit(free) if admit is not None else []
            if eligible and not rows and not stopped():
                counts[waits] += 1
                started = time.monotonic_ns()
                for _ in range(8):
                    remaining = _PAIR_BUDGET_NS - (time.monotonic_ns() - started)
                    if remaining <= 0 or stopped():
                        break
                    time.sleep(min(remaining, 250_000) / 1e9)
                    if stopped():
                        break
                    offset = time.monotonic_ns() - started
                    if offset >= _PAIR_BUDGET_NS:
                        break
                    counts[maximum] = max(counts[maximum], (offset + 999) // 1000)
                    rows = admit(free)
                    if rows:
                        counts[caught] += 1
                        break
            fresh = []
            for row in rows:
                ids, limit, emit = row[:3]
                if len(row) > 3 and row[3] is not None:
                    raise ValueError("the ggml engine serves one-shot prompts")
                fresh.append(Job(list(ids), int(limit), emit, row[4] if len(row) > 4 else None,
                                 hardware_probe=len(row) > 5 and row[5]))
                arrived[id(fresh[-1])] = time.monotonic()
            return fresh

        demand = (self._agent is not None
                  or getattr(getattr(self._engine, "pilot", None), "learning", None) is not None
                  or getattr(getattr(self, "_admission", None), "enabled", False))
        if demand:
            with self._demand_lock:
                self._demand += 1
                self._arrival_epoch += 1
        try:
            with self._run_lock:
                try:
                    served = self._run_jobs(jobs, take if admit is not None else None)
                finally:
                    self._last_run = time.monotonic()
        finally:
            if demand:
                with self._demand_lock:
                    self._demand -= 1
        if self._agent is not None:  # the traffic memory: arrival, prompt and answer lengths, no text
            for job in served:
                if not job.hardware_probe and job.reason != "cancelled":
                    self._agent.observe_request(arrived.get(id(job), time.monotonic()), len(job.ids),
                                                max(1, len(job.tokens)), len(job.ids) - job.reused,
                                                first=job.first_ns / 1e9, finished=job.finished_ns / 1e9)
        reasons = {"eos": "stop", "length": "length", "cancelled": "cancelled"}
        results = []
        # A streamed group needs only one final snapshot for any terminal still outstanding.
        # Direct callers, even those supplying token callbacks, still receive full text.
        snapshot = {**self.metadata(), **self.counters()} if _stream_only and served else None
        for job in served:
            text = ("" if _stream_only and job.emit is not None else
                    self._tokenizer.decode([t for t in job.tokens if t not in self._eos]))
            metadata = dict(snapshot) if snapshot is not None else {**self.metadata(), **self.counters()}
            results.append(EngineBridgeResult(tokens=list(job.tokens), text=text,
                                              finish_reason=reasons[job.reason or "cancelled"],
                                              token_count=len(job.tokens), metrics={}, metadata=metadata))
        return results

    def close(self) -> None:
        self._stop.set()
        idle_thread = getattr(self, "_idle_thread", None)
        if idle_thread is not None and idle_thread.is_alive():
            idle_thread.join()
        with self._run_lock:
            try:
                if self._agent is not None:
                    self._agent.flush()
            finally:
                self._engine.close()
        admission = getattr(self, "_admission", None)
        if admission is not None:
            admission.path.unlink(missing_ok=True)
