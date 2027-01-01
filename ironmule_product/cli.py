"""Portable CLI entry points for configuration and the local model service."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from .errors import InvalidRequest, ModelNotFound, ProductError
from .state import ProductStore
from .types import ModelSpec


def _print(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))


def _parser(command: str, description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=f"ironmule {command}", description=description, allow_abbrev=False)
    parser.add_argument("--state-dir", type=Path, help="dedicated product state directory (default: IRONMULE_HOME or ~/.ironmule/product)")
    return parser


def setup(argv: list[str]) -> int:
    parser = _parser("setup", "Initialize local product settings without loading or downloading a model.")
    parser.add_argument("--mode", choices=("desktop", "server"), default="desktop")
    args = parser.parse_args(argv)
    store = ProductStore(args.state_dir)
    value = store.setup(args.mode)
    _print({"settings": value, "state_dir": str(store.root),
            "next": "ironmule models add <cached-model-id>", "models_loaded": False})
    return 0


def inventory_rows(roots: list[Path] | None = None) -> list[dict[str, Any]]:
    from ironmule_inventory import discover_models

    if roots is not None:
        return discover_models(roots, loader="mlx_lm")
    rows = discover_models(loader="mlx_lm")
    local = Path(__file__).resolve().parents[1] / ".friday-data" / "models" / "hub"
    if local.is_dir():
        rows.extend(discover_models([local], loader="mlx_lm"))
    return sorted(rows, key=lambda row: (row["model_id"], row["revision"], row["snapshot_path"]))


STREAMS_MIN = 16  # KG3: the fewest sequences one KV stream per request is served with; fewer keep the shared pool


def _ggml_streams(checked: dict, gpu: bool) -> dict:
    """KG3: on a GPU one KV stream per request, where its own gate passed: each token reads only its own cells (a T4,
    Qwen3-4B Q4_K_M: 1.28x the shared pool at 20 requests, 1.78x at 32, 1.54x with documents among arriving chats,
    0.98-1.21x at 4-8 with PAD3; the same facts; docs/LAB.md, KG3). IRONMULE_GGML_STREAMS=0 keeps the shared pool."""
    gate = checked.get("streams") or {}
    if not (gpu and gate.get("passes") and os.environ.get("IRONMULE_GGML_STREAMS", "1") != "0"):
        return checked
    return {**checked, "settings": gate["settings"],
            "streams_serving": {k: gate.get(k) for k in ("settings", "ratio", "interval")}}


def models(action: str, argv: list[str]) -> int:
    parser = _parser(f"models {action}", "Manage local model registrations; removing a registration keeps weight files.")
    if action in ("add", "remove"):
        parser.add_argument("model", help="exact model id from `ironmule models list`")
    if action == "add":
        parser.add_argument("--revision", help="exact cached snapshot revision")
        parser.add_argument("--cache-root", action="append", type=Path)
        parser.add_argument("--download", action="store_true", help="explicitly download this model through Hugging Face before registration")
    args = parser.parse_args(argv)
    store = ProductStore(args.state_dir)
    store.settings()  # A missing setup is an actionable error, not an implicit write.
    if action == "registered":
        _print({"models": [spec.as_dict() for spec in store.models()], "models_loaded": False})
        return 0
    if action == "remove":
        removed = store.remove_model(args.model)
        _print({"model": args.model, "registration_removed": removed, "weights_deleted": False})
        return 0 if removed else 1
    if action != "add":
        raise InvalidRequest("unknown model registry command")
    if args.download:
        if args.cache_root and len(args.cache_root) != 1:
            raise InvalidRequest("a download requires at most one explicit cache root")
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise InvalidRequest("model download requires the huggingface_hub dependency") from exc
        try:
            snapshot_download(args.model, revision=args.revision,
                              cache_dir=str(args.cache_root[0]) if args.cache_root else None,
                              allow_patterns=["*.json", "*.safetensors", "*.model", "*.tiktoken", "*.txt", "*.jinja"])
        except Exception as exc:
            # Third-party exceptions may include credentials or signed URLs.
            raise InvalidRequest("model download failed; check model access, revision and network connectivity") from exc
    rows = [row for row in inventory_rows(args.cache_root)
            if row["model_id"] == args.model and row["status"] == "available"
            and (args.revision is None or row["revision"] == args.revision)]
    if not rows:
        raise ModelNotFound("no complete local snapshot matched; use models list, --revision or an explicit --download")
    revisions = {row["revision"] for row in rows}
    if len(revisions) != 1:
        raise InvalidRequest("multiple cached revisions matched; select one with --revision")
    row = rows[0]
    spec = ModelSpec.from_dict(row)
    store.register_model(spec)
    _print({"registered": spec.as_dict(), "warnings": row.get("warnings", []),
            "models_loaded": False, "hardware_qualified": False})
    return 0


def status(argv: list[str]) -> int:
    parser = _parser("status --product", "Inspect product configuration without initializing a model.")
    parser.add_argument("--product", action="store_true")
    parser.add_argument("--json", action="store_true", help="JSON is the default output")
    args = parser.parse_args(argv)
    store = ProductStore(args.state_dir)
    _print({"schema": "ironmule.product_status.v1", "settings": store.settings(),
            "models": [spec.as_dict() for spec in store.models()],
            "optimization": store.optimization_status(), "hardware_qualified": False})
    return 0


class IdleTuner:
    """START1: tune this machine for the served model in idle windows, never beside a loaded worker.

    One GPU cannot tune and serve at once (the timings would carry the users' load, and
    `gpu_busy()` refuses). So the idle task releases the worker, runs `ironmule tune` (planner,
    bounded, paired confirmation) as its own process group, stops it the moment a request is
    waiting, and hands the service a fresh worker, which loads whatever profile was confirmed.
    The tune stores a profile only after its confirmation, so an interruption stores nothing.
    """

    POLL_S = 0.5
    MAX_FAILURES = 2

    def __init__(self, service: Any, spec: Any, make_backend: Any, *, popen: Any = subprocess.Popen,
                 log: Any = print, cuda_device: str | None = None) -> None:
        self.service, self.spec, self.make_backend, self.popen, self.log = service, spec, make_backend, popen, log
        # HW1: a server pinned to one GPU tunes on that GPU, not on whichever CUDA lists first.
        self.environ = None if cuda_device is None else {**os.environ, "CUDA_VISIBLE_DEVICES": cuda_device}
        self.done = False
        self.failures = 0
        tool = [sys.executable, "-c", "import sys, ironmule_cli; sys.exit(ironmule_cli.main(sys.argv[1:]))", "tune",
                "--model", spec.model_id]
        self.show = tool + ["--show"]
        self.tune = tool + ["--explorer", "planner", "--budget-minutes", "5"]

    def _confirmed(self) -> bool:
        shown = subprocess.run(self.show, capture_output=True, text=True, timeout=120, env=self.environ)
        return shown.returncode == 0 and "no profile for this hardware yet" not in shown.stdout

    def __call__(self, preempted: Any) -> None:
        if self.done or self.failures >= self.MAX_FAILURES:
            return
        if self._confirmed():
            self.done = True
            return
        self.log(json.dumps({"idle_tune": "started", "model": self.spec.model_id}), flush=True)
        backend = self.service.backend
        if backend is not None:
            backend.close()  # frees the GPU; a waiting request is served by the fresh worker below
        outcome = "interrupted"
        try:
            process = self.popen(self.tune, start_new_session=True, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=self.environ)
            while process.poll() is None:
                if preempted():
                    _stop_group(process)
                    break
                time.sleep(self.POLL_S)
            else:
                outcome = "done" if process.returncode == 0 else "failed"
        finally:
            fresh = self.make_backend()
            self.service.backend = fresh
            fresh.start()  # load before the scheduler takes the waiting requests
        if outcome == "done":
            self.done = True
        elif outcome == "failed":
            self.failures += 1
        self.log(json.dumps({"idle_tune": outcome, "model": self.spec.model_id}), flush=True)


def _stop_group(process: Any) -> None:
    """Stop a tune and every child it started (screening and confirmation processes)."""
    for sig, wait in ((signal.SIGTERM, 10), (signal.SIGKILL, 10)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def _qualified_knob_options(spec: Any, devices: list[str | None]) -> dict[str, Any]:
    """KP1: the worker option for a shipped class-A knob set bound to exactly this setup, else nothing."""
    from .knob_profile import framework_versions, qualified_knobs, shipped_knobs

    if not shipped_knobs():
        return {}
    from .device_pool import cuda_devices, gpu_name

    pinned = [device for device in devices if device is not None] or cuda_devices()[:1]
    found = qualified_knobs({"model_id": spec.model_id, "revision": spec.revision, "engine": "tuned",
                             "gpu": gpu_name(pinned) if pinned else None, **framework_versions()})
    if found is None:
        return {}
    knobs, record = found
    return {"engine_knobs": {"knobs": knobs, "source": f"qualified:{record['experiment']}"[:64]}}


def _engine_options(engine: str, width: int | None = None) -> dict[str, Any]:
    """The worker client's options that `--engine` sets beyond the execution variant; `width` is the stacked
    engine's (AG5: the agent's measured best width; None keeps 8)."""
    from .backend import DENSE_STARTUP_TIMEOUT

    if engine == "rust2":
        return {"engine_configuration": "rust2"}
    if engine == "dense":  # KB1: its probe compiles every kernel shape before the worker is ready
        return {"engine_configuration": "dense_stacked", "startup_timeout": DENSE_STARTUP_TIMEOUT,
                **({"dense_width": width} if width is not None else {})}
    return {}



def _ggml_agent_plan(width: dict[str, Any], root: Any, flash_only: bool = False) -> dict[str, Any] | None:
    """AG10: the configurations the ggml engine's agent may serve -- every width SEQ1 measured on this machine with the
    settings the quality gate passed -- and the one SEQ1's rule chose as the incumbent. None with fewer than two."""
    from ironmule.ggml_agent import configs_from_measurement

    if not width.get("step_s") or os.environ.get("IRONMULE_GGML_AGENT", "1") == "0":
        return None
    measured = width.get("measured") or [{"settings": width.get("settings") or {}, "step_s": width["step_s"],
                                          "step_one_s": width.get("step_one_s") or {}}]
    configs = configs_from_measurement(measured, int(width["seq_ctx"]))
    if flash_only:  # SP1: the shared pool needs flash attention (FA1u); widths size its pool
        configs = {k: c for k, c in configs.items() if c["settings"].get("flash_attn")}
    served = {k: True for k, v in (width.get("settings") or {}).items() if v}
    incumbent = next((k for k, c in configs.items()
                      if c["seqs"] == int(width["sequences"]) and c["settings"] == served), None)
    if len(configs) < 2 or incumbent is None:
        return None
    plan = {"configs": configs, "incumbent": incumbent, "root": str(root)}
    if width.get("experience_probe"):
        plan["experience_sha256"] = width["experience_probe"]["experience_sha256"]
    return plan


def _ggml_width_selection(gate: dict) -> str:
    """Describe the startup choice. Only a worker report can confirm a live switch."""
    if gate.get("agent"):
        return "adaptive"
    measured = gate.get("sequences")
    if not isinstance(measured, dict):
        return "fixed"
    if gate.get("streams_serving"):
        return "streams"
    if os.environ.get("IRONMULE_GGML_AGENT") == "0":
        return "disabled"
    return "no_alternative" if measured.get("step_s") else "no_timings"


def _local_ggml_options(args, spec, store, *, pinned: bool = False) -> dict:
    # Qualification sets these inputs for its subprocesses. Keep the results on
    # their worker; a later server in this process must see the caller's settings.
    from .w4_startup import TRACKED as tuned_env
    previous = {key: os.environ.get(key) for key in ("IRONMULE_KG_LIB", "IRONMULE_GGML_SEQS", *tuned_env)}
    try:
        result = _measure_ggml_options(args, spec, store, pinned=pinned)
        changes = {key: os.environ[key] for key in tuned_env if os.environ.get(key) != previous[key] and key in os.environ}
        if changes:
            result["ggml_worker_env"] = changes
        return result
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _show_gate_progress(event: str, index: int, count: int) -> None:
    messages = {
        "cached": "Verified a saved quality check for this model and machine.",
        "tokenize": "Preparing the local test prompts...",
        "reference": "Checking the reference answers and their repeat...",
        "tuning": "Ranking engine settings on this machine...",
        "checkpoint": "Reused a verified checkpoint for this step.",
        "candidate": f"Checking option {index} of {count}. The search stops at the first qualifying option.",
        "keep_reference": "Keeping the original reference settings.",
        "accuracy_loss": "Rejected this option because answer accuracy fell in at least one category.",
        "rejected": "This option did not meet all quality and execution checks.",
        "shared": "Checking shared cache access...",
        "streams": "Checking independent streams...",
    }
    if event in messages:
        print(f"  {messages[event]}", file=sys.stderr, flush=True)


def _qualify_ggml_kernels(snapshot, gguf, cache, *, progress=None):
    """Keep only a qualified kernel selection, including after the generated kernel fails."""
    from ironmule.ggml_engine import gate
    from ironmule.ggml_gate_diagnostics import sanitize

    def qualify(mode):
        result = gate(snapshot, gguf, cache=cache, **({"progress": progress} if progress else {}))
        summary = {"kernel_mode": mode, "passes": result.get("passes") is True,
                   "diagnostic": sanitize(result.get("diagnostic"))}
        print(json.dumps({"ggml_gate": {**summary, "ratio": result.get("ratio"),
                                       "interval": result.get("interval")}}), flush=True)
        return result, summary

    probe = os.environ.get("IRONMULE_KG5") == "1"
    mode = "generated" if probe or os.environ.get("IRONMULE_KG_LIB") else "stock"
    result, first = qualify(mode)
    diagnostic = first["diagnostic"] or {}
    # Tokenization, model mutation and the unmodified reference precede any candidate kernel. A
    # separate explicitly requested KG5 experiment must continue to require its dispatch witness.
    if (not first["passes"] and mode == "generated" and not probe
            and os.environ.get("IRONMULE_W4_MEMORY") != "repeatable"
            and diagnostic.get("stage") not in {"tokenize", "reference", "model_changed"}):
        from .w4_startup import stock as use_stock

        if os.environ.get("IRONMULE_W4_TABLE") or os.environ.get("IRONMULE_GGML_PACK") == "1":
            use_stock()
        else:
            os.environ.pop("IRONMULE_KG_LIB", None)
        result, stock = qualify("stock")
        result = {**result, "kernel_fallback": {"attempts": [first, stock], "serving": "stock" if stock["passes"] else None}}
    if result.get("passes") is not True:
        diagnostic = sanitize(result.get("diagnostic")) or {}
        raise InvalidRequest("--engine ggml: the GGUF did not pass the quality gate on this machine "
                             f"({diagnostic.get('stage', 'gate')}: {diagnostic.get('code', 'unclassified')})")
    return result


@contextlib.contextmanager
def _startup_phase(args, description: str):
    """Keep long first-start checks visible without claiming a completion percentage."""
    if not getattr(args, "chat_progress", False):
        yield
        return
    print(f"{description}...", file=sys.stderr, flush=True)
    started = time.monotonic()
    done = threading.Event()

    def report():
        while not done.wait(60):
            elapsed = int(time.monotonic() - started)
            print(f"{description}... {elapsed} s elapsed", file=sys.stderr, flush=True)

    progress = threading.Thread(target=report, name="ggml-startup", daemon=True)
    progress.start()
    try:
        yield
    finally:
        done.set()
        progress.join()


def _measure_ggml_options(args, spec, store, *, pinned: bool) -> dict:
    """Qualify the GGUF on the devices actually visible in this process."""
    from ironmule.ggml_engine import available

    from .backend import DENSE_STARTUP_TIMEOUT

    reason = available()
    if reason is not None:
        hint = " On Linux, run ironmule ggml build --help to install a backend." if sys.platform == "linux" else ""
        raise InvalidRequest(f"--engine ggml: {reason}.{hint}")
    from ironmule.ggml_engine import cuda_kernel_device
    from ironmule.ggml_engine import gpu_layers as ggml_gpu_layers

    layers = ggml_gpu_layers()
    if pinned and layers == 0:
        raise InvalidRequest("--gpus needs GPU offload; IRONMULE_GGML_GPU_LAYERS=0 selects the CPU")
    cuda = bool(layers and cuda_kernel_device())
    if pinned and not cuda:
        raise InvalidRequest("--gpus needs one visible GGML CUDA device per worker; select ROCm GPUs with ROCR_VISIBLE_DEVICES")
    if os.environ.get("IRONMULE_KG_LIB") and layers and not cuda:
        raise InvalidRequest("a generated CUDA kernel library needs exactly one GGML CUDA device")
    generation = None
    managed_w4 = False
    requested = bool(os.environ.get("IRONMULE_KG_LIB")) or os.environ.get("IRONMULE_KG", "1") != "0"
    if cuda and requested:
        from ironmule.ggml_binary import cuda_kg1_hook

        hook = cuda_kg1_hook()
        if hook is False:
            # The mapped CUDA backend cannot consume this plugin. Qualify its real kernels directly,
            # including when the parent environment supplied a plugin for a different CUDA build.
            os.environ.pop("IRONMULE_KG_LIB", None)
            generation = {"status": "skipped", "reason": "cuda_backend_has_no_kg1_hook"}
    elif cuda:
        generation = {"status": "disabled", "reason": "IRONMULE_KG=0"}
    if generation is not None:
        print(json.dumps({"ggml_kernel_generation": generation}), flush=True)
    elif cuda and not os.environ.get("IRONMULE_KG_LIB"):
        # KG1 (ST2, 2026-11-15): kernels generated and tuned for this GPU and model, once, then cached;
        # the gate below runs with them, and the engine keeps them per token count where its step is
        # faster. On a T4 one request 1.27x the engine without them (docs/LAB.md, KG2). IRONMULE_KG=0: off
        try:
            from ironmule.kernel_gen import compute_capability, ensure

            library = None
            if os.environ.get("IRONMULE_W4", "1") != "0" and int(compute_capability() or 0) >= 80:
                # W4 (2026-11-19): on Ampere and newer, IronMule's tile-order tensor-core kernels, tuned on this
                # GPU for this GGUF; with them prompts are packed into one native call (PK1) whose prompt matmuls
                # the engine may route through cuBLAS (PK2), in micro-batches of up to 8192 rows
                from ironmule.w4_kernels import ensure as ensure_w4

                try:
                    got = ensure_w4(str(Path(args.gguf).resolve()), Path(store.root) / "kernels" / "w4",
                                    log=lambda *a, **k: None)
                except Exception as exc:  # a new architecture may still support the general CUDA generator
                    print(json.dumps({"w4_fallback": f"{type(exc).__name__}: {exc}"[:300]}), flush=True)
                    got = None
                if got is not None:
                    library = got[0]
                    managed_w4 = True
                    os.environ["IRONMULE_W4_TABLE"] = str(got[1])
                    os.environ.setdefault("IRONMULE_GGML_PACK", "1")
                    os.environ.setdefault("IRONMULE_GGML_UBATCH", "8192")
                    # GR3 (2026-11-22): decode steps of up to 32 rows as one CUDA graph launch (A100, Qwen3-32B, real
                    # prompts: 32.96 -> 30.89 ms per 32-row step, the same greedy tokens); the quality gate's and the
                    # width measurement's children keep one-row graphs
                    os.environ.setdefault("IRONMULE_CUDA_GRAPHS_ROWS", "32")
            if library is None:
                library = ensure(str(Path(args.gguf).resolve()), Path(store.root) / "kernels",
                                 log=lambda line: None, gguf_revision=(spec.revision if args.model is None else None))
            if library is not None:
                os.environ["IRONMULE_KG_LIB"] = str(library)
                print(json.dumps({"ggml_kernels": str(library)}), flush=True)
        except Exception as exc:  # noqa: BLE001 - llama.cpp's own kernels serve without them
            print(json.dumps({"ggml_kernels": None, "reason": f"{type(exc).__name__}: {exc}"[:300]}),
                  flush=True)
    from . import w4_startup

    draft_bytes = (int(1.5 * os.path.getsize(args.draft_gguf)) + 2**30) if args.draft_gguf else 0
    observation = {}
    checks = w4_startup.qualification_root(store.root) if cuda else Path(store.root)
    memory = w4_startup.prepare(args.gguf, checks, managed=managed_w4, other=draft_bytes,
                                observation=observation) if cuda else None
    if memory:
        print(json.dumps({"ggml_w4_memory": memory["proposal"]}), flush=True)
    w4_startup.verify(memory, args.gguf)
    with _startup_phase(args, "Checking GGUF answer quality on this machine"):
        updates = {"progress": _show_gate_progress} if getattr(args, "chat_progress", False) else {}
        checked = _qualify_ggml_kernels(spec.snapshot_path, args.gguf, checks / "ggml-gate", **updates)
    memory = w4_startup.after_gate(memory, checked)
    if memory is not None:
        w4_startup.verify(memory, args.gguf)
        checked = {**checked, "w4_memory": memory}
        if observation:
            checked["w4_capacity"] = observation
    if generation is not None:
        checked = {**checked, "kernel_generation": generation}
    pooled = checked
    checked = _ggml_streams(checked, bool(ggml_gpu_layers()))
    if not os.environ.get("IRONMULE_GGML_SEQS"):  # SEQ1: the engine chooses its width on this machine
        from ironmule.ggml_engine import choose_sequences

        # DM1: the draft model's weights (packed once more by the AMX kernels) and its few sequences
        overhead = draft_bytes + w4_startup.width_cost(memory)
        with _startup_phase(args, "Checking parallel request capacity"):
            width = choose_sequences(args.gguf, checked.get("settings"), cache=checks / "ggml-gate",
                                     extra_bytes=overhead, **({"experience_root": Path(store.root)}
                                         if layers and args.agent == "on" else {}))
        os.environ["IRONMULE_GGML_SEQS"] = str(width["sequences"])  # the worker and its client follow it
        checked = {**checked, "sequences": width}
        if checked.get("streams_serving") and int(width["sequences"]) < STREAMS_MIN:
            # KG3: one stream per request serves as many requests at once as the width; below this the
            # shared pool (twice the width) serves more (a T4 with 8: 261 against 430 tok/s at 32 requests)
            checked = {**pooled, "sequences": width}
        if checked.get("streams_serving"):
            print(json.dumps({"ggml_streams": {**checked["streams_serving"],
                                               "sequences": int(width["sequences"])}}), flush=True)
        shared = checked.get("shared") or {}
        if (shared.get("passes") and os.environ.get("IRONMULE_GGML_SHARED", "1") != "0"
                and not checked.get("streams_serving")):
            from ironmule.ggml_engine import LLAMA_MAX_SEQ, fa1_version, gpu_layers

            # SP1: one pool, prefixes shared; twice the requests at once. On a CPU through FA1u; on a GPU
            # through llama.cpp's own flash attention, where PAD1 needs the one pool (MG2 v6 on a T4: 1.32-
            # 1.40x llama-server at 8 requests, the same facts, 47-50 of 50 answers token for token)
            if fa1_version() >= 3 or gpu_layers() > 0:
                cap = int(os.environ.get("IRONMULE_GGML_SHARED_CAP") or min(LLAMA_MAX_SEQ // 2,
                                                                          2 * int(width["sequences"])))
                checked["shared_serving"] = {"settings": shared["settings"], "cap": cap,
                                             "ratio": shared.get("ratio"),
                                             "interval": shared.get("interval")}
                print(json.dumps({"ggml_shared_pool": checked["shared_serving"]}), flush=True)
        plan = (None if args.agent != "on" or checked.get("streams_serving")  # KG3: KV switches undo the streams
                else _ggml_agent_plan(width, store.root, flash_only=bool(checked.get("shared_serving"))))
        if plan is not None:  # AG10: the agent may switch among the measured widths while it serves
            checked["agent"] = plan
            os.environ["IRONMULE_GGML_SEQS"] = str(max(c["seqs"] for c in plan["configs"].values()))
        if checked.get("shared_serving"):  # the service feeds up to the pool's running requests
            os.environ["IRONMULE_GGML_SEQS"] = str(max(int(os.environ["IRONMULE_GGML_SEQS"]),
                                                       checked["shared_serving"]["cap"]))
        print(json.dumps({"ggml_sequences": {k: width.get(k) for k in ("sequences", "fitting", "rates",
                                                                       "reason")}}), flush=True)
    if args.draft_gguf:
        checked = {**checked, "draft": {"gguf": str(Path(args.draft_gguf).resolve())}}
    elif args.speculate != "off" and ggml_gpu_layers():
        from ironmule.draft_model import suggest_draft

        # DM2: on a GPU a draft model of the same family speeds up one or two users (SG1 v3 on a T4:
        # 54.3 against 47.3 tok/s for Qwen3-4B); named only, never downloaded without the user's command
        hint = suggest_draft(str(args.gguf))
        if hint is not None:
            print(json.dumps({"draft_model_suggestion": hint}), flush=True)
    if os.environ.get("IRONMULE_PILOT_LEARN", "1" if args.agent == "on" else "0") == "1":
        checked = {**checked, "pilot_state_root": str(store.root)}
    if args.agent == "on":
        checked = {**checked, "admission_state_root": str(store.root)}
    # PI1: the worker loads the GGUF, measures this machine's step costs for the Pilot and, with a draft
    # model, its draft calls before it is ready; on a 4-vCPU Xeon that took about 105 s of the default 120
    w4_startup.verify(memory, args.gguf)
    return {"ggml_kernel_library": os.environ.get("IRONMULE_KG_LIB", ""),
            "ggml_sequences": int(os.environ.get("IRONMULE_GGML_SEQS") or 0) or None,
            "engine_configuration": "ggml", "ggml_gguf": str(Path(args.gguf).resolve()),
            "ggml_gate": checked, "startup_timeout": DENSE_STARTUP_TIMEOUT,
            **({"speculate": True} if args.speculate != "off" else {})}


def _pinned_ggml_options(device: str, args, spec: ModelSpec, store: ProductStore) -> dict:
    """Return only this card's measured options; the driver's visibility is set before process startup."""
    from .placement_devices import worker_environment
    environment = worker_environment(device)
    options = {k: getattr(args, k) for k in ("gguf", "draft_gguf", "speculate", "agent", "model")}
    if getattr(args, "chat_progress", False):
        options["chat_progress"] = True
    payload = {"options": options, "spec": spec.as_dict(), "root": str(store.root), "pinned": device not in ("cpu", "local")}
    if device.startswith("rocm:"):
        payload.update(pinned=False, rocm_bus=device.removeprefix("rocm:"))
    child = subprocess.run([sys.executable, "-m", "ironmule_product.pinned_ggml"],
                           env={**os.environ, **environment},
                           input=json.dumps(payload, default=str), text=True, stdout=subprocess.PIPE)
    if child.returncode:
        raise InvalidRequest(f"GGUF qualification failed on worker {device}")
    try:
        result = json.loads(child.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError) as exc:
        raise InvalidRequest(f"GGUF worker {device} returned no readable qualification") from exc
    if device.startswith("rocm:"):
        result["ggml_gate"]["placement_rocm_bus"] = payload["rocm_bus"]
    if device in ("cpu", "local") or device.startswith("rocm:"):
        result["ggml_worker_env"] = {**environment, **result.get("ggml_worker_env", {})}
    return result


def _agent_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ggml-dir", type=Path, help="with --gguf, use a backend built by ironmule ggml build")
    parser.add_argument("--agent", choices=("off", "on"),
                        help="Enable local learning on the model worker. With GGUF, test prompt budgets and "
                             "eligible worker settings. With MLX, the agent can choose a qualified engine and "
                             "numeric plan, which may change answers. Default off, or on with --placement auto. "
                             "Use separately from --learning and --dispatch-policy.")
    parser.add_argument("--placement", choices=("reference", "auto"), default="reference",
                        help="With --gguf, auto qualifies available CPU and GPU workers and tests routing "
                             "while idle. --agent off keeps automatic routing but disables the worker agent.")


def serve(argv: list[str], *, calibration_minutes: float | None = None,
          on_ready: Callable[[int], None] | None = None) -> int:
    parser = _parser("serve", "Serve a local GGUF or a registered model through the OpenAI-compatible API.")
    choice = parser.add_mutually_exclusive_group()  # one of --model, --no-model or --gguf (GG4), checked below
    choice.add_argument("--model", help="registered model to keep loaded")
    choice.add_argument("--no-model", action="store_true", help="control plane only; generation returns unavailable")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--api-key-env", default="IRONMULE_API_KEY", help="environment variable holding the API token")
    parser.add_argument("--tls-cert", type=str)
    parser.add_argument("--tls-key", type=str)
    parser.add_argument("--draft-gguf", default=None,
                        help="DM1 (with --gguf): a small GGUF of the same model family (the same tokenizer) that drafts "
                             "the next tokens while one or two requests run; the served model verifies every draft, so "
                             "answers are its own. Implies --speculate context. On a 4-vCPU Xeon one request ran 1.6x "
                             "faster with Qwen3-0.6B drafting for Qwen3-4B")
    parser.add_argument("--gguf", default=None,
                        help="GG1: the GGUF llama.cpp serves. With --model, for that registered model: it must give "
                             "the model's token ids. Without --model (GG4), on its own as `gguf/<file name>`, with the "
                             "tokenizer and chat template it carries. Either way it serves only after its quality gate "
                             "passed on this machine. `tools/gguf_from_mlx.py` builds one from a registered MLX model")
    parser.add_argument("--engine", choices=("reference", "tuned", "rust2", "dense", "ggml", "stock", "ironmule"),
                        default=None,
                        help="default reference; with --agent on and no --compute-dtype the agent chooses the plan and "
                             "engine itself on this machine (AG4). stock/ironmule are the earlier names of "
                             "reference/tuned. "
                             "experimental: stream from IronMule's engine with this machine's confirmed "
                             "`ironmule tune` profile (the untuned engine where none exists); not yet faster "
                             "than reference everywhere, and its tokens follow IronMule's engine (SERVE6, EXACT1). "
                             "rust2 (CUDA, Qwen3 dense 4-bit): the rust2 binary named by IRONMULE_RUST2_BINARY, "
                             "with the DSpark draft in IRONMULE_RUST2_DRAFT if set (RUST2-SRV). "
                             "dense (CUDA below compute capability 8, Qwen 3 bf16 or Gemma 3 at 4 bit; on a machine without a "
                             "GPU, Llama and Qwen checkpoints on the CPU stacked plan, CPU6): the opt-in dense "
                             "numeric plan, up to eight requests in one decode step through IronMule's own kernels; "
                             "answers differ from the other engines' but never with the group (KB1, KB2)",)
    parser.add_argument("--no-thinking", action="store_true",
                        help="answer without a thinking section where the model's chat template has one "
                             "(start sets it on a machine without a GPU, CPU5)")
    parser.add_argument("--chat-reuse", action="store_true",
                        help="reuse each chat's earlier turns instead of recomputing them (--engine tuned only); "
                             "exact within its own plan, which differs from the strict one (SERVE7)")
    parser.add_argument("--compute-dtype", choices=("float32", "float16", "native", "dequantize"), default=None,
                        help="opt-in numeric plan for GPUs that emulate bf16 (NVIDIA below Ampere), or "
                             "dequantize on a machine without a GPU; changes output; see `ironmule plans`")
    parser.add_argument("--speculate", choices=("auto", "context", "off"), default="auto",
                        help="SP2 (the CPU stacked engine): verify drafts copied from the request's own prompt and "
                             "answer, several positions in one step, with how many learned while it serves; every "
                             "token stays the engine's own. Opt-in: `context` with --engine dense (or the agent's "
                             "stacked engine); `auto` and `off` leave it off, since its hardware test SP2-H did not "
                             "pass its bound. A plan whose verify window is not bit-identical on this machine never "
                             "speculates; /health says what serves")
    parser.add_argument("--cpu-blas", choices=("stock", "openblas"), default="stock",
                        help="CPU6 (Linux x86-64, no GPU): `openblas` runs MLX's float32 matrix products on an "
                             "OpenBLAS found on this machine (NumPy's bundled one first) instead of the reference BLAS "
                             "the mlx-cpu wheel ships; several times faster with --compute-dtype dequantize or float32. "
                             "Opt-in: a different summation order can change answers. /health says which BLAS serves "
                             "and, if the optimised one could not, why")
    parser.add_argument("--learning", choices=("off", "active", "paused"), default="off",
                        help="RSI3-LIVE: learn group width and gather wait from this server's own traffic "
                             "(cost model, sequential RL, dreaming); only a qualified policy replaces the reference. "
                             "Pause/resume at runtime via POST /v1/ironmule/learning or the chat page")
    parser.add_argument("--no-dreaming", action="store_true",
                        help="with --learning: the same learner without model rollouts (comparison arm)")
    parser.add_argument("--no-replay", action="store_true",
                        help="with --learning: no idle replay qualification (an external harness qualifies, P3)")
    _agent_arguments(parser)
    parser.add_argument("--gpus", default=None, metavar="all|0,1",
                        help="HW1: one model worker per listed CUDA GPU (`all`: every GPU this machine shows), "
                             "each request on the GPU with the shortest queue. Each worker loads the whole model; "
                             "live learning and idle tuning run only with one GPU. Default: one worker, as before")
    parser.add_argument("--dispatch-policy", default=None, metavar="POLICY.json",
                        help="LD1: opt-in learned dispatch (where, in which order and how wide requests run; "
                             "never what they answer). Needs --dispatch-evidence for this model, revision and "
                             "GPUs; without matching evidence the reference dispatch serves and /health says why")
    parser.add_argument("--dispatch-evidence", default=None, metavar="EVIDENCE.json",
                        help="LD1: the passed hardware comparison that qualifies --dispatch-policy")
    parser.add_argument("--schedule", choices=("auto", "reference"), default="auto",
                        help="RL6: `auto` runs a fixed schedule (group width, shortest output limit first) that "
                             "ships with the hardware comparison that qualified it, only on exactly the engine, "
                             "model, revision, GPU and GPU count it was measured on, and only when no serving "
                             "policy is stored; `reference` keeps the default schedule. /health shows which serves")
    parser.add_argument("--knobs", choices=("auto", "reference"), default="auto",
                        help="KP1: `auto` gives --engine tuned the knob set (compiled step, fewer host reads) that "
                             "ships with the hardware comparison that qualified it, only on exactly the model, "
                             "revision, GPU and MLX versions it was measured on, only knobs that leave every answer "
                             "unchanged, and only when no tune profile is stored; `reference` keeps the engine's "
                             "default knobs")
    args = parser.parse_args(argv)
    auto_place = args.placement == "auto"
    if auto_place and (not args.gguf or args.gpus or args.dispatch_policy or args.learning != "off"):
        parser.error("--placement auto selects workers for --gguf and owns request placement")
    args.agent = args.agent or ("on" if auto_place else "off")
    if args.model is None and not args.no_model and args.gguf is None:
        parser.error("one of --model, --no-model or --gguf is required")
    if args.no_model and args.gguf is not None:
        parser.error("--no-model starts no worker; --gguf serves one")
    if args.gguf is not None and args.engine is None:  # a GGUF names the ggml engine (GG1); AG10 is its agent
        args.engine = "ggml"
    if args.draft_gguf is not None:
        if args.gguf is None:
            parser.error("--draft-gguf drafts for a --gguf (DM1)")
        if not Path(args.draft_gguf).is_file():
            parser.error("--draft-gguf names no file")
        if args.speculate == "off":
            parser.error("--draft-gguf is speculation; use it without --speculate off")
        args.speculate = "context"
    agent_chooses = args.agent == "on" and args.engine is None and args.compute_dtype is None and not args.no_model
    args.engine = {"stock": "reference", "ironmule": "tuned", None: "reference"}.get(args.engine, args.engine)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be from 0 to 65535")
    if args.engine != "reference" and args.compute_dtype is not None:
        parser.error("--compute-dtype runs on the stock engine only")  # stock = reference
    if args.gpus is not None and args.no_model:
        parser.error("--gpus places model workers; --no-model starts none")
    if args.speculate == "context" and args.engine not in ("dense", "ggml") and not agent_chooses:
        parser.error("--speculate context needs --engine dense, --engine ggml or --agent on (SP2)")
    if (args.engine == "ggml") != (args.gguf is not None):
        parser.error("--engine ggml and --gguf go together (GG1)")
    if args.cpu_blas != "stock" and args.gpus is not None:
        parser.error("--cpu-blas applies to CPU workers; --gpus pins workers to GPUs")
    if (args.dispatch_policy is None) != (args.dispatch_evidence is None):
        parser.error("--dispatch-policy and --dispatch-evidence go together")
    if args.dispatch_policy is not None and args.learning != "off":
        parser.error("--dispatch-policy and --learning both decide groups; use one")
    if args.agent == "on" and (args.learning != "off" or args.dispatch_policy is not None):
        parser.error("--agent decides groups itself; use it without --learning and --dispatch-policy")
    args.chat_progress = on_ready is not None
    backend_scope = contextlib.nullcontext()
    if args.ggml_dir is not None:
        if args.gguf is None:
            parser.error("--ggml-dir requires --gguf FILE")
        from .ggml_install import selected
        backend_scope = selected(args.ggml_dir)
    with backend_scope:
        return _serve(args, agent_chooses=agent_chooses, calibration_minutes=calibration_minutes, on_ready=on_ready)


def _serve(args, *, agent_chooses: bool, calibration_minutes: float | None,
           on_ready: Callable[[int], None] | None) -> int:
    from .backend import MLXWorkerClient
    from .calibration import CalibrationFailure, model_lease
    from .http_server import create_server
    from .service import ProductService

    auto_place = args.placement == "auto"
    store = ProductStore(args.state_dir)
    if auto_place:
        store.setup("server", only_if_missing=True)
    else:
        store.settings()
    backend = service = server = agent_setup = None
    ggml_options: dict[str, Any] = {}
    lease = None
    lease_entered = False
    previous_term = signal.getsignal(signal.SIGTERM)

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        spec = store.model(args.model) if args.model else None
        if spec is None and args.gguf is not None:  # GG4: the GGUF on its own: its tokenizer and template, no snapshot
            from ironmule.gguf_tokenizer import gguf_model_id, gguf_revision

            from .types import ModelSpec

            path = Path(args.gguf).resolve()
            if not path.is_file():
                raise InvalidRequest("--gguf names no file")
            spec = ModelSpec(gguf_model_id(str(path)), gguf_revision(str(path)), str(path), path.stat().st_size)
            print(json.dumps({"gguf_model": spec.model_id}), flush=True)
        if spec is not None:
            lease = model_lease(store)
            try:
                lease.__enter__()
                lease_entered = True
            except CalibrationFailure as exc:
                raise InvalidRequest("model resources are in use by another IronMule operation") from exc
            agent_setup = None
            if agent_chooses:  # AG4: the agent sets up plan and engine itself, once per machine and model
                agent_setup = _agent_setup(spec)
                args.engine = agent_setup["engine"]
                args.compute_dtype = agent_setup["compute_dtype"] if args.engine == "reference" else None
                if agent_setup.get("cpu_blas") and args.gpus is None:  # CPU6 step 3: the BLAS it chose and gated
                    args.cpu_blas = agent_setup["cpu_blas"]
            if args.engine != "reference" and args.compute_dtype is not None:
                raise InvalidRequest(f"--engine {args.engine} and --compute-dtype cannot be combined yet")
            if args.chat_reuse and args.engine != "tuned":
                raise InvalidRequest("--chat-reuse needs --engine tuned")
            devices = [None]
            if args.gpus is not None:
                from .device_pool import cuda_devices, select_devices
                devices = select_devices(args.gpus, cuda_devices())
            if auto_place:
                from .placement_devices import candidates
                devices = candidates(Path(args.gguf).stat().st_size,
                                     Path(args.draft_gguf).stat().st_size if args.draft_gguf else 0)
                if not devices:
                    raise InvalidRequest("available CPU/GPU memory is too small for this GGUF and its working set")
            if len(devices) > 1 and args.learning != "off":
                raise InvalidRequest("--learning models one worker; use it with one GPU (HW1)")
            if args.engine == "route" and len(devices) > 1:  # only the agent chooses `route`
                agent_setup = _fallback_setup(agent_setup, "its two paths share one card, and this server runs on "
                                              "several", agent_setup.get("compute_dtype"))
                args.engine, args.compute_dtype = "reference", agent_setup["compute_dtype"]
            knob_options = _qualified_knob_options(spec, devices) if (
                args.knobs == "auto" and args.engine == "tuned") else {}
            # AG5: the stacked engine serves at the width the agent measured best on this card (None keeps 8).
            stacked_width = (agent_setup or {}).get("width") if args.engine in ("dense", "route") else None

            ggml_options: dict[str | None, dict] = {}
            if args.engine == "ggml":
                if devices == [None]:
                    ggml_options[None] = _local_ggml_options(args, spec, store)
                else:
                    # A process can initialize CUDA only once: pin before importing the bindings or probing.
                    for device in devices:
                        try:
                            ggml_options[device] = _pinned_ggml_options(device, args, spec, store)
                        except InvalidRequest as exc:
                            if not auto_place:
                                raise
                            print(json.dumps({"placement_skipped": device, "reason": str(exc)}), flush=True)
                    if auto_place:
                        devices = list(ggml_options)
                        if not devices:
                            raise InvalidRequest("no placement worker passed this GGUF's hardware quality gate")

            def make_backend(device=devices[0]):
                # SP2: speculation on the stacked engine where asked. SP2-H (2026-11-10) did not pass its bound, so
                # `auto` leaves it off, also where the agent chose that engine (BACKLOG SP2, Tier 0)
                speculate = args.engine == "dense" and args.speculate == "context"
                if args.engine == "ggml":
                    # MG2: with --gpus each worker sees one GPU and offloads every layer to it (data parallel)
                    cuda_device = None if device in (None, "cpu", "local") or device.startswith("rocm:") else device
                    return MLXWorkerClient(spec, thinking=not args.no_thinking, execution_variant="current_engine",
                                           cuda_device=cuda_device, **ggml_options[device])
                return MLXWorkerClient(spec, compute_dtype=args.compute_dtype, chat_reuse=args.chat_reuse,
                                       thinking=not args.no_thinking, cuda_device=device,
                                       cpu_blas=None if args.cpu_blas == "stock" else args.cpu_blas,
                                       execution_variant="reference" if args.engine == "reference" else "current_engine",
                                       **_engine_options(args.engine, stacked_width), **knob_options,
                                       **({"speculate": True} if speculate else {}))
            def start_serving() -> tuple[Any, Any]:
                """(service, backend) for the engine `args` names now."""
                if args.engine == "route":  # AG4 step 2: the single path and the stacked engine on one card
                    # AG6: the router learns its serving mode (route, stacked or single) by dreaming (AG6-H)
                    from ironmule_product.path_router import PolicyRouter

                    from .device_pool import start_paths
                    device = devices[0]
                    blas = None if args.cpu_blas == "stock" else args.cpu_blas
                    single = lambda: MLXWorkerClient(spec, compute_dtype=agent_setup["compute_dtype"],  # noqa: E731
                                                     thinking=not args.no_thinking, cuda_device=device, cpu_blas=blas)
                    stacked = lambda: MLXWorkerClient(spec, thinking=not args.no_thinking,  # noqa: E731
                                                      cuda_device=device, execution_variant="current_engine",
                                                      cpu_blas=blas, **_engine_options("dense", stacked_width))
                    label = device if device is not None else "0"
                    return start_paths(store, spec, [single, stacked], [f"{label}:single", f"{label}:stacked"],
                                       ProductService, PolicyRouter.from_setup(agent_setup)), None
                if auto_place:
                    from .device_pool import start_pool
                    from .placement import Placement
                    pool = start_pool(store, spec, devices, make_backend, ProductService, allow_partial=True)
                    try:
                        pool.hardware_placement = Placement(pool, ggml_options, store.root)
                    except (OSError, ValueError, subprocess.SubprocessError) as exc:
                        pool.hardware_placement_error = f"{type(exc).__name__}: {exc}"[:300]
                        print(json.dumps({"placement_reference": pool.hardware_placement_error}), flush=True)
                    for device, reason in pool.start_failures.items():
                        print(json.dumps({"placement_skipped": device, "reason": reason}), flush=True)
                    return pool, None
                if len(devices) > 1:
                    from .device_pool import start_pool
                    return start_pool(store, spec, devices, make_backend, ProductService), None
                started = make_backend()
                try:
                    started.start()
                except BaseException:
                    started.close()
                    raise
                return None, started

            try:
                service, backend = start_serving()
            except Exception as exc:  # noqa: BLE001 - only the agent's own choice falls back
                if not agent_chooses:
                    raise  # a plan the caller named is kept, and its failure reported
                # The agent's choice did not start here (a worker that ran out of memory, a kernel that failed):
                # its gated numeric plan on the reference engine serves instead, else stock; never silently.
                tried, failure = {(args.engine, args.compute_dtype)}, exc
                for compute_dtype in (agent_setup.get("compute_dtype"), None):
                    if ("reference", compute_dtype) in tried:
                        continue
                    tried.add(("reference", compute_dtype))
                    agent_setup = _fallback_setup(agent_setup, failure, compute_dtype)
                    args.engine, args.compute_dtype = "reference", compute_dtype
                    try:
                        service, backend = start_serving()
                        break
                    except Exception as again:  # noqa: BLE001 - the next fallback, or the last failure below
                        failure = again
                else:
                    raise failure
        if service is None:
            service = ProductService(store, backend=backend, spec=spec)
            if spec is not None:
                service.make_backend = make_backend  # STAB1: a lost worker is replaced, within bounds
        if args.schedule == "reference":
            from .serving_policy import ServingPolicy

            for shard in getattr(service, "shards", [service]):
                shard.policy = ServingPolicy()
        if spec is not None and args.learning != "off":
            service.learning = _live_learning(store, service, spec, args)
        if spec is not None and args.agent == "on" and agent_setup is not None:
            for each in [service, *getattr(service, "shards", [])]:
                each.agent_setup = {k: agent_setup.get(k) for k in ("engine", "compute_dtype", "reason", "decision",
                                                                    "numeric", "stacked", "levers", "fallback_from",
                                                                    "cpu_blas", "blas")}
        if spec is not None and args.agent == "on" and args.engine == "route":
            print(json.dumps({"agent": {"serving": "two paths on one card; the agent dreams whether to route, stack or "
                                                   "serve single", "reason": agent_setup["reason"]}}), flush=True)
        elif spec is not None and args.agent == "on" and args.engine == "ggml":
            # AG10: the ggml engine batches continuously and reuses sequences; its own agent (in the worker) learns,
            # dreams and switches its width and attention; the group agent (AG1) would price the wrong engine
            from .live_view import WIDTH_SELECTION

            workers = getattr(service, "shards", [service])
            for index, (worker, device) in enumerate(zip(workers, getattr(service, "devices", devices), strict=True)):
                gate = ggml_options[device].get("ggml_gate") or {}
                plan = gate.get("agent")
                selection = worker.ggml_width_selection = _ggml_width_selection(gate)
                print(json.dumps({"agent": {
                    **({"worker": index + 1} if len(workers) > 1 else {}),
                    "serving": "the ggml engine's own agent (AG10)" if plan else "startup GGML width",
                    "width_selection": selection, "reason": WIDTH_SELECTION[selection],
                    "configurations": sorted((plan or {}).get("configs", {}))}}), flush=True)
        elif spec is not None and args.agent == "on" and args.engine == "dense":
            # AG4: the stacked engine serves its measured schedule (w8, slot reuse); the online agent does not
            # attach yet, because its world model prices one group at a time, not slot reuse (AG4, step 3).
            print(json.dumps({"agent": {"serving": "the chosen stacked engine's own schedule", "reason":
                                        "the online agent does not model slot reuse yet"}}), flush=True)
        elif spec is not None and args.agent == "on":
            shards = getattr(service, "shards", None)
            try:
                if shards:  # AG2: one agent per GPU, bound to its card, ordering and learning from that card's queue
                    from .agent import share_lengths

                    agents = [_agent(store, shard, spec, card=device) for shard, device in zip(shards, service.devices)]
                    share_lengths(agents)  # answer lengths depend on the model, not the card
                    service.agents = agents
                    for shard, agent in zip(shards, agents):
                        shard.agent = shard.dispatch = agent
                else:
                    agent = _agent(store, service, spec)
                    service.agent = service.dispatch = agent
            except Exception as exc:  # noqa: BLE001 - the server's own schedule serves without the online agent
                print(json.dumps({"agent": {"serving": "the server's own schedule", "reason":
                                            f"the online agent did not start ({type(exc).__name__}: {exc})"[:300]}}),
                      flush=True)
        wants_schedule = (args.schedule == "auto" and args.gpus is not None and args.learning == "off"
                          and args.dispatch_policy is None)
        binding = None
        if spec is not None and (args.dispatch_policy is not None or wants_schedule):
            from .device_pool import cuda_devices, gpu_name
            pinned = [device for device in devices if device is not None] or cuda_devices()[:1]
            binding = {"model_id": spec.model_id, "revision": spec.revision, "engine": args.engine,
                       "gpu": gpu_name(pinned) if pinned else None, "devices": len(devices)}
        if binding is not None and wants_schedule:
            from .serving_policy import qualified_schedule, stored_policy_exists
            qualified = None if stored_policy_exists(store.root) else qualified_schedule(binding)
            if qualified is not None:  # RL6, confirmed by LD1-V: only on the setup it was measured on
                for shard in getattr(service, "shards", [service]):
                    shard.policy = qualified[0]
        if binding is not None and args.dispatch_policy is not None:
            from .learned_dispatch import LearnedDispatch
            dispatch = LearnedDispatch.load(args.dispatch_policy, args.dispatch_evidence, binding,
                                            kill_path=store.root / "dispatch-withdrawals.json")
            if hasattr(service, "attach"):
                service.attach(dispatch)
            else:
                service.dispatch = dispatch
        if (spec is not None and args.engine == "tuned" and len(devices) == 1 and service.agent is None
                and (service.learning is None or not service.learning.eligible)):
            # Idle tuning unloads the worker; learning keeps the serving model loaded (RSI3-LIVE).
            service.idle_task = IdleTuner(service, spec, lambda: MLXWorkerClient(
                spec, execution_variant="current_engine", chat_reuse=args.chat_reuse,
                thinking=not args.no_thinking, cuda_device=devices[0]), cuda_device=devices[0])
        if calibration_minutes is not None:
            from .placement_training import wait_for_calibration
            return wait_for_calibration(service, calibration_minutes)
        server = create_server(service, host=args.host, port=args.port,
                               api_key=os.environ.get(args.api_key_env),
                               tls_cert=args.tls_cert, tls_key=args.tls_key)
        ready = service.health()["ready"]
        print(json.dumps({"service": "ironmule", "host": server.server_address[0],
                          "port": server.server_address[1], "ready": ready}), flush=True)
        if ready and on_ready is not None:
            on_ready(server.server_address[1])
        server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        return 0
    finally:
        signal.signal(signal.SIGTERM, previous_term)
        if server is not None:
            server.server_close()
        elif service is not None:
            service.close()
        elif backend is not None:
            backend.close()
        if lease_entered:
            lease.__exit__(None, None, None)
    return 0


def _runtime_versions() -> dict[str, str | None]:
    """Experience is bound to the software that produced it, not only to the model."""
    from importlib import metadata
    from ironmule_cli import _ironmule_version

    out = {"ironmule": _ironmule_version()}
    for name in ("mlx", "mlx-lm"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _learning_hardware(backend: Any, card: str | None = None) -> dict[str, Any]:
    import hashlib
    from ironmule_devices import learning_scope
    from .readiness import hardware_identity

    hardware = hardware_identity()
    selected = card if card is not None else getattr(backend, "cuda_device", None)
    threads = getattr(backend, "cpu_threads", None)
    worker = (getattr(backend, "ready_payload", None) or {}).get("allocation_sha256")
    if worker:
        assignment = json.dumps([worker, selected, threads]).encode()
        scope = {"local_scope_sha256": hashlib.sha256(assignment).hexdigest()}
    else:
        scope = learning_scope(backend.device, selected, threads)
    return {"chip_name": hardware["chip_name"], "gpu_devices": hardware["gpu_devices"], **scope}


def _blas_binding(backend: Any) -> dict[str, Any]:
    """CPU6: a worker asked to run on the optimised BLAS binds learning and evidence to it (nothing otherwise, so
    every other binding, and its digest, is unchanged)."""
    asked = getattr(backend, "cpu_blas", None)
    return {} if asked is None else {"cpu_blas": asked}


def _live_learning(store: ProductStore, service: Any, spec: ModelSpec, args: Any) -> Any:
    """RSI3-LIVE learner bound to this hardware, model, plan and schedule; see live_learning."""
    from .live_learning import LiveLearning

    backend = service.backend
    payload = backend.ready_payload or {}
    binding = {"hardware": _learning_hardware(backend),
               "device": backend.device, "model": {"id": spec.model_id, "revision": spec.revision},
               "plan": {"execution_variant": backend.execution_variant,
                        "engine_configuration": backend.engine_configuration, "engine": payload.get("engine"),
                        "compute_dtype": backend.compute_dtype, "chat_reuse": backend.chat_reuse,
                        "thinking": backend.thinking, **_blas_binding(backend)},
               "streams_batches": backend.streams_batches, "runtime": _runtime_versions(),
               "worker_sources_sha256": payload.get("sources_sha256")}
    policy = service.policy
    # The scheduler never runs a group wider than the stored policy allows, so neither may an action.
    learning = LiveLearning(store.root, binding, capacity=min(backend.batch_capacity, policy.max_width),
                            reference_width=policy.max_width, reference_gather_ms=policy.gather_ms, join=policy.join,
                            max_pending=service.settings["max_pending"],
                            request_timeout_s=service.settings["request_timeout_s"], mode=args.learning,
                            dreaming=not args.no_dreaming, replay=not args.no_replay)
    print(json.dumps({"learning": learning.summary(), "reason": learning.reason}), flush=True)
    return learning


def _agent_setup(spec: ModelSpec) -> dict[str, Any]:
    """AG4: the agent's own plan and engine for this machine and model (`ironmule.plan_choice`), measured once on
    the device and stored with its evidence; printed, and shown in `/health` as `agent_setup`. It never stops the
    server: whatever fails in the measurement leaves the reference engine on the checkpoint's dtype, with why."""
    from ironmule.autopilot import _probe_out_of_process
    from ironmule.hw import probe
    from ironmule.plan_choice import choose_setup
    from ironmule.tune import resolve_local_model

    try:
        hardware = _probe_out_of_process(probe)
        identity = resolve_local_model(spec.model_id, revision=spec.revision).identity
        setup = choose_setup(spec.model_id, hardware["fingerprint"], identity.identity_sha256,
                             log=lambda line: print(json.dumps({"agent_setup": line}), flush=True))
        if setup.get("engine") not in ("reference", "dense", "route"):
            raise ValueError(f"unknown engine {setup.get('engine')!r}")
    except Exception as exc:  # noqa: BLE001 - the agent's setup is an optimisation; the reference path is not
        setup = {"engine": "reference", "compute_dtype": None, "width": None,
                 "reason": f"the agent's setup failed ({type(exc).__name__}: {exc})"[:300]
                           + "; the reference engine serves on the checkpoint's dtype"}
    print(json.dumps({"agent_setup": {k: setup.get(k) for k in ("engine", "compute_dtype", "cpu_blas", "reason")}}),
          flush=True)
    return setup


def _fallback_setup(setup: dict[str, Any], cause: BaseException | str, compute_dtype: str | None) -> dict[str, Any]:
    """The agent's own choice cannot serve here; the reference engine serves `compute_dtype` (the agent's gated
    numeric plan, or None for the checkpoint's dtype) instead. Printed, and kept in `/health` (`fallback_from`)."""
    why = cause if isinstance(cause, str) else f"{type(cause).__name__}: {cause}"
    reason = (f"the agent chose {setup.get('engine')}, which did not start ({why})"[:300]
              + f"; the reference engine serves on {compute_dtype or 'the checkpoint dtype'}")
    print(json.dumps({"agent_setup": {"fallback": reason}}), flush=True)
    return {**setup, "engine": "reference", "compute_dtype": compute_dtype, "width": None, "reason": reason,
            "fallback_from": setup.get("fallback_from") or setup.get("engine")}


def _agent(store: ProductStore, service: Any, spec: ModelSpec, card: str | None = None) -> Any:
    """AG1: the agent bound to this hardware, model, plan and software; its learning lives in the state directory.
    On several GPUs each card gets its own (`card`, AG2), so their learning and evidence never mix."""
    from .agent import Agent
    from .code_identity import sources_digest

    backend = service.backend
    if getattr(backend, "reuses_slots", False) is True:
        raise InvalidRequest("--agent prices one group at a time; the dense plan's slot reuse is not modelled yet")
    hardware = _learning_hardware(backend, card)
    payload = getattr(backend, "ready_payload", None) or {}
    binding = {"hardware": hardware, "server_sources_sha256": sources_digest(),
               "worker_sources_sha256": payload.get("sources_sha256"),
               "device": backend.device, "model": {"id": spec.model_id, "revision": spec.revision},
               "plan": {"execution_variant": backend.execution_variant,
                        "engine_configuration": backend.engine_configuration, "compute_dtype": backend.compute_dtype,
                        "chat_reuse": backend.chat_reuse, "thinking": backend.thinking, **_blas_binding(backend)},
               "runtime": _runtime_versions()}
    if card is not None and card.isdecimal():
        binding["card"] = card
    policy = service.policy
    capacity = service._batch_capacity()
    # what the agent's evidence was measured against: a changed schedule or capacity starts it fresh
    binding.update(capacity=capacity, schedule={"max_width": policy.max_width, "gather_ms": policy.gather_ms,
                                                "order": policy.order, "source": policy.source})
    from .hardware_profile import device_name, profile

    apple = str(hardware["chip_name"] or "").startswith("Apple")  # Apple's GPU is named by its chip
    name = (device_name(card or getattr(backend, "cuda_device", None)) if backend.device == "gpu" and not apple
            else hardware["chip_name"])
    agent = Agent(store.root / "agent", binding, capacity=capacity, device=backend.device,
                  reference={"width": capacity, "sjf": policy.order == "sjf", "gather_ms": policy.gather_ms},
                  deadline_s=service.settings["request_timeout_s"] or 120.0,
                  hardware=profile(name, spec.weight_bytes or spec.snapshot_path, backend.compute_dtype))
    print(json.dumps({"agent": {k: agent.status()[k] for k in ("serving", "reason", "traffic")}}), flush=True)
    return agent


DEFAULT_MODEL = "mlx-community/gemma-3-4b-it-4bit"  # 3.4 GB, not gated; every IronMule study measured it
CPU_MODEL = "mlx-community/Qwen3-0.6B-4bit"  # the model CPU3 measured; 4B answers far too slowly on a CPU
CPU_REQUEST_TIMEOUT_S = 900


def _cpu_only() -> bool:
    """Prefer a small default model on installations with the MLX CPU backend."""
    import platform
    if sys.platform == "darwin":
        return platform.machine() != "arm64"
    from ironmule_devices import linux_mlx_backend
    return linux_mlx_backend() == "CPU"


def start(argv: list[str]) -> int:
    parser = _parser("start", "Set up a local model and open the browser chat. "
                     "Try ironmule start --gguf MODEL.gguf --placement auto")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--model", help=f"MLX model (default: first registered, else {CPU_MODEL} on CPU "
                        f"or {DEFAULT_MODEL} on GPU)")
    choice.add_argument("--gguf", type=Path, metavar="FILE",
                        help="local GGUF with a chat template, using the installed llama.cpp backend. "
                             "No download or registration.")
    parser.add_argument("--port", type=int, default=8080, help="chat port (default 8080, or 0 for a free port)")
    parser.add_argument("--yes", action="store_true", help="download the MLX model without asking")
    parser.add_argument("--no-browser", action="store_true", help="print the chat address without opening the browser")
    parser.add_argument("--engine", choices=("reference", "tuned", "rust2", "ggml"),
                        help="defaults to ggml with --gguf, otherwise see `ironmule serve --help`")
    parser.add_argument("--chat-reuse", action="store_true", help="see `ironmule serve --help`")
    parser.add_argument("--learning", choices=("off", "active", "paused"), default="off",
                        help="learn how to group chats on one worker. Requires the native learning library. "
                             "Use separately from --agent on and --placement auto.")
    _agent_arguments(parser)
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be from 0 to 65535")
    if args.learning != "off" and (args.agent == "on" or args.placement == "auto"):
        parser.error("--learning decides groups on one worker. Use it without --agent on or --placement auto.")
    if args.gguf is not None:
        if args.engine not in (None, "ggml") or args.chat_reuse:
            parser.error("--gguf uses the ggml engine with its own cache.")
        if not args.gguf.is_file():
            raise InvalidRequest("--gguf must name a local file")
        # A standalone worker detects the tokenizer from the resolved snapshot path.
        if args.gguf.resolve().suffix.lower() != ".gguf":
            raise InvalidRequest("the local file must have a .gguf extension")
    elif args.ggml_dir is not None:
        parser.error("--ggml-dir requires --gguf FILE")
    elif args.placement == "auto" or args.engine == "ggml":
        parser.error("--placement auto and --engine ggml require --gguf FILE")
    store = ProductStore(args.state_dir)
    if args.ggml_dir is not None:
        # GGML and MLX can use different devices. Read the device hint for
        # chat defaults only. serve verifies the full bundle before use.
        from .ggml_install import cpu_chat
        cpu_only = cpu_chat(args.ggml_dir)
    else:
        cpu_only = _cpu_only()
    # A slow CPU needs a longer initial timeout. Set it in the first write only.
    # Another process may already have chosen a server mode, pause or deadline.
    store.setup("desktop", only_if_missing=True, request_timeout_s=CPU_REQUEST_TIMEOUT_S if cpu_only else 120)
    state = ["--state-dir", str(store.root)]
    if args.gguf is not None:
        command = ["--gguf", str(args.gguf.resolve()), "--placement", args.placement]
        if args.learning != "off":
            command.extend(["--learning", args.learning])
        if args.ggml_dir is not None:
            command.extend(["--ggml-dir", str(args.ggml_dir)])
        if cpu_only:
            # Give local files the same CPU chat default as registered models.
            # The template sets the mode. Do not edit the generated answer.
            command.append("--no-thinking")
    else:
        command = _start_mlx(args, store, state, cpu_only)
        if command is None:
            return 1
    if args.agent is not None:  # explicit off overrides --placement auto's worker default
        command.extend(["--agent", args.agent])

    def show_chat(port: int) -> None:
        # Announce the actual bound address, even after long calibration or a request for port zero.
        url = f"http://127.0.0.1:{port}/"
        print(f"Chat ready at {url}  Press Ctrl+C to stop IronMule.", flush=True)
        print(f"Live monitor at {url}live", flush=True)
        if not args.no_browser:
            import webbrowser
            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()

    print(f"Loading {command[1]}...", flush=True)
    if args.gguf is not None:
        print("First-time GGUF checks can take several minutes. Wait for the chat address.",
              file=sys.stderr, flush=True)
    return serve([*command, "--port", str(args.port), *state], on_ready=show_chat)


def _start_mlx(args, store: ProductStore, state: list[str], cpu_only: bool) -> list[str] | None:
    """Resolve the MLX model and any explicitly accepted download or CPU plan."""
    registered = [spec.model_id for spec in store.models()]
    model = args.model or (registered[0] if registered else CPU_MODEL if cpu_only else DEFAULT_MODEL)
    if model not in registered:
        add = [model, *state]
        if not any(row["model_id"] == model and row["status"] == "available" for row in inventory_rows()):
            try:
                answer = "y" if args.yes else input(f"Download {model} from Hugging Face now? [Y/n] ")
            except EOFError:
                answer = "n"
            if answer.strip().lower() not in ("", "y", "yes"):
                print("ironmule: nothing downloaded; answer yes, pass --yes, or pick a cached model with --model",
                      file=sys.stderr)
                return None
            add.append("--download")
        with contextlib.redirect_stdout(io.StringIO()):  # the registry's JSON is noise here
            models("add", add)
    plan = []
    if cpu_only:
        try:
            answer = input("No GPU found, so this runs on the CPU. Expand the 4-bit weights to float32 "
                           "(about 6x faster here; answers can differ slightly)? [Y/n] ")
        except EOFError:
            answer = "n"
        if answer.strip().lower() in ("", "y", "yes"):
            plan = ["--compute-dtype", "dequantize"]
    engine = (["--engine", args.engine] if args.engine else []) + (
        ["--chat-reuse"] if args.chat_reuse else []) + (
        ["--no-thinking"] if cpu_only else []) + (  # CPU5: thinking costs minutes on a CPU
        ["--learning", args.learning] if args.learning != "off" else [])
    return ["--model", model, *engine, *plan]


def optimize(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: ironmule optimize {run|status|history|pause|resume} [options]")
        print("run waits for real host readiness and executes a fixed, bounded calibration; no automatic activation")
        return 0
    action, rest = argv[0], argv[1:]
    if action not in ("run", "status", "history", "pause", "resume"):
        raise InvalidRequest("unknown optimization command")
    parser = _parser(f"optimize {action}", "Local automatic calibration with a verified metadata history.")
    parser.add_argument("--json", action="store_true", help="include the full report (other commands always return JSON)")
    if action == "run":
        parser.add_argument("--model", required=True, help="registered local model id")
        parser.add_argument("--wait-ready", type=float, default=300, help="maximum readiness wait, 0..900 seconds; eligibility thresholds do not change")
        parser.add_argument("--readiness-only", action="store_true", help="verify readiness waiting without loading any model")
    if action == "history":
        parser.add_argument("--limit", type=int, default=100)
        parser.add_argument("--after-seq", type=int, default=0)
        parser.add_argument("--run-id")
    args = parser.parse_args(rest)
    from .calibration import CalibrationJob, history as read_history, status as read_status
    from friday_evidence.events import EventJournalError

    store = ProductStore(args.state_dir)
    try:
        if action == "status":
            _print(read_status(store))
        elif action == "history":
            _print(read_history(store, limit=args.limit, after_seq=args.after_seq, run_id=args.run_id))
        elif action in ("pause", "resume"):
            _print(store.set_optimization_paused(action == "pause"))
        else:
            def progress(event):
                if event["kind"] in ("run_started", "worker_started", "deferred", "run_finished"):
                    print(json.dumps({"event": event["kind"], "run_id": event["run_id"]}), file=sys.stderr, flush=True)

            job = CalibrationJob(store, args.model, max_wait_s=args.wait_ready,
                                 readiness_only=args.readiness_only, on_event=progress)
            previous = signal.getsignal(signal.SIGTERM)

            def stop(_signum, _frame):
                job.cancel.set()
                raise KeyboardInterrupt

            signal.signal(signal.SIGTERM, stop)
            try:
                report = job.run()
            finally:
                signal.signal(signal.SIGTERM, previous)
            result = report if args.json else {key: report.get(key) for key in
                     ("run_id", "status", "model_id", "error_code", "error_type", "error_stage", "error_detail", "evaluation", "activation_allowed")}
            _print(result)
            return 0 if report["status"] in ("measured", "ready") else 3 if report["status"] == "deferred" else 1
    except EventJournalError as exc:
        raise InvalidRequest("optimization history is unavailable or failed integrity checks") from exc
    return 0


def dream_cmd(argv: list[str]) -> int:
    """RSI4: learn the serving policy from this state's request log (see serving_policy)."""
    from dataclasses import asdict

    from ironmule import experience
    from ironmule._experience_store import encode, sha

    from .serving_policy import ServingLog, dream, serving_policy

    parser = _parser("dream", "Learn group width, joining and gather wait from logged traffic (RSI4)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--capacity", type=int, default=8, help="the backend's group capacity to dream within")
    mode.add_argument("--engine-check", type=Path, metavar="DATA",
                      help="locate cold CPU timing misses in all controls and rank the next investigation offline")
    mode.add_argument("--native-profile", type=Path, metavar="DATA",
                      help="rank residual CPU work and test the diagnosis on held-out calls without serving")
    mode.add_argument("--partition-check", type=Path, metavar="DATA",
                      help="isolate a token change across two supplied CPU batch layouts without serving")
    mode.add_argument("--arrival-forecast", type=Path, metavar="PROFILE",
                      help="estimate cold CPU delivery times on the profile's device without running inference")
    parser.add_argument("--wave", help="prompt lengths in tokens, e.g. 55,55+26,26 for a late group")
    parser.add_argument("--lag-ms", type=int, help="availability offset of the late group in milliseconds")
    mode.add_argument("--replay-cpu", type=Path, metavar="DATA",
                      help="evaluate an isolated CPU operator study offline, without changing serving")
    mode.add_argument("--learning-curve", type=Path, metavar="DATA",
                      help="compare two histories and a cold start on an isolated eight-program CPU study")
    mode.add_argument("--ablations", type=Path, metavar="DATA",
                      help="evaluate matched changes, interactions and blinded predictions offline")
    mode.add_argument("--control-risk", type=Path, metavar="DATA",
                      help="compare measured operator timings with both controls, without writing state")
    mode.add_argument("--search-audit", type=Path, metavar="DATA",
                      help="compare structural search policies at identical limits without storing or running kernels")
    parser.add_argument("--resident-pairs", type=int, metavar="N",
                        help="compare fixed Q4 expert weight sets on recorded graphs, without allocating GPU memory")
    parser.add_argument("--search-ms", type=int, metavar="MS",
                        help="limit each offline search to four trials and MS after setup, stopping at first pass")
    mode.add_argument("--expert-replay", type=Path, metavar="DATA",
                      help="replay the verified Q4 compiler interventions and inspect held-out search results offline")
    mode.add_argument("--expert-profile", type=Path, metavar="DATA",
                      help="test Q4 expert tile sharing on recorded counts without running code or changing state")
    parser.add_argument("--sha256", help="expected digest of the complete study")
    parser.add_argument("--through", type=int, help="replay through this many held-out tasks in total")
    parser.add_argument("--previous", help="expected local tip when extending a stored replay")
    parser.add_argument("--dry-run", action="store_true", help="print the choice without storing it")
    args = parser.parse_args(argv)
    if args.resident_pairs is not None:
        from ironmule import expert_residency, trial_book

        incompatible = (args.search_ms, args.through, args.previous, args.wave, args.lag_ms)
        if args.expert_profile is None or args.sha256 is None or any(v is not None for v in incompatible):
            parser.error("--resident-pairs requires --expert-profile, --sha256 and the complete ordered panel")
        try:
            result = expert_residency.report(trial_book.read(args.expert_profile), args.sha256, args.resident_pairs)
        except (ValueError, OSError):
            parser.error("invalid residency capacity, graph panel, partition or digest")
        _print({"stored": False, **result})
        return 0
    if args.search_ms is not None:
        from ironmule import trial_book, trial_horizon

        incompatible = (args.through, args.previous, args.wave, args.lag_ms)
        if args.search_audit is None or args.sha256 is None or any(v is not None for v in incompatible):
            parser.error("--search-ms requires --search-audit, --sha256 and the complete ordered history")
        try:
            result = trial_horizon.report(trial_book.read(args.search_audit), args.sha256, args.search_ms)
        except (ValueError, OSError):
            parser.error("unverified structural history, time allowance or order")
        _print({"input_sha256": args.sha256, "stored": False, **result})
        return 0
    if args.search_audit is not None:
        from ironmule import trial_audit, trial_book

        if args.sha256 is None or any(v is not None for v in (args.through, args.previous, args.wave, args.lag_ms)):
            parser.error("--search-audit needs --sha256 and the complete ordered history")
        try:
            result = trial_audit.report(trial_book.read(args.search_audit), args.sha256)
        except (ValueError, OSError):
            parser.error("unverified structural history, budget or order")
        _print({"input_sha256": args.sha256, "stored": False, **result})
        return 0
    if args.expert_replay is not None:
        from ironmule import expert_study, trial_book

        if args.sha256 is None or any(v is not None for v in (args.through, args.previous, args.wave, args.lag_ms)):
            parser.error("--expert-replay requires --sha256 and both complete structural panels")
        try:
            result = expert_study.report(trial_book.read(args.expert_replay), args.sha256)
        except (ValueError, OSError):
            parser.error("unverified structural study, digest or intervention")
        _print({"input_sha256": args.sha256, "stored": False, **result})
        return 0
    if args.expert_profile is not None:
        from ironmule import expert_profile, trial_book

        if args.sha256 is None or any(v is not None for v in (args.through, args.previous, args.wave, args.lag_ms)):
            parser.error("--expert-profile requires --sha256 and the complete unmodified panel")
        try:
            result = expert_profile.report(trial_book.read(args.expert_profile), args.sha256)
        except (ValueError, OSError):
            parser.error("invalid expert count panel, overlap or digest")
        _print({"input_sha256": args.sha256, "stored": False, **result})
        return 0
    store = ProductStore(args.state_dir)
    if args.arrival_forecast is not None:
        from ironmule import arrival_plan, trial_book

        if args.sha256 is None or args.wave is None or args.previous is not None or args.through is not None:
            parser.error("--arrival-forecast needs --sha256 and --wave without --through or --previous")
        try:
            profile = trial_book.read(args.arrival_forecast)
            report = arrival_plan.report(profile, args.sha256, args.wave, args.lag_ms)
        except (ValueError, OSError):
            parser.error("invalid CPU profile, digest or workload for this cold two-token forecast")
        _print({"input_sha256": args.sha256, "stored": False, **report})
        return 0
    if args.wave is not None or args.lag_ms is not None:
        parser.error("--wave and --lag-ms require --arrival-forecast")
    if args.native_profile is not None:
        from ironmule import native_study, trial_book

        if args.sha256 is None or args.previous is not None or args.through is not None:
            parser.error("--native-profile needs both complete panels and --sha256")
        try:
            result = native_study.report(trial_book.read(args.native_profile), args.sha256)
        except (ValueError, OSError):
            parser.error("invalid CPU profile, digest, delivery order or observer controls")
        _print({"input_sha256": args.sha256, "stored": False, **result})
        return 0
    if args.engine_check is not None:
        from ironmule import engine_deadlines, trial_book

        if args.sha256 is None or args.previous is not None or args.through is not None:
            parser.error("--engine-check needs the complete cold CPU study and --sha256")
        try:
            result = engine_deadlines.report(trial_book.read(args.engine_check), args.sha256)
        except (ValueError, OSError):
            parser.error("invalid CPU transfer study, digest, or incomplete timing controls")
        _print({"input_sha256": args.sha256, "stored": False, **result})
        return 0
    if args.partition_check is not None:
        from ironmule import partition_reduction, trial_book

        if args.sha256 is None or args.previous is not None or args.through is not None:
            parser.error("--partition-check needs the complete contrast and --sha256")
        try:
            result = partition_reduction.report(trial_book.read(args.partition_check), args.sha256)
        except (ValueError, OSError):
            parser.error("invalid CPU partition study, digest, or incomplete counterexperiment")
        _print({"input_sha256": args.sha256, "stored": False, **result})
        return 0
    if args.learning_curve is not None:
        from ironmule import trial_book, trial_curve
        from ironmule.trial_evidence import Study

        if args.sha256 is None or args.previous is not None or args.through is not None:
            parser.error("--learning-curve needs --sha256 and the full study without --through or --previous")
        try:
            study = Study.restore(trial_book.read(args.learning_curve), args.sha256)
            plan = trial_curve.freeze(study.history(), tuple(p.task for p in study.validation))
            report, _ = trial_curve.evaluate(study, plan, sha(encode(plan)))
        except (ValueError, OSError):
            parser.error("invalid learning curve input, digest or experimental design")
        _print({"input_sha256": args.sha256, "stored": False, **report})
        return 0
    if args.ablations is not None:
        from ironmule import trial_book, trial_factorial
        from ironmule.trial_evidence import Study

        if args.sha256 is None or args.previous is not None or args.through is not None:
            parser.error("--ablations needs --sha256 and the full study without --through or --previous")
        try:
            study = Study.restore(trial_book.read(args.ablations), args.sha256)
            plan = trial_factorial.prepare(study)
            report, _ = trial_factorial.evaluate(study, plan, sha(encode(plan)))
        except (ValueError, OSError):
            parser.error("invalid ablation input, digest or experimental design")
        _print({"input_sha256": args.sha256, "stored": False, **report})
        return 0
    if args.control_risk is not None:
        from ironmule import trial_book, trial_risk
        from ironmule.trial_evidence import Study

        if args.sha256 is None or args.previous is not None or args.through is not None:
            parser.error("--control-risk needs --sha256 and the full study without --through or --previous")
        study = Study.restore(trial_book.read(args.control_risk), args.sha256)
        targets = tuple(trial_risk.Target(p.task, p.programs, p.controls) for p in study.validation)
        plan = trial_risk.freeze(study.training, targets, hardware=study.hardware, design=study.design)
        report = trial_risk.assess(trial_risk.losses(plan, study.validation))
        _print({"input_sha256": args.sha256, "source": "offline_cpu_control_replay",
                "forecast_sha256": sha(encode(plan)), "weights": plan["weights"], "observations": report,
                "stored": False, "votes": 0, "activation_allowed": False, "g2": False, "measurement": False})
        return 0
    if args.replay_cpu is not None:
        from ironmule import trial_book

        if args.sha256 is None or (args.previous is not None and args.dry_run):
            parser.error("--replay-cpu requires --sha256, and --previous requires a stored replay")
        memory = None if args.dry_run else experience.Memory(experience.directory(store.root))
        _print(trial_book.evaluate(trial_book.read(args.replay_cpu), args.sha256, memory=memory,
                                   count=args.through, previous=args.previous))
        return 0
    if any(v is not None for v in (args.sha256, args.through, args.previous)):
        parser.error("choose --engine-check, --native-profile, --partition-check, --replay-cpu, --learning-curve, --ablations, --expert-profile or --control-risk for a study")
    records = ServingLog(store.root).read()
    if not 1 <= args.capacity <= 32:
        parser.error("--capacity must be in 1..32")
    policy, evidence = dream(records, serving_policy(store.root), capacity=args.capacity)
    proposal = None
    if not args.dry_run and evidence.get("reason") is None:
        proposal = experience.Memory(experience.directory(store.root)).append(
            "serving.dream.proposal", {"capacity": args.capacity, "trace_sha256": sha(encode(records))},
            {"policy": asdict(policy), "evidence": evidence, "simulation": True, "activation_allowed": False},
        )
    _print({"policy": asdict(policy), "stored": proposal is not None, "proposal_id": proposal,
            "simulation": True, "activation_allowed": False, "evidence": evidence})
    return 0


def dispatch(command: str, argv: list[str]) -> int:
    try:
        if command == "start":
            return start(argv)
        if command == "setup":
            return setup(argv)
        if command == "serve":
            return serve(argv)
        if command == "optimize":
            return optimize(argv)
        if command == "status":
            return status(argv)
        if command == "dream":
            return dream_cmd(argv)
        if command == "models" and argv:
            return models(argv[0], argv[1:])
        raise InvalidRequest("unknown product command")
    except ProductError as exc:
        print(f"ironmule: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError):
        print("ironmule: local service configuration or access failed", file=sys.stderr)
        return 1
