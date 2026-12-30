"""One local lineage of independently remeasured, immutable CUDA workers."""
from __future__ import annotations

import json
import os
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path

from ironmule import (
    arrival_policy,
    burst_probe,
    evolution,
    experience,
    layout_codegen,
    layout_policy,
    load_memory,
    mixed_policy,
    moe_codegen,
    reduce_codegen,
    ttft_feedback,
    ttft_policy,
    wave_policy,
)
from ironmule._experience_store import encode, sha
from ironmule.ggml_engine import file_sha256

from . import (
    champion_store,
    cuda_dream,
    generation_build,
    generation_recovery,
    mmvq_check,
    paired_watch,
    reduction_build,
    reduction_session,
    strategy_probe,
    strategy_search,
    trial_worker,
    watcher_learning,
    wave_watch,
)
from . import (
    dream_performance_generation as performance,
)
from . import generation_history as journal


def binding(args):
    base = cuda_dream._scope(args)
    if path := os.environ.get("IRONMULE_BURST_COUNTERPROBE"):
        with Path(path).open("rb") as stream:
            raw = stream.read(4097)
        if len(raw) > 4096:
            raise ValueError("oversized burst counterprobe")
        seed = json.loads(raw, object_pairs_hook=paired_watch._unique_pairs)
        burst_probe.validate(seed)
        base["runtime"]["burst_counterprobe"] = seed
    elif "IRONMULE_PROFILE_MMQ" in os.environ:
        # The isolated J=8 template replaces the layout search. A fresh
        # parent and its successors retain paired prefill and the full
        # mixed HTTP guards, without advertising unbuilt layout exports.
        if "IRONMULE_LOAD_ADVICE" in os.environ:
            raise ValueError("load maps require the layout protocol")
    else:
        base["runtime"]["mixed_cuda"] = layout_policy.SHORT_CUDA
        base["runtime"]["stream_dispatch"] = arrival_policy.NATIVE_FIRST
        base["runtime"]["prefill_rendezvous"] = wave_watch.PAIR_RENDEZVOUS
        base["runtime"]["dual_dispatch"] = arrival_policy.DUAL
        base["runtime"]["parity_dispatch"] = arrival_policy.PARITY
        advice = None
        raw = os.environ.get("IRONMULE_LOAD_ADVICE")
        if raw is not None:
            if len(raw) > 2048:
                raise ValueError("oversized load advice")
            advice = json.loads(raw, object_pairs_hook=paired_watch._unique_pairs)
            load_memory.validate_compact(advice)
        base["runtime"].update(load_dispatch=wave_policy.LOAD, load_advice=advice)
    prefix = os.environ.get("IRONMULE_STAGGER_PREFIX")
    if prefix is not None:
        if (prefix not in {str(n) for n in wave_policy.PREFIXES}
                or base["runtime"].get("load_advice") is None):
            raise ValueError("unbound observed arrival split")
        base["runtime"].update(stagger_dispatch=wave_policy.STAGGER, stagger_prefix=int(prefix))
    prior = os.environ.get("IRONMULE_STAGGER_FEEDBACK")
    if prior is not None:
        if prefix is None or len(prior) > 512:
            raise ValueError("unbound or oversized stagger feedback")
        observed = json.loads(prior, object_pairs_hook=paired_watch._unique_pairs)
        wave_policy.check_stagger_feedback(observed, int(prefix), base["runtime"]["load_advice"])
        base["runtime"].update(stagger_dispatch=wave_policy.STAGGER_RETRY, stagger_feedback=observed)
    join = os.environ.get("IRONMULE_JOIN_ADVICE")
    if join is not None:
        if prior is None or len(join) > 512:
            raise ValueError("unbound or oversized first decode advice")
        learned = json.loads(join, object_pairs_hook=paired_watch._unique_pairs)
        wave_policy.check_join_advice(learned, int(prefix), observed["source"])
        base["runtime"].update(join_dispatch=wave_policy.JOIN, join_advice=learned)
    partial = os.environ.get("IRONMULE_PARTIAL_ADVICE")
    if partial is not None:
        if prior is None or join is not None or len(partial) > 512:
            raise ValueError("unbound or oversized partial stream advice")
        observed_partial = json.loads(partial, object_pairs_hook=paired_watch._unique_pairs)
        arrival_policy.check_partial_advice(observed_partial, int(prefix), observed["source"])
        base["runtime"].update(partial_dispatch=arrival_policy.PARTIAL, partial_advice=observed_partial)
    tail = os.environ.get("IRONMULE_TAIL_ADVICE")
    if tail is not None:
        if partial is None or len(tail) > 512:
            raise ValueError("unbound or oversized mixed tail advice")
        observed_tail = json.loads(tail, object_pairs_hook=paired_watch._unique_pairs)
        base["runtime"].update(tail_dispatch=wave_policy.TAIL, tail_advice=observed_tail)
    early = os.environ.get("IRONMULE_EARLY_DISPATCH")
    if early is not None:
        if tail is None or early != wave_policy.EARLY:
            raise ValueError("unbound early stream dispatch")
        base["runtime"]["early_dispatch"] = early
    odd = os.environ.get("IRONMULE_ODD_DISPATCH")
    if odd is not None:
        if early is None or odd != wave_policy.ODD:
            raise ValueError("unbound odd triple dispatch")
        base["runtime"].update(odd_dispatch=odd, odd_diagnosis=wave_policy.ODD_DIAGNOSIS)
    if any("IRONMULE_" + name in os.environ for name in (
            "PACKET_ADVICE", "NARROW_ADVICE", "PACKET_DISPATCH", "LATE_PAIR_ADVICE", "LATE_PAIR_DISPATCH",
            "MOE_PACKET", "MOE_LATE_PAIR")):
        raise ValueError("recovery requires a pinned study, not unverified counts")
    base["runtime"]["ttft_feedback"] = ttft_feedback.VERSION
    base["runtime"]["panel_feedback"] = ttft_feedback.PANELS
    base["runtime"]["mixed_policy"] = ttft_policy.MIXED
    base["runtime"]["mixed_lead"] = (mixed_policy.SPLIT if "mixed_cuda" in base["runtime"]
                                      else mixed_policy.DEEP)
    base["runtime"]["wave_policy"] = wave_policy.VERSION
    base["runtime"]["arrival_policy"] = arrival_policy.DRAIN
    base["runtime"]["continuation"] = ttft_policy.CONTINUATION
    base["runtime"]["layout_feedback"] = layout_policy.FEEDBACK
    base["runtime"]["training"] = journal.TRAINING
    base["runtime"][performance.FIELD] = performance.VERSION
    base["runtime"]["build_cache"] = generation_build.CACHE_VERSION
    base["runtime"]["mmvq_oracle"] = mmvq_check.VERSION
    base["runtime"]["trial_proof"] = generation_recovery.VERSION
    if any(getattr(args, key, None) is not None for key in ("prior_study", "prior_sha256", "four_study", "four_sha256")):
        from . import recovery_study
        recovery_study.bind(args, base)
    if tail is not None or "narrow_advice" in base["runtime"] or "packet_dispatch" in base["runtime"]:
        # Validate the complete chain with the same checks used for replay.
        wave_policy.stagger_enabled(base, None)
    adaptive = os.environ.get("IRONMULE_WIDTH8")
    if adaptive is not None:
        from . import width_watch

        if adaptive != width_watch.VERSION or "mixed_cuda" not in base["runtime"]:
            raise ValueError("unknown or unbound adaptive reduction")
        base["runtime"]["width8"] = adaptive
    files = (champion_store, generation_build, journal, generation_recovery, watcher_learning, strategy_probe,
             strategy_search)
    sources = [Path(m.__file__) for m in files] + [Path(__file__), *performance.sources()]
    if ("IRONMULE_PROFILE_PAIR" in os.environ) != ("IRONMULE_PROFILE_MMQ" in os.environ):
        raise ValueError("missing isolated MMQ panel")
    if "IRONMULE_PROFILE_SHORT" in os.environ and "IRONMULE_PROFILE_PAIR" not in os.environ:
        raise ValueError("short-wave trial needs both isolated panels")
    if "IRONMULE_PROFILE_WAKE" in os.environ and "IRONMULE_PROFILE_SHORT" not in os.environ:
        raise ValueError("FIFO wake trial needs the short-wave guard")
    if "IRONMULE_PROFILE_BEFORE" in os.environ and "IRONMULE_PROFILE_SHORT" not in os.environ:
        raise ValueError("pre-send trial needs the short-wave guard")
    if "IRONMULE_PROFILE_PREFIX" in os.environ and "IRONMULE_PROFILE_BEFORE" not in os.environ:
        raise ValueError("prefix trial needs the pre-send guard")
    if {"IRONMULE_PROFILE_LIVE", "IRONMULE_PROFILE_LIVE_STUDY", "IRONMULE_PROFILE_LIVE_TIP"}.intersection(os.environ):
        from . import profile_live_service

        profile_live_service.anchors()
        if ("IRONMULE_PROFILE_PREFIX" not in os.environ or "IRONMULE_PROFILE_FRONT" not in os.environ
                or "IRONMULE_LIVE_PREFLIGHT" in os.environ):
            raise ValueError("live service requires a paired prefix and mixed decode search")
        sources.extend(profile_live_service.sources())
    if (panel := os.environ.get("IRONMULE_PROFILE_MMQ")) is not None:
        from . import profile_trial

        profile_trial.bind(args, base, panel)
        sources.extend(Path(__file__).with_name(k + ".py") for k in (
            "profile_panel", "profile_panel_worker", "profile_trial", "profile_binding", "profile_mmq",
            "profile_watch", "kernel_profile", "profile_fixed", "profile_tails", "profile_repeat", "profile_pair", "profile_pair_panel"))
        if "paired_prefix" in base["runtime"]:
            # Hash the actual loaded build files in place of ten-grid templates.
            overlay = profile_trial.prefix_sources()
            replaced = {p.name for p in overlay}
            sources = [p for p in sources if p.name not in replaced] + overlay
    if "IRONMULE_PROFILE_FRONT" in os.environ:
        from . import profile_front, profile_scalar

        if (os.environ["IRONMULE_PROFILE_FRONT"] != ttft_policy.MIXED_DECODE
                or base["runtime"].get("paired_prefix") != ttft_policy.PREFIX
                or "mixed_decode" in base["runtime"]):
            raise ValueError("mixed decode search requires fresh prefix qualification")
        base["runtime"]["mixed_decode"] = profile_front.nomination()
        if "profile_live" in base["runtime"]:
            base["runtime"]["live_credit"] = ttft_feedback.LIVE_CREDIT
            sources.extend(Path(m.__file__) for m in (ttft_feedback, ttft_feedback.ttft_credit))
        sources.extend(Path(m.__file__) for m in (profile_front, profile_front.profile_overlap,
                                                  profile_scalar, ttft_policy, moe_codegen))
    if adaptive is not None:
        sources.extend(Path(m.__file__) for m in (width_watch, reduction_build, reduce_codegen))
    if "packet_dispatch" in base["runtime"] or "narrow_advice" in base["runtime"]:
        sources.extend(Path(__file__).with_name(k + ".py") for k in (
            "odd_feedback", "early_history", "load_advice", "packet_history", "recovery_study", "tail_history"))
    if "late_pair_dispatch" in base["runtime"] or "late_pair_abstention" in base["runtime"]:
        sources.extend(Path(__file__).with_name(k + ".py") for k in ("late_pair_history", "join_history"))
    if (feedback := os.environ.get("IRONMULE_WIDTH_FEEDBACK")) is not None:
        from . import handoff_probe, handoff_watch, width_feedback

        if len(feedback) > 1024 or adaptive is None:
            raise ValueError("unbound or oversized width feedback")
        evidence = json.loads(feedback, object_pairs_hook=paired_watch._unique_pairs)
        base["runtime"].update(width_search=ttft_policy.WIDTH_SEARCH, cold_handoff=arrival_policy.HANDOFF,
                               width_feedback=evidence)
        width_feedback.validate(base)
        if getattr(args, "action", None) == "learn" and time.time_ns() < evidence["retry_at_ns"]:
            raise ValueError("width study still in cooldown")
        arrival_policy.cold_handoff(base, None)
        sources.extend(Path(m.__file__) for m in (handoff_probe, handoff_watch, width_feedback))
    for name in ("layout_lab.py", "layout_oracle.py", "route_fixture.py", "layout_check.py", "mmq_oracle.cu", "wave_watch.py",
                 "short_oracle.py",
                 "mmvq_oracle.cu", "mmvq_oracle.py", "mmvq_check.py", "arrival_watch.py", "generation_bundle.py",
                 "verify_generations.py", "transfer_advice.py", "managed_worker.py"):
        sources.append(Path(__file__).with_name(name))
    base["runtime"]["generation_code"] = sha(encode({p.name: file_sha256(str(p)) for p in sources}))
    if not base["runtime"]["group_equal_prompts"]:
        raise ValueError("the generation protocol requires paired prefill")
    return base


def _current(args, memory, base, expected):
    if base != binding(args) or champion_store.load(memory, base) != expected:
        raise ValueError("runtime or incumbent changed during trial")


def _evolving(args, base):
    option = getattr(args, "evolve", False)
    if option is None:
        return base["hardware"]["cc"] == "8.6"
    if option and base["hardware"]["cc"] != "8.6":
        raise ValueError("MoE strategy search requires SM86")
    return option


def _progress(h, *, at_ns=None, evolve=None):
    attempted = {tuple(p["shape"]) for p in h.trials}
    if not h.champion:
        attempted.add(reduce_codegen.DEFAULT)
    # A full sweep of reductions leaves MoE/scheduler trials available on
    # SM86. Preserve the status recorded by earlier versions during replay.
    champion = h.champion or {}
    strategies = ("strategy" in champion or (
        evolve is not False and champion.get("hardware", {}).get("cc") == "8.6"
        and champion.get("runtime", {}).get("continuation") == ttft_policy.CONTINUATION))
    if not strategies and attempted.issuperset(reduce_codegen.schedules()):
        return {"state": "exhausted", "blocked": True, "retry_at_ns": None}
    if at_ns is not None:
        return watcher_learning.plateau(h.watch, h.state.active or "origin", now_ns=at_ns)
    return h.progress()


def _status(h, *, at_ns=None):
    return {**asdict(h.state), **performance.status(h), "origin_binary": h.origin,
            "champion_shape": h.champion["shape"] if h.champion else None,
            **({"champion_strategy": h.champion["strategy"]} if h.champion and "strategy" in h.champion else {}),
            "learning": watcher_learning.train(h.watch), "progress": _progress(h, at_ns=at_ns)}


@contextmanager
def _checked(args, memory, base, expected, scope, compact):
    _current(args, memory, base, expected)
    with generation_build.worker(args.state, scope, args.model, args.state / "service",
                                 candidate=compact, timeout=args.timeout) as url:
        before = trial_worker.snapshot(url)
        paired_watch.check_worker(before, scope, "B" if compact else "A", 0)
        deadline = time.monotonic() + 90
        count = 2 if compact else 1
        first = reduction_session.warmup(url, deadline, count)
        after = trial_worker.after_wave(url, count, deadline)
        if compact:
            if after["compact"] <= before["compact"]:
                raise ValueError("inactive generated code")
            widths = journal.canary_widths(scope)
            if journal.prefix_startup(scope):
                journal.check_pair(after, scope)
                waves = [dict(first, initial=before, worker=after)]
                for tasks in reduction_session.prefix_pairs():
                    row = reduction_session.untimed(url, deadline, tasks)
                    count += len(tasks)
                    current = trial_worker.after_wave(url, count, deadline)
                    journal.check_prefix(after, current, row, scope)
                    waves.append(dict(row, worker=current))
                    after = current
                after = dict(after, prefix_canary=waves)
            elif widths:
                # The initial pair establishes measured counter origins. A worker may
                # have run CUDA during qualification before the first HTTP request.
                journal.check_pair(after, scope)
                waves = [dict(first, initial=before, worker=after)]
                for width in widths:
                    row = reduction_session.warmup(url, deadline, width, seed=journal.COLUMN_SEED)
                    count += width
                    current = trial_worker.after_wave(url, count, deadline)
                    journal.check_column(after, current, row, scope)
                    waves.append(dict(row, worker=current))
                    after = current
                after = dict(after, column_canary=waves)
            journal.check_canary(after, scope)
        else:
            paired_watch.check_worker(after, scope, "A", 1)
            if after["compact"] or after["fallback"]:
                raise ValueError("unexpected origin dispatch")
        _current(args, memory, base, expected)
        yield url, after


@contextmanager
def serving(args, memory, base, *, expected=None):
    """Use only the current authenticated winner. Withdraw a broken worker before retrying."""
    while True:
        history = journal.load(memory, base)
        if expected is not None and history.state != expected:
            raise ValueError("parent changed before service")
        if not history.origin:
            raise ValueError("no local generation history")
        scope = history.champion or dict(base, binary=history.origin)
        with ExitStack() as stack:
            try:
                url, snapshot = stack.enter_context(_checked(
                    args, memory, base, history.state, scope, bool(history.champion)))
            except Exception:
                if not history.champion:
                    raise
                _current(args, memory, base, history.state)
                expected = journal.withdraw(memory, base, history, "startup")
                continue
            try:
                yield url, history.state, snapshot
                stack.close()
            except Exception:
                if history.champion:
                    journal.withdraw(memory, base, history, "managed_session")
                raise
            return


def _routes(args, h, memory, base):
    # A winner extended in a later invocation keeps its selected layout unless
    # explicitly given fresh routing evidence. Never consult an imported pointer.
    path = getattr(args, "layout_traces", None)
    if path is not None:
        if not path.is_file() or path.stat().st_size > 8*1024*1024:
            raise ValueError("missing or oversized layout trace file")
        from . import layout_oracle

        routes = json.loads(path.read_bytes(), object_pairs_hook=paired_watch._unique_pairs)
        layout_policy.validate_routes(routes)
        layout_oracle.cases(routes)
        return routes
    if "profile_mmq" in base["runtime"]:
        return None
    proposal = None
    if h.champion and ttft_feedback.enabled(base) and getattr(args, "evolve", None) is not False:
        # Continue a verified search even when the first layout lost to a
        # non-layout parent. A restart must not silently change the protocol.
        for decision in reversed(h.decisions.values()):
            if decision["parent"] != h.state.active or decision["status"] == "withdrawn":
                break
            if decision["status"] == "error":
                continue
            if (decision["status"] == "veto" and "layout" in decision.get("strategy", {})
                    and "feedback" in decision["observation"]):
                proposal = decision["proposal"]
            break
    if proposal is None and "layout" in (h.champion or {}).get("strategy", {}):
        proposal = h.decisions[h.state.active]["proposal"]
    if proposal is not None:
        row = next(r for r in memory.entries(kind=journal.PROPOSAL, scope=base)
                   if r["id"] == proposal and not r["imported"])
        return row["payload"]["screen"]["routes"]
    if (h.champion and ttft_feedback.enabled(base) and base["hardware"].get("cc") == "8.6"
            and getattr(args, "evolve", False) is not False):
        from . import transfer_advice

        if getattr(args, "prior_study", None) is not None:
            from . import recovery_study

            state = h.state
            if (state.generation != 1 or state.event != state.active or not state.active
                    or any("strategy" in trial for trial in h.trials)
                    or champion_store.load(memory, base) != state):
                return None
            labels = recovery_study.routes(args, base, state.active)
            if champion_store.load(memory, base) != state:
                raise ValueError("local parent changed during routing replay")
            return labels
        return transfer_advice.routes(memory, base, h)
    return None


_UNCHECKED = object()


def step(args, memory, base, h, folder, *, checked_routes=_UNCHECKED, check_cache=None):
    """Calibrate, propose and compare to precisely the champion read at entry."""
    _current(args, memory, base, h.state)
    stamp = time.time_ns()
    tree, build = args.bindings / "vendor/llama.cpp", args.build
    log, library = folder / "build.log", build / "bin/libggml-cuda.so"
    print("calibrating", folder.name, "parent", h.state.active, flush=True)
    evolve = _evolving(args, base)
    if "build_cache" in base.get("runtime", {}) and check_cache is None:
        raise ValueError("missing native build guard")
    if any("triple" in t.get("strategy", {}) for t in h.trials):
        args.ttft = True
    args.layout_routes = _routes(args, h, memory, base) if checked_routes is _UNCHECKED else checked_routes
    if args.layout_routes is not None:
        if not evolve:
            raise ValueError("layout trials require strategy evolution")
        args.ttft = True
    if not evolve and h.champion and "strategy" in h.champion:
        raise ValueError("this champion requires strategy evolution")
    guarded = getattr(args, "require_column_map", False)
    if guarded and not (h.champion and h.state.active and args.layout_routes is not None
                        and wave_policy.enabled(h.champion)):
        raise ValueError("column screen requires routing traces and a local wave champion")
    layout_test = None
    if h.champion and args.layout_routes is not None:
        from . import layout_check

        context = ({"champion": h.champion, "history": h.watch}
                   if "layout_feedback" in h.champion.get("runtime", {}) else {})
        if guarded:
            publish = layout_check.prepare(memory, tree, base, h.state.active, args.layout_routes, **context)
        else:
            layout_test = layout_check.require(memory, tree, base, h.state.active, args.layout_routes, **context)
            cuda_dream._write(folder / "layout-test.json", layout_test)
        _current(args, memory, base, h.state)
    # A previous interruption may have left private compiler sources specialized.
    restore = (tree / "ggml/src/ggml-cuda/mmq.cu.ironmule-moe.stock").exists()
    marker = tree / layout_codegen.TARGET.parent / ".ironmule-q4.binding"
    builder = strategy_search.build if evolve or restore or marker.exists() else reduction_build.build
    builder(tree, build, None, args.jobs, log)
    if check_cache is not None:
        check_cache()
    grid = reduction_build.probe(library)
    binary = cuda_dream._binary(build)
    if not h.origin:
        generation_build.freeze(args.state, build, binary)
    cuda_dream._write(folder / "calibration.json", grid)
    screen = strategy_search.search(args, folder, h) if h.champion and evolve else None
    if guarded:
        _current(args, memory, base, h.state)
        skipped = journal.remember_stop(memory, base, h, screen)
        if skipped is not None:
            cuda_dream._write(folder / "screen-only.json", skipped)
            return "screen-only"
        layout_test = publish()
        cuda_dream._write(folder / "layout-test.json", layout_test)
    calibration = memory.append(journal.CALIBRATION, base, {**grid, "at_ns": stamp, "binary": binary})
    proposal, model = journal.propose(memory, base, h, calibration, grid["timings"], args.seed_evidence, screen)
    strategy = model.get("strategy")
    if strategy:
        print("selected", strategy, flush=True)
    cuda_dream._write(folder / "model.json", model)
    shape = model["shape"]
    print("trained", model["training_rows"], "proposal", shape, "floor", model["watcher"]["minimum_gain"], flush=True)
    if shape is None:
        return "exhausted"
    start = time.monotonic()
    evidence = {}
    try:
        options = {"plan": strategy} if strategy else {}
        if strategy and "width8" in base["runtime"]:
            options["width8"] = True
        if strategy and "profile_mmq" in base["runtime"]:
            options["profile"] = True
            if "mixed_decode" in base["runtime"] and moe_codegen.scalar_plan(strategy):
                options["scalar"] = True
        source = builder(tree, build, shape, args.jobs, log, **options)
        if check_cache is not None:
            check_cache()
        checks = reduction_build.probe(library, shape)
        expected = reduce_codegen.generate([shape], default=shape, width8=options.get("width8", False))
        if source != expected or checks["oracle"] != journal.ORACLE:
            raise ValueError("unverified specialization")
        cuda_dream._write(folder / "verification.json", checks)
        (folder / "generated.cu").write_bytes(source)
        evidence["reduction.cu"] = source
        if strategy and "layout" in strategy:
            stock = (tree / "ggml/src/ggml-cuda/mmq.cuh").read_bytes()
            header = layout_codegen.generate(stock, tuple(strategy["layout"]["bits"]),
                                             short_bits=layout_policy.short_bits(strategy["layout"]),
                                             dual=strategy["layout"].get("dual", False))
            journal.check_layout(strategy, h.state.active, header)
            (folder / "layout.cuh").write_bytes(header)
            evidence["layout.cuh"] = header

        def identity():
            return {**binding(args), "generated_sha256": sha(source), "shape": shape,
                    **({"strategy": strategy} if strategy else {}),
                    "binary": cuda_dream._binary(build)}

        scope = identity()
        generation_build.freeze(args.state, build, scope["binary"])
        _current(args, memory, base, h.state)
        cuda_dream._write(folder / "scope.json", scope)
        comparison = {"champion": h.champion, "watch_history": h.watch}
        if layout_test is not None:
            if not strategy or strategy.get("layout") != layout_test["inputs"]["layout"]:
                raise ValueError("strategy differs from device-tested layout")
            comparison["layout_test"] = layout_test
        if mmvq_check.required(scope):
            comparison["mmvq_test"] = mmvq_check.experiment(
                tree, args.state, scope, h.champion, h.origin, device=True)
            # Fail before another model load if the receipt or frozen scope is stale.
            mmvq_check.check_receipt(dict(comparison, scope=scope))
            mmvq_check.bind_original(comparison, h.origin)
            _current(args, memory, base, h.state)
        if h.champion and "mixed_decode" in base["runtime"]:
            from . import profile_front

            profile_front.require_search(scope, h.champion, screen, h.watch)
            comparison["mixed_decode_test"] = mmvq_check.experiment(
                tree, args.state, scope, h.champion, h.origin, device=True)
            profile_front.check_receipt(dict(comparison, scope=scope, screen=screen), h.origin)
            _current(args, memory, base, h.state)
        if strategy and "profile_live" in base["runtime"]:
            from . import profile_live_probe, profile_live_service

            expected = screen["live_preflight"]["binary"]
            frozen = profile_live_service.frozen_screen(generation_build._destination(args.state, expected))
            profile_live_probe.verify(screen["live_preflight"], h.champion, screen, frozen)
            comparison["live_preflight"] = profile_live_probe.run(args, folder, h.champion, screen, plan=strategy)
            profile_live_probe.verify(comparison["live_preflight"], h.champion, screen, scope["binary"], plan=strategy)
            _current(args, memory, base, h.state)
        if strategy:
            assigned = "odd_triple" in strategy or arrival_policy.late_pair_dispatch(scope, strategy)
            context = {"scope": scope} if assigned or "width8" in base["runtime"] or "profile_mmq" in base["runtime"] else {}
            if arrival_policy.cold_handoff(scope, strategy):
                context["comparison"] = comparison
            sample = strategy_search.confirm(args, folder, strategy, screen, **context)
            evolution.check_sample(sample, screen["rows"][0]["sample"])
            comparison.update(screen=screen, confirmation=sample)
        if not h.champion:
            comparison["origin_binary"] = h.origin or binary
        archive = cuda_dream._measure(args, folder, scope, identity, comparison=comparison)
        cuda_dream._write(folder / "archive.json", archive)
        evidence["trial.json"] = encode(archive)
        verdict = reduction_session.watch(archive)
        cuda_dream._write(folder / "verdict.json", verdict)
        if verdict["status"] == "invalid":
            raise ValueError(f"invalid independent evidence: {verdict['reasons']}")
        if "mixed_decode" in base["runtime"]:
            from . import profile_scalar

            profile_scalar.audit(archive)
        canary = None
        if verdict["passed"]:
            with _checked(args, memory, base, h.state, scope, True) as (_, canary):
                cuda_dream._write(folder / "canary.json", canary)
        _current(args, memory, base, h.state)
    except Exception as exc:
        journal.failed(memory, base, h, proposal, shape, time.monotonic() - start, type(exc).__name__, evidence)
        raise
    state = journal.decide(memory, base, h, proposal, archive, source, checks["oracle"],
                           verdict, canary, time.monotonic() - start, layout_header=evidence.get("layout.cuh"),
                           folder=folder, checks=checks)
    print("decision", state.event, verdict["status"], "active", state.active, flush=True)
    return verdict["status"]


def run(args):
    memory = experience.Memory(experience.directory(args.state))
    base = binding(args)
    if args.action in ("learn", "serve", "rollback"):
        recovered = generation_recovery.resume(args.state, memory, base)
        if recovered and args.action == "learn":
            print(json.dumps(recovered), flush=True)
            return 0
        resumed = None if recovered else journal.resume_withdrawal(memory, base)
        if resumed is not None and args.action != "serve":
            # Do not withdraw the parent again or launch a fresh trial on retry.
            print(json.dumps(_status(journal.load(memory, base))), flush=True)
            return 0
    if args.action == "serve":
        from . import managed_worker

        return managed_worker.run(args, memory, base)
    h = journal.load(memory, base)
    if args.action == "rollback":
        journal.withdraw(memory, base, h, "operator")
        h = journal.load(memory, base)
    print(json.dumps(_status(h)), flush=True)
    if args.action != "learn":
        return 0
    for _ in range(args.rounds):
        progress = _progress(h, evolve=_evolving(args, base))
        while progress["blocked"]:
            if not args.continuous or progress["retry_at_ns"] is None:
                print("search paused", progress, flush=True)
                return 0
            remaining = max(0., (progress["retry_at_ns"] - time.time_ns()) / 1e9)
            print("waiting for next probe", remaining, flush=True)
            time.sleep(remaining)
            _current(args, memory, base, h.state)
            h = journal.load(memory, base)
            progress = _progress(h, evolve=_evolving(args, base))
        guarded = getattr(args, "require_column_map", False)
        if guarded and not h.champion:
            raise ValueError("column screen requires an existing champion")
        routes = _routes(args, h, memory, base)
        if h.champion and getattr(args, "prior_study", None) is not None and routes is None:
            raise ValueError("a fresh layout trial needs verified local or compatible routing evidence")
        if guarded and routes is None:
            raise ValueError("missing routes for column screen")
        if h.champion and routes is not None:
            # A negative held-out result is a clean CPU stop. Do not leave an
            # unfinished trial or grant this search any measurement credit.
            try:
                layout_policy.select(routes, h.state.active, champion=h.champion, history=h.watch)
            except layout_policy.LayoutUnavailable as stop:
                _current(args, memory, base, h.state)
                print(json.dumps({"result": "layout-unavailable", "reason": str(stop),
                                  "active": h.state.active, "routing": sha(encode(routes))}), flush=True)
                break
        if guarded:
            stopped = journal.recalled_stop(memory, base, h, routes)
            if stopped is not None:
                _current(args, memory, base, h.state)
                print("replayed local screen stop", stopped["screen_sha256"], flush=True)
                break
        number = str(time.time_ns())
        with generation_build.native_cache(args, memory, base) as check:
            folder = generation_recovery.begin(args.state, memory, base, number, _status(h))
            guard = {"check_cache": check} if check is not None else {}
            status = step(args, memory, base, h, folder, checked_routes=routes, **guard)
        h = journal.load(memory, base)
        if status in ("passed", "veto"):
            generation_recovery.finish(folder, memory, base, h)
        elif status in ("screen-only", "exhausted"):
            cuda_dream._write(folder / "after.json", _status(h))
            generation_recovery._move(folder, args.state / (status + "-" + number))
        else:
            raise ValueError("unexpected generation step")
        print(json.dumps(_status(h)), flush=True)
        if status == "screen-only":
            print("stopped after screen, champion unchanged", flush=True)
            break
        if status == "exhausted":
            break
    return 0
