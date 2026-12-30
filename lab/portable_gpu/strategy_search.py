"""Build and screen isolated MoE strategies against a fixed reduction champion."""
from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

from ironmule import (
    arrival_policy,
    layout_codegen,
    layout_policy,
    mixed_policy,
    moe_codegen,
    wave_policy,
)

from . import generation_build, reduction_build, trial_worker


def build(tree, build, shape, jobs, log, plan=None, *, screen_layout=None, width8=False, profile=False, scalar=False):
    """Protect both private edits with one checkout lock, including the compiler lifetime."""
    if type(scalar) is not bool or scalar and (not profile or not moe_codegen.scalar_plan(plan)):
        raise ValueError("unassigned scalar MMVQ image")
    if width8 and not plan:
        raise ValueError("width8 cannot alter parent and calibration builds")
    descriptor = plan.get("layout") if isinstance(plan, dict) else screen_layout
    if screen_layout is not None and plan != "screen":
        raise ValueError("layout override only allowed for a screen build")
    if descriptor is not None:
        layout_policy.validate(descriptor)
    fd = os.open(tree, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ExitStack() as stack:
            if profile or "IRONMULE_PROFILE_MMQ" in os.environ:
                from . import profile_binding

                if "IRONMULE_PROFILE_LIVE" in os.environ:
                    from . import profile_live_service

                    profile_live_service.anchors()
                    profile_binding = profile_live_service.editor()
                profile_binding.recover(tree)
            if profile:
                if (descriptor is not None or width8 or not plan or
                        (plan != "screen" and (plan.get("tile") != 0 or plan.get("triple") != 0))):
                    raise ValueError("conflicting profiled strategy")
                layout_codegen.recover(tree)
                stack.enter_context(profile_binding.specialize(tree))
            elif descriptor is not None:
                from .layout_lab import _headers

                digest = stack.enter_context(layout_codegen.specialize(
                    tree, _headers(tree), tuple(descriptor["bits"]), short_bits=layout_policy.short_bits(descriptor),
                    dual=descriptor.get("dual", False)))
                if digest != descriptor["sha256"]:
                    raise ValueError("unexpected candidate header")
            elif (Path(tree) / layout_codegen.TARGET).parent.is_dir():
                layout_codegen.recover(tree)
            stack.callback(moe_codegen.patch, tree, None)
            moe_codegen.patch(tree, plan, **({"scalar": True} if scalar else {}))
            options = {"width8": True} if width8 else {}
            source = reduction_build.build(tree, build, shape, jobs, log, **options)
            if scalar:
                options["scalar"] = True
            generation_build.strategy_exports(build, moe_codegen._plan(plan), descriptor, **options)
            if profile or "IRONMULE_PROFILE_MMQ" in os.environ:
                profile_binding.verify_exports(build, profile)
            return source
    finally:
        os.close(fd)


def _probe(args, folder, plan, label, *, frozen=None, mixed=None, lead_protocol=None, stagger=None, scope=None,
           profile_role=None, paired_prefix=None, mixed_decode=False, preflight=False):
    env = trial_worker._environment(True)
    live = os.environ.get("IRONMULE_PROFILE_LIVE")
    if live is not None or preflight:
        from ironmule._experience_store import DIGEST

        if (not DIGEST.fullmatch(live or "") or paired_prefix is None or frozen is None
                or profile_role not in ("control", "candidate")):
            raise ValueError("unassigned live profile probe")
        env["IRONMULE_PROFILE_LIVE"] = live
        if preflight:
            env["IRONMULE_LIVE_PREFLIGHT"] = live
    if paired_prefix is not None:
        from . import profile_trial

        if (frozen is None or profile_role not in ("control", "candidate") or paired_prefix != profile_trial.PREFIX
                or env.get("IRONMULE_PROFILE_SHORT") != profile_trial.SHORT_WAVE
                or plan.get("burst") != int(profile_role == "candidate")):
            raise ValueError("unbound prefix probe")
        env["IRONMULE_PROFILE_PREFIX"] = paired_prefix
    checks = {}
    if mixed_decode:
        if paired_prefix is None or (label == "confirmation" and profile_role != "candidate"):
            raise ValueError("unbound mixed decode probe")
        # A screen contains all routes. The confirmation must instead be
        # linked against the chosen specialization. Neither is a G1 control.
        checks["mixed_plan"] = (plan if label in ("confirmation", "live-specialist-candidate") else
                                None if profile_role == "control" else "screen")
    env['IRONMULE_GGML_BINDINGS'] = str(args.bindings)
    directory = Path(args.build) / "bin"
    if frozen is not None:
        destination = generation_build._destination(args.state, frozen)
        directory = generation_build._verified(destination, frozen, **checks)
        if profile_role is not None:
            if "layout" in plan or profile_role not in ("control", "candidate"):
                raise ValueError("bad profile probe role")
            env["IRONMULE_J8_PROBE"] = profile_role + "/" + frozen["libggml-cuda.so"]
        else:
            env["IRONMULE_MOE_TRACE"] = "1"
        if "layout" in plan:
            env["IRONMULE_MOE_HEADER"] = plan["layout"]["sha256"]
            if "short_bits" in plan["layout"]:
                env["IRONMULE_MOE_SHORT_BITS"] = json.dumps(plan["layout"]["short_bits"])
    env['LLAMA_CPP_LIB_PATH'] = str(directory)
    # Do not let a caller's competing loader paths select a different build.
    env.pop('LD_PRELOAD', None)
    env.pop('GGML_BACKEND_PATH', None)
    env['LD_LIBRARY_PATH'] = str(directory)
    if frozen is None and os.environ.get("LD_LIBRARY_PATH"):
        env["LD_LIBRARY_PATH"] += ":" + os.environ["LD_LIBRARY_PATH"]
    for key in ('tile', 'stripe', 'rows', 'packed', 'ordered'):
        env['IRONMULE_MOE_' + key.upper()] = str(plan.get(key, 2 if key == 'rows' else 0))
    if mixed is not None:
        env['IRONMULE_MOE_MIXED'] = mixed
    if lead_protocol is not None:
        env['IRONMULE_MOE_LEAD_PROTOCOL'] = lead_protocol
    for key in ('triple', 'burst', 'gather', 'short', 'lead'):
        if key in plan:
            env['IRONMULE_MOE_' + key.upper()] = str(plan[key])
    if stagger is not None:
        if type(stagger) is not int or stagger not in wave_policy.PREFIXES:
            raise ValueError("invalid observed arrival split")
        env["IRONMULE_MOE_STAGGER"] = str(stagger)
    if "cohort" in plan:
        if stagger != plan["cohort"]:
            raise ValueError("unbound cohort probe")
        env["IRONMULE_MOE_COHORT"] = str(stagger)
    if plan.get("bins") == 1:
        env["IRONMULE_MOE_BINS"] = wave_policy.BINS
    if "join" in plan:
        if stagger is None or type(plan["join"]) is not int or plan["join"] != 1:
            raise ValueError("unbound first decode probe")
        env["IRONMULE_MOE_JOIN"] = "1"
    if "odd_triple" in plan:
        if (scope is None or frozen is None or not wave_policy.odd_enabled(scope, plan)
                or stagger is None or stagger != scope["runtime"].get("stagger_prefix")
                or mixed != mixed_policy.VERSION):
            raise ValueError("unbound odd triple probe")
        moe_codegen._plan(plan)
        env["IRONMULE_MOE_ODD"] = "1"
    handoff = scope is not None and arrival_policy.cold_handoff(scope, plan)
    if handoff:
        if (label != "confirmation" or frozen is None or frozen != scope.get("binary")
                or scope.get("strategy") != plan or stagger != 7
                or mixed != mixed_policy.VERSION or lead_protocol != mixed_policy.SPLIT):
            raise ValueError("unbound handoff confirmation")
        moe_codegen._plan(plan)
        env["IRONMULE_MOE_HANDOFF"] = arrival_policy.HANDOFF
    if scope is not None and arrival_policy.late_pair_dispatch(scope, plan):
        if (label != "confirmation" or frozen is None or frozen != scope.get("binary")
                or scope.get("strategy") != plan or not stagger or stagger != scope["runtime"]["stagger_prefix"]
                or mixed != mixed_policy.VERSION or lead_protocol != mixed_policy.SPLIT):
            raise ValueError("unbound late pair probe")
        moe_codegen._plan(plan)
        env["IRONMULE_MOE_LATE_PAIR"] = wave_policy.LATE_PAIR
    if "stripe_map" in plan:
        from ironmule.wave_policy import COLUMNS

        env["IRONMULE_MOE_STRIPE_MAP"] = json.dumps(plan["stripe_map"])
        for width, value in zip(COLUMNS, plan["stripe_map"], strict=True):
            env["IRONMULE_MOE_STRIPE_" + str(width)] = str(value)
    env['GGML_CUDA_GRAPH_OPT'] = str(plan.get('graph', 0))
    timeout = min(float(args.timeout), 120.)
    if not 0 < timeout <= 120:
        raise ValueError('invalid probe timeout')
    log = Path(folder) / f'{label}.stderr.log'
    with log.open('wb') as err:
        proc = subprocess.Popen([sys.executable, '-m', 'lab.portable_gpu.strategy_probe', str(args.model)],
                                env=env, stdout=subprocess.PIPE, stderr=err, start_new_session=True)
        try:
            out, _ = proc.communicate(timeout=timeout)
            if proc.returncode:
                raise RuntimeError(f'probe exited with status {proc.returncode}; see {log.name}')
            value = json.loads(out)
            if not isinstance(value, dict):
                raise TypeError('probe did not return an object')
            if frozen is not None:
                generation_build._verified(destination, frozen)
                if handoff and set(value) != {"sample", "handoff"}:
                    raise ValueError("missing handoff confirmation")
                if profile_role is None:
                    layout_policy.execution(value["sample"] if handoff else value, plan, frozen)
            return value
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if proc.poll() is None:
                proc.wait()


def _write(path, value):
    Path(path).write_text(json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + '\n')


def search(args, folder, h):
    from ironmule import evolution

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tree = Path(args.bindings) / 'vendor' / 'llama.cpp'
    from . import cuda_dream

    routes = getattr(args, "layout_routes", None)
    layout = None
    if routes is not None:
        layout = layout_policy.select(routes, h.state.active, champion=h.champion, history=getattr(h, "watch", None))
    opts = {"screen_layout": layout} if layout else {}
    profile = "profile_mmq" in h.champion.get("runtime", {})
    mixed_decode = "mixed_decode" in h.champion.get("runtime", {})
    if mixed_decode and not profile:
        raise ValueError("unbound mixed decode screen")
    if profile:
        if layout or not getattr(args, "ttft", False):
            raise ValueError("profile trial requires an isolated TTFT screen")
        opts["profile"] = True
    if "width8" in h.champion.get("runtime", {}):
        if not layout:
            raise ValueError("width8 requires an isolated layout screen and frozen G1")
        opts["width8"] = True
    build(tree, args.build, h.champion['shape'], args.jobs, folder / 'screen-build.log', plan='screen', **opts)
    if getattr(args, "ttft", False) or layout:
        from ironmule import ttft_feedback, ttft_policy

        history = {"active": h.state.active, "history": h.watch} if ttft_feedback.enabled(h.champion) else {}

        if layout:
            binary = cuda_dream._binary(args.build)
            generation_build.freeze(args.state, args.build, binary)
            screen = ttft_policy.start(h.champion, h.trials, protocol=layout_policy.PROTOCOL, routes=routes,
                                       parent=h.state.active, screen_binary=binary, **history)
        else:
            if profile:
                binary = cuda_dream._binary(args.build)
                generation_build.freeze(args.state, args.build, binary)
            screen = ttft_policy.start(h.champion, h.trials, protocol=ttft_policy.POOLED, **history)
    else:
        screen = evolution.start(h.champion, h.trials)
    if "profile_live" in h.champion.get("runtime", {}):
        from . import profile_live_probe

        screen["live_preflight"] = profile_live_probe.run(args, folder, h.champion, screen)
        profile_live_probe.verify(screen["live_preflight"], h.champion, screen, binary)
        _write(folder / "screen.json", screen)
    while (plan := evolution.next_plan(screen)) is not None:
        index = len(screen['rows'])
        print(f'screening strategy {index}: {plan}', flush=True)
        try:
            opts = {}
            if layout:
                # The first and last controls use the already frozen incumbent.
                opts["frozen"] = h.champion["binary"] if plan == screen["baseline"] else binary
                if "mixed" in screen.get("wave", {}):
                    opts["mixed"] = screen["wave"]["mixed"]
                    if "stagger" in screen["wave"]:
                        opts["stagger"] = screen["wave"]["stagger"]
                    if "lead" in screen["wave"]:
                        opts["lead_protocol"] = screen["wave"]["lead"]
            if profile:
                baseline = plan == screen["baseline"]
                opts["frozen"] = h.champion["binary"] if baseline else binary
                opts["profile_role"] = "control" if baseline else "candidate"
                if "paired_prefix" in screen:
                    opts["paired_prefix"] = screen["paired_prefix"]
                if mixed_decode:
                    opts["mixed_decode"] = True
            if "odd_triple" in plan:
                opts["scope"] = h.champion
            row = {'plan': plan, 'sample': _probe(args, folder, plan, f'screen-{index}', **opts)}
            if 'triple' in plan:
                ttft_policy.check_dispatch(row['sample'], plan)
        except (TypeError, ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            print(f'strategy {index} failed: {type(exc).__name__}; see screen-{index}.stderr.log', flush=True)
            row = {'plan': plan, 'error': type(exc).__name__}
        screen['rows'].append(row)
        _write(folder / 'screen.json', screen)
        # These two geometries and any finalist repeats are mandatory
        # in profile_front.require_search. Preserve the failed row, then
        # stop before another model load or a redundant specialized build.
        if mixed_decode and moe_codegen.scalar_plan(plan) and not ttft_policy._matching(row, screen["rows"][0]["sample"]):
            raise RuntimeError(f'aborted mixed screen after invalid required probe {index}')
        if 'error' in row:
            if not index:
                raise RuntimeError('failed held-out reference probe')
            if layout:
                # Later proposals share these same frozen libraries. A broken
                # binding or missing dispatch invalidates the whole experiment.
                raise RuntimeError(f'aborted layout screen after failed probe {index}')
    _write(folder / 'screen.json', screen)
    return screen


def confirm(args, folder, plan, screen, *, scope=None, comparison=None):
    opts = {}
    if 'layout' in plan:
        from . import cuda_dream

        opts["frozen"] = cuda_dream._binary(args.build)
        if "mixed" in screen.get("wave", {}):
            opts["mixed"] = screen["wave"]["mixed"]
            if "stagger" in screen["wave"]:
                opts["stagger"] = screen["wave"]["stagger"]
            if "lead" in screen["wave"]:
                opts["lead_protocol"] = screen["wave"]["lead"]
        if opts["frozen"]["libggml-cuda.so"] == screen["screen_binary"]["libggml-cuda.so"]:
            raise ValueError("specialized build still uses the screen image")
    late = scope is not None and arrival_policy.late_pair_dispatch(scope, plan)
    if ("late_pair_advice" in screen.get("wave", {}) and plan.get("burst") and not plan.get("gather")
            and not plan.get("ordered") and not late):
        raise ValueError("late pair confirmation requires frozen scope")
    if late and screen.get("wave", {}).get("late_pair_advice") != scope["runtime"]["late_pair_advice"]:
        raise ValueError("late pair advice differs from screen")
    adaptive = scope is not None and "width8" in scope["runtime"]
    if scope is not None and "profile_mmq" in scope["runtime"]:
        if scope.get("strategy") != plan or "layout" in plan:
            raise ValueError("stale profile confirmation")
        opts.update(frozen=scope["binary"], profile_role="candidate")
        if "paired_prefix" in scope["runtime"]:
            opts["paired_prefix"] = scope["runtime"]["paired_prefix"]
        if "mixed_decode" in scope["runtime"]:
            from ironmule import ttft_policy

            if ttft_policy.winner(screen) != plan:
                raise ValueError("mixed confirmation differs from selected strategy")
            opts["mixed_decode"] = True
    if "odd_triple" in plan or late or adaptive:
        if (scope is None or scope.get("binary") != opts.get("frozen")
                or scope.get("strategy") != plan):
            raise ValueError("confirmation differs from frozen scope")
        options = {"width8": True} if adaptive else {}
        generation_build.strategy_exports(args.build, moe_codegen._plan(plan), plan["layout"], **options)
        opts["scope"] = scope
    handoff = scope is not None and arrival_policy.cold_handoff(scope, plan)
    if handoff != (comparison is not None):
        raise ValueError("handoff requires a separate frozen comparison")
    sample = _probe(args, folder, plan, 'confirmation', **opts)
    if handoff:
        from . import handoff_probe

        handoff_probe.verify(sample["handoff"], sample["sample"])
        comparison["handoff"] = sample["handoff"]
        sample = sample["sample"]
    if 'triple' in plan:
        from ironmule import ttft_policy
        ttft_policy.check_dispatch(sample, plan)
        ttft_policy.check_late_pair(sample, required=late)
    if "stagger" in screen.get("wave", {}):
        ttft_policy.check_sample(sample, screen["rows"][0]["sample"])
        if not ttft_policy.stagger_active(plan, sample):
            raise ValueError("inactive staggered admission in frozen image")
    if sample['digest'] != screen['rows'][0]['sample']['digest']:
        raise ValueError('specialized strategy output differs from screen reference')
    _write(Path(folder) / 'confirmation.json', sample)
    return sample
