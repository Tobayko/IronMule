"""Reconstruct trusted CUDA trials from the active journal branch, including vetoes."""
from __future__ import annotations

import hmac
import json
import math
import time
from dataclasses import asdict, dataclass
from statistics import fmean

from ironmule import (
    arrival_policy,
    dream,
    evolution,
    experience,
    layout_policy,
    reduce_codegen,
    reduction_policy,
    ttft_feedback,
    wave_policy,
)
from ironmule._experience_store import encode, key_bytes, sha

from . import (
    arrival_watch,
    champion_store,
    mmvq_check,
    paired_35b,
    paired_watch,
    profile_watch,
    reduction_session,
    watcher_learning,
    wave_watch,
)
from . import (
    dream_performance_generation as performance,
)

CALIBRATION = "cuda.generation.calibration"
PROPOSAL = "cuda.generation.proposal"
TRAINING = "local-reduction-v1"
ORACLE = {"matched": 40, "fallback_batches": 3}
STOP = "cuda.column.screen.stop"
COLUMN_SEED = 24  # disjoint from the initial pair and the timed benchmark


@dataclass
class History:
    state: champion_store.State
    champion: dict | None
    origin: dict | None
    watch: list
    trials: list
    decisions: dict
    grids: dict

    def progress(self):
        return watcher_learning.plateau(self.watch, self.state.active or "origin", now_ns=time.time_ns())


def _branch(rows, state):
    cursor = state.event
    reverse = []
    while cursor:
        row = rows[cursor]
        if row["kind"] != champion_store.DECISION:
            raise ValueError("unexpected generation event")
        reverse.append(row)
        cursor = row["payload"]["previous"]
        if cursor and cursor not in row["dependencies"]:
            raise ValueError("missing generation link")
    if len(reverse) != state.revision:
        raise ValueError("generation revision mismatch")
    return reversed(reverse)


def _specialized(base, shape, binary, strategy=None):
    if strategy is not None:
        evolution.validate(strategy)
        base = dict(base, strategy=strategy)
    code = reduce_codegen.for_trial(base, shape)
    return {**base, "shape": shape, "generated_sha256": sha(code), "binary": binary}


def check_layout(strategy, parent, header):
    """Bind a generated header to the actual journal parent, even after a restart."""
    layout_policy.bind(strategy, parent)
    if strategy and "layout" in strategy:
        if not isinstance(header, bytes) or sha(header) != strategy["layout"]["sha256"]:
            raise ValueError("invalid layout header artifact")
    elif header is not None:
        raise ValueError("unexpected layout header artifact")


def verify_layout(memory, key, payload, base, archive):
    strategy = payload.get("strategy")
    if strategy and "layout" in strategy:
        from . import layout_check

        check_layout(strategy, payload["parent"], memory.read_artifact(key, "layout.cuh"))
        row = next(r for r in memory.entries(scope=base) if r["id"] == key)
        if archive["layout_test"]["event"] not in row["dependencies"]:
            raise ValueError("missing isolated test dependency")
        layout_check.verify(memory, base, archive, local=not row["imported"])


def _effect(verdict):
    """Only the less favorable throughput effect of the two HTTP orders enters Dream."""
    rows = [r["performance"]["aggregate"]["output_tps"] for r in verdict["rounds"]]
    return max(math.log(r["stronger_control"] / r["candidate"]) for r in rows)


def _check_decode(archive, origin):
    runtime = archive["scope"].get("runtime")
    if "mixed_decode_test" in archive or isinstance(runtime, dict) and "mixed_decode" in runtime:
        from . import profile_front

        profile_front.verify(archive, origin)


def _verify(memory, key, payload, base, parent, origin, observations):
    from . import generation_recovery

    generation_recovery.validate(base, payload)
    archive = json.loads(memory.read_artifact(key, "trial.json"))
    verify_layout(memory, key, payload, base, archive)
    mmvq_check.bind_original(archive, origin)
    _check_decode(archive, origin)
    scope = archive["scope"]
    source = memory.read_artifact(key, "reduction.cu")
    if (encode(scope) != encode(_specialized(base, payload["shape"], scope["binary"], payload.get("strategy")))
            or sha(source) != scope["generated_sha256"] or encode(payload["oracle"]) != encode(ORACLE)
            or encode(archive["champion"]) != encode(parent) or archive.get("origin_binary") != (None if parent else origin)
            or encode(archive["watch_history"]) != encode(observations)):
        raise ValueError("trial does not follow verified generation history")
    if "strategy" in payload or performance.enabled(base):
        proposal = next(r["payload"] for r in memory.entries(kind=PROPOSAL, scope=base)
                        if r["id"] == payload["proposal"])
    if "strategy" in payload:
        ttft_feedback.bind(archive["screen"], payload["parent"])
        if encode(proposal["screen"]) != encode(archive["screen"]):
            raise ValueError("unbound selection evidence")
    verdict = reduction_session.watch(archive)
    if (sha(encode(verdict)) != payload["verdict_sha256"] or verdict["status"] != payload["status"]
            or verdict["passed"] is not payload["passed"] or encode(verdict["observation"]) != encode(payload["observation"])):
        raise ValueError("generation replay changed")
    if performance.enabled(base):
        fields = performance.result(base, proposal, archive, verdict, payload["seconds"])
        performance.check_result(payload, fields)
    else:
        performance.check_result(payload, {})
    if encode({k: payload[k] for k in ("timing_credit",) if k in payload}) != encode(timing_credit(base, archive)):
        raise ValueError("mixed timing evidence changed")
    if verdict["passed"]:
        effect = _effect(verdict)
        if (type(payload.get("log_ratio")) is not float
                or not math.isclose(payload["log_ratio"], effect, rel_tol=0., abs_tol=2 * math.ulp(effect))):
            raise ValueError("unverified Dream effect")
        check_canary(payload["canary"], scope)
    elif "log_ratio" in payload:
        raise ValueError("unexpected Dream effect on a veto")
    return scope


def timing_credit(base, archive):
    """Auxiliary evidence only. Called after the independent Watcher replay."""
    runtime = base.get("runtime", {})
    if "live_credit" not in runtime or "strategy" not in archive["scope"]:
        return {}
    if (runtime["live_credit"] != ttft_feedback.LIVE_CREDIT or "profile_live" not in runtime
            or archive["scope"]["runtime"] != runtime):
        raise ValueError("unbound mixed timing protocol")
    return {"timing_credit": ttft_feedback.ttft_credit.timing(archive)}


def load(memory, base):
    """Ignore imported observations, uncommitted writes and unrelated workloads."""
    memory.verify()
    return _replay(memory, base, champion_store.load(memory, base))


def _replay(memory, base, state):
    local = {r["id"]: r for r in memory.entries(scope=base) if not r["imported"]}
    return _replay_records(memory, base, state, local)


def _replay_records(memory, base, state, local):
    """Reconstruct one source in isolation. Only load() establishes local authority."""
    champion = active = origin = None
    watch, trials, decisions, grids, winners = [], {}, {}, {}, {}
    for row in _branch(local, state):
        key, p = row["id"], row["payload"]
        status = p["status"]
        if p["parent"] != active:
            raise ValueError("generation skipped its predecessor")
        observation = {"shape": p["shape"], "champion": active or "origin", "at_ns": p["at_ns"],
                       "status": "revoked" if status == "withdrawn" else status}
        if status == "withdrawn":
            trials[active] = dict(trials[active], passed=False, status="withdrawn")
            active = p["active"]
            champion = winners.get(active)
        else:
            proposal = local[p["proposal"]]
            calibration = local[proposal["payload"]["calibration"]]
            if (proposal["kind"] != PROPOSAL or calibration["kind"] != CALIBRATION
                    or p["proposal"] not in row["dependencies"]
                    or calibration["id"] not in proposal["dependencies"]
                    or encode(proposal["payload"]["shape"]) != encode(p["shape"])
                    or proposal["payload"]["parent"] != active
                    or encode(proposal["payload"].get("strategy")) != encode(p.get("strategy"))):
                raise ValueError("unbound generation proposal")
            if "strategy" in p:
                evolution.validate(p["strategy"])
                layout_policy.bind(p["strategy"], active)
                screen = proposal["payload"]["screen"]
                if (not champion or champion["shape"] != p["shape"]
                        or screen["tried"] != evolution.tried(trials.values())):
                    raise ValueError("unverified strategy history")
                observation["strategy"] = sha(encode(p["strategy"]))
            check_training(base, proposal, calibration, grids, trials.values(), champion, watch)
            if status == "error":
                fields = performance.technical(base, proposal["payload"], p["reason"])
                performance.check_result(p, fields)
            grids[calibration["id"]] = calibration["payload"]["timings"]
            origin = origin or calibration["payload"]["binary"]
            trials[key] = p
            if status in ("passed", "veto"):
                scope = _verify(memory, key, p, base, champion, origin, watch)
                observation.update(p["observation"])
                if status == "passed":
                    active = key
                    champion = winners[key] = scope
        if ttft_feedback.enabled(base):
            observation["active"] = active
        watch.append(observation)
        decisions[key] = p
    if state.active != active or (state.active is not None and champion is None):
        raise ValueError("champion does not match replayed branch")
    watcher_learning.train(watch)
    return History(state, champion, origin, watch, list(trials.values()), decisions, grids)


def advise(path):
    """A portable historical pass can nominate one shape. It conveys no authority."""
    return _advice(path.read_bytes())


def _advice(raw):
    archive = json.loads(raw)
    verdict = reduction_session.watch(archive)
    scope = archive["scope"]
    if not verdict["passed"] or scope["runtime"]["group_equal_prompts"] is not True:
        raise ValueError("seed must be a successful paired prefill trial")
    shape = scope["shape"]
    if sha(reduce_codegen.generate([shape], default=shape)) != scope["generated_sha256"]:
        raise ValueError("unrecognized historical reduction")
    return {"shape": shape, "archive_sha256": sha(raw)}


def _prior_winner(memory, base, predictions=None):
    """Only the new local calibration and individually regraded winners may seed the search."""
    from . import transfer_advice

    return transfer_advice.winner(memory, base, predictions)


def nomination(history, screen):
    """Replay the screen before spending a trial or publishing its calibration."""
    champion = history.champion
    if not champion or screen["tried"] != evolution.tried(history.trials):
        raise ValueError("screen does not follow champion history")
    strategy = evolution.winner(screen)
    if strategy is None:
        raise ValueError("no eligible strategy in the completed screen")
    layout_policy.bind(strategy, history.state.active)
    ttft_feedback.bind(screen, history.state.active)
    evolution.validate_screen(screen, strategy, champion, history=history.watch)
    if "profile_live" in champion["runtime"]:
        from . import profile_live_probe

        receipt = screen["live_preflight"]
        profile_live_probe.verify(receipt, champion, screen, receipt["binary"])
    return strategy


def column_screen(history, screen):
    """An optional spending constraint. Never promote a runner-up to meet it."""
    selected = nomination(history, screen)
    mapping = selected.get("stripe_map")
    if mapping is not None and len(set(mapping)) > 1:
        return None
    return {"reason": "no_mixed_column_winner", "parent": history.state.active,
            "screen_sha256": sha(encode(screen)), "selected": selected,
            "serving_authorized": False}


def _screen_scope(base, history, layout):
    # The probe executes the generated header. Relabelling routing samples
    # without changing that header does not justify another identical search.
    return {"binding": base, "event": history.state.event, "active": history.state.active,
            "layout_sha256": layout["sha256"]}


def _screen_mac(memory, scope, digest):
    return hmac.digest(key_bytes(memory.root), encode([STOP, scope, digest]), "sha256").hex()


def remember_stop(memory, base, history, screen):
    """Keep diagnostic samples separate from the portable qualification chain."""
    marker = column_screen(history, screen)
    if marker is not None:
        scope = _screen_scope(base, history, screen["layout"])
        cache = experience.Memory(memory.root / "column-screens")
        payload = {"mac": _screen_mac(memory, scope, marker["screen_sha256"])}
        cache.append(STOP, scope, payload, artifacts={"screen.json": encode(screen)})
    return marker


def recalled_stop(memory, base, history, routes):
    """A local, replayable stop can prevent duplicate work. It cannot select a plan."""
    layout = layout_policy.select(routes, history.state.active, champion=history.champion, history=history.watch)
    scope = _screen_scope(base, history, layout)
    cache = experience.Memory(memory.root / "column-screens")
    for row in cache.entries(kind=STOP, scope=scope):
        if row["imported"]:
            continue
        raw = cache.read_artifact(row["id"], "screen.json")
        mac = _screen_mac(memory, scope, sha(raw))
        if not hmac.compare_digest(mac, row["payload"]["mac"]):
            raise ValueError("untrusted local column screen")
        screen = json.loads(raw)
        marker = column_screen(history, screen)
        if (not marker or marker["screen_sha256"] != sha(raw)
                or screen["layout"]["sha256"] != layout["sha256"]):
            raise ValueError("local column screen did not reproduce its stop")
        return marker
    return None


def _bound(base):
    runtime = base.get("runtime")
    if not isinstance(runtime, dict) or "training" not in runtime:
        return False
    if runtime["training"] != TRAINING:
        raise ValueError("unsupported training protocol")
    return True


def _check_grid(payload, watch):
    # The all-shapes build runs the numerical oracle once per arm. The
    # subsequent specialized build must pass the oracle for just one arm.
    expected = {key: value * len(reduction_policy.ARMS) for key, value in ORACLE.items()}
    if (type(payload.get("at_ns")) is not int or payload["at_ns"] <= (watch[-1]["at_ns"] if watch else 0)
            or encode(payload.get("oracle")) != encode(expected)):
        raise ValueError("stale calibration or missing all-shape oracle")
    reduction_policy._grid(payload["timings"])


def check_probe(base, checks, shape):
    """Require the specialized numerical probe to cover exactly the selected shape."""
    if not _bound(base):
        return
    rows = checks.get("timings")
    if (type(rows) is not list or len(rows) != len(reduction_policy.WIDTHS)
            or any(type(r) is not dict or encode([r.get("threads"), r.get("parts")]) != encode(shape)
                   or type(r.get("rows")) is not int or type(r.get("us")) not in (int, float)
                   or not 0 < r["us"] < 1e9 for r in rows)
            or {r["rows"] for r in rows} != set(reduction_policy.WIDTHS)):
        raise ValueError("specialized probe does not cover selected shape")


def _close(value, expected):
    # Different CPU BLAS builds can round the same small ridge fit differently.
    return type(value) is float and math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-12)


def _forecast(weights, reductions, champion, specialized):
    """Reconstruct v1 predictions from timings and verified effects without loading Rust."""
    costs = {arm: fmean(float(weights @ reduction_policy._features(*arm, width))
                       for width in reduction_policy.WIDTHS) for arm in reduction_policy.ARMS}
    if specialized:
        return costs
    incumbent = reduce_codegen.DEFAULT
    residuals = {}
    for arm, row in reductions.items():
        residuals[arm] = .25
        if row["passed"]:
            residuals[arm] = row["log_ratio"] - (costs[arm] - costs[incumbent])
            incumbent = arm
    reference = tuple(champion["shape"]) if champion else reduce_codegen.DEFAULT
    adjusted = {}
    for arm, cost in costs.items():
        influences = {other: math.exp(-sum(abs(math.log2(a / b)) for a, b in zip(arm, other, strict=True)))
                      for other in residuals}
        correction = sum(w * residuals[k] for k, w in influences.items()) / (1. + sum(influences.values()))
        adjusted[arm] = cost + correction
    return {arm: value - adjusted[reference] for arm, value in adjusted.items()}


def _check_planner(model, reductions):
    """Audit the conjugate-normal state. Each reduction can be tried at most once."""
    config = dream.DEFAULT_CONFIG
    replay = model.get("replay")
    if type(replay) is not dict or len(replay) != len(reduction_policy.ARMS):
        raise ValueError("missing Dream observations")
    for arm in reduction_policy.ARMS:
        state = replay.get(reduction_policy._arm(arm))
        row = reductions.get(arm)
        n = int(row is not None and row["passed"])
        noise = config["noise_sd"] ** 2
        precision = 1 / config["prior_sd"] ** 2 + n / noise
        mean = row["log_ratio"] / noise / precision if n else 0.
        cost = row["seconds"] if row is not None else config["default_cost_s"]
        if (type(state) is not dict or type(cost) not in (int, float) or not cost > 0
                or encode(state.get("observations")) != encode(n)
                or encode(state.get("failures")) != encode(int(row is not None) - n)
                or not _close(state.get("posterior_mean"), mean)
                or not _close(state.get("posterior_sd"), math.sqrt(1 / precision))
                or not _close(state.get("cost_s"), cost)):
            raise ValueError("unverified Dream observations or timing")


def _utility(state, prediction):
    """Reproduce the v1 Rust expected improvement, including its A&S 7.1.26 CDF."""
    if state["failures"] > state["observations"]:
        return 0.
    sd = math.sqrt(state["posterior_sd"]**2 + dream.DEFAULT_CONFIG["noise_sd"]**2)
    mean = prediction + state["posterior_mean"]
    z = -mean / sd
    x = z / math.sqrt(2.)
    t = 1. / (1. + .3275911 * abs(x))
    poly = t * (.254829592 + t * (-.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    erf = 1. - poly * math.exp(-x*x)
    cdf = .5 * (1. + (erf if x >= 0. else -erf))
    pdf = math.exp(-.5*z*z) / math.sqrt(2. * math.pi)
    return 100. * max(0., sd * pdf - mean * cdf) / max(.001, state["cost_s"])


def _check_choice(model, arms):
    # Use the verified stored floats so another CPU's BLAS cannot break ties.
    def rank(scale):
        scores = {}
        for arm in arms:
            name = reduction_policy._arm(arm)
            scores[arm] = _utility(model["replay"][name], model["predictions"][name] / scale)
        return scores

    scores = rank(1.)
    if not scores:
        raise ValueError("ineligible Dream reduction")
    if "strategy" not in model and not max(scores.values()):
        scale = max(1., *(abs(model["predictions"][reduction_policy._arm(arm)]) for arm in arms))
        scores = rank(scale)
    best = max(scores, key=scores.get)
    if not _close(model.get("score"), scores[best]):
        raise ValueError("unverified Dream score")
    # Strategy screens inherit the champion shape regardless of the diagnostic score.
    if "strategy" not in model:
        selected = model.get("unseeded_shape") if "advice" in model else model["shape"]
        if not scores[best] or encode(best) != encode(selected):
            raise ValueError("misranked Dream reduction")


def check_training(base, proposal, grid, grids, trials, champion, watch):
    """Audit the local model in its original branch. Never fit the receiver on an import."""
    if performance.enabled(base) or performance.FORECAST in proposal["payload"]:
        performance.check_proposal(base, proposal["payload"], grid["payload"]["timings"], trials)
    if not _bound(base):
        return  # Historical summaries did not require a complete local model.
    model = proposal["payload"]
    _check_grid(grid["payload"], watch)
    if (grid["id"] in grids or model["calibration"] != grid["id"]
            or not {*grids, grid["id"]}.issubset(proposal["dependencies"])
            or encode(model.get("watcher")) != encode(watcher_learning.train(watch))):
        raise ValueError("unbound training history")
    weights, fit = reduction_policy._fit([*grids.values(), grid["payload"]["timings"]])
    fields = ("version", "training_rows")
    if (any(encode(model.get(k)) != encode(fit[k]) for k in fields)
            or not _close(model.get("mean_squared_error"), fit["mean_squared_error"])
            or type(model.get("weights")) is not list or len(model["weights"]) != len(weights)
            or any(not _close(a, b) for a, b in zip(model["weights"], weights, strict=True))):
        raise ValueError("model does not reproduce the calibration fit")
    reductions = {}
    for row in trials:
        if "strategy" not in row:
            arm = tuple(row["shape"])
            if arm in reductions or arm not in reduction_policy.ARMS:
                raise ValueError("invalid or duplicate reduction observation")
            reductions[arm] = row
    _check_planner(model, reductions)
    forecast = _forecast(weights, reductions, champion, "strategy" in model)
    predictions = model.get("predictions")
    if (type(predictions) is not dict or len(predictions) != len(forecast)
            or any(not _close(predictions.get(reduction_policy._arm(arm)), cost) for arm, cost in forecast.items())):
        raise ValueError("unverified local predictions")
    if "strategy" in model:
        if not champion or "advice" in model or encode(model["shape"]) != encode(champion["shape"]):
            raise ValueError("strategy changed its champion reduction")
        _check_choice(model, reduction_policy.ARMS)
        return
    if "advice" in model and (watch or encode(model["shape"]) != encode(model["advice"]["shape"])):
        raise ValueError("unbound first-shape advice")
    reference = tuple(champion["shape"]) if champion else reduce_codegen.DEFAULT
    eligible = [arm for arm in forecast if arm != reference and arm not in reductions]
    _check_choice(model, eligible)


def propose(memory, base, history, calibration, timings, seed=None, screen=None):
    local = {r["id"]: r["payload"] for r in memory.entries(kind=CALIBRATION, scope=base) if not r["imported"]}
    if (calibration in history.grids or calibration not in local
            or encode(local[calibration]["timings"]) != encode(timings)
            or any(key not in local or encode(local[key]["timings"]) != encode(rows)
                   for key, rows in history.grids.items())):
        raise ValueError("expected a fresh local calibration and matching prior grids")
    if _bound(base):
        _check_grid(local[calibration], history.watch)
    champion = history.champion
    reductions = [row for row in history.trials if "strategy" not in row]
    grids = [local[k]["timings"] for k in (*history.grids, calibration)]
    if screen is None:
        model = reduction_policy.next_trial(grids, reductions, champion["shape"] if champion else None)
    else:
        strategy = nomination(history, screen)
        model = reduction_policy.train(grids, reductions)
        model.update(shape=champion["shape"], screen=screen, strategy=strategy)
    if not history.trials:
        advice = advise(seed) if seed else _prior_winner(memory, base, model["predictions"])
        if advice:
            model.update(advice=advice, unseeded_shape=model["shape"], shape=advice["shape"])
    model.update(parent=history.state.active, calibration=calibration, watcher=watcher_learning.train(history.watch))
    model.update(performance.prepare(base, model, timings, history.trials))
    key = memory.append(PROPOSAL, base, model, dependencies=[*history.grids, calibration, *history.decisions])
    return key, model


def canary_widths(scope):
    strategy = scope.get("strategy") or {}
    if "stripe_map" not in strategy:
        return ()
    evolution.validate(strategy)
    return tuple(w for w, stripe in zip(wave_policy.COLUMNS, strategy["stripe_map"], strict=True) if stripe)


def check_pair(snapshot, scope):
    paired_watch.check_worker(snapshot, scope, "B", 2)
    if arrival_policy.enabled(scope) and snapshot["arrivals"]["groups"] != 1:
        raise ValueError("startup prefill pair spans separate FIFO groups")
    if "profile_pair" in scope["runtime"] and "strategy" in scope:
        # A fresh worker may already have submitted CUDA work during qualification.
        # This is an absolute host count. Only the measured waves prove deltas.
        prefill = snapshot["prefill"]
        submitted = prefill[profile_watch.PAIR_FIELD]
        if (not arrival_policy.enabled(scope) or scope["runtime"].get("group_equal_prompts") is not True
                or (prefill["calls"], prefill["prompts"], prefill["rows"]) != (1, 2, 298)
                or not submitted or submitted % profile_watch.LAYERS):
            raise ValueError("missing paired J16 startup evidence")
    if wave_watch.short_mmq_enabled(scope, scope.get("strategy")):
        start, calls = wave_watch.short_mmq_snapshot(snapshot["prefill"], True)
        if start != calls:
            raise ValueError("unexpected short MMQ during copy canary")
    if snapshot["compact"] < 2 or snapshot["fallback"] != 0:
        raise ValueError("champion startup dispatch failed")


def check_column(previous, current, wave, scope):
    width = wave["width"]
    paired_watch.check_worker(current, scope, "B", previous["requests"]["completed"] + width)
    missed, _ = wave_watch._wave(previous, current, wave, scope["strategy"], copy=True, scope=scope)
    if arrival_policy.enabled(scope):
        arrival_watch.wave(previous, current, scope["strategy"], width, missed, elapsed_s=wave["elapsed_s"], scope=scope)
    if current["prefill"]["stripe_calls"][width] <= previous["prefill"]["stripe_calls"][width]:
        raise ValueError("inactive column dispatch at startup")


def prefix_startup(scope):
    # G1 shares the runtime receipt but has no assigned prefix strategy.
    return "paired_prefix" in scope["runtime"] and profile_watch.assigned(scope)


def check_prefix(previous, current, wave, scope):
    lengths = [row["prompt_tokens"] for row in wave["requests"]]
    if lengths != [55, 26]:
        raise ValueError("wrong prefix startup workload")
    paired_watch.check_worker(current, scope, "B", previous["requests"]["completed"] + 2)
    missed, _ = wave_watch._wave(previous, current, wave, scope["strategy"], copy=False, scope=scope)
    # Serial short-first also submits 78 J8 launches. Each cold pair needs
    # its own completed split and a matching FIFO group.
    deltas = {profile_watch.FIELD: 2 * profile_watch.LAYERS, profile_watch.PAIR_FIELD: 0,
              profile_watch.REGROUP_FIELD: 0, profile_watch.SHORT_FIELD: 1, profile_watch.PREFIX_FIELD: 1}
    if missed != 2 or any(current["prefill"][k] - previous["prefill"][k] != n for k, n in deltas.items()):
        raise ValueError("missing paired prefix startup dispatch")
    if "profile_live" in scope["runtime"]:
        profile_watch._live_delta(previous["prefill"], current["prefill"], lengths, 0, 0, True)
    profile_watch._check_admission(previous, current, scope, wave, lengths, 0, 0, 0, 1)
    if "mixed_decode" in scope["runtime"]:
        from . import profile_scalar

        profile_scalar.delta(previous, current, scope["strategy"], width=2)


def _check_startup(snapshot, scope, field, groups, check):
    waves = snapshot.get(field)
    if type(waves) is not list or len(waves) != len(groups):
        raise ValueError(f"missing startup evidence for {field}")
    for wave in waves:
        if type(wave) is not dict or type(wave.get("worker")) is not dict:
            raise ValueError("missing startup worker")
        for state in (wave["worker"], wave.get("initial", {})):
            if type(state) is not dict or "prefix_canary" in state or "column_canary" in state:
                raise ValueError("invalid nested startup evidence")
    paired_35b._verify_waves(groups, waves)
    initial = waves[0].get("initial")
    if type(initial) is not dict:
        raise ValueError("missing initial worker reading")
    paired_watch.check_worker(initial, scope, "B", 0)
    previous = waves[0]["worker"]
    check_pair(previous, scope)
    if arrival_policy.enabled(scope):
        arrival_watch.wave(initial, previous, scope["strategy"], 2, 0, elapsed_s=waves[0]["elapsed_s"], scope=scope)
    tokens = sum(r["completion_tokens"] for r in waves[0]["requests"])
    if (wave_watch._identity(initial) != wave_watch._identity(previous)
            or previous["compact"] - initial["compact"] != tokens):
        raise ValueError("initial canary identity or compact token mismatch")
    pf = previous["prefill"]
    if pf["rows"] != 298 or any(r["prompt_tokens"] != 149 for r in waves[0]["requests"]):
        raise ValueError("missing initial paired copy")
    if field == "column_canary" and pf["layout_calls"] - pf["layout_start"] < 39:
        raise ValueError("missing initial paired layout dispatch")
    for wave in waves[1:]:
        current = wave["worker"]
        check(previous, current, wave, scope)
        previous = current
    if encode(previous) != encode({k: v for k, v in snapshot.items() if k != field}):
        raise ValueError("canary differs from final worker")


def check_canary(snapshot, scope):
    """Regrade the actual activation waves on journal replay as well as on every restart."""
    widths = canary_widths(scope)
    prefix = prefix_startup(scope)
    if (prefix and widths or not widths and "column_canary" in snapshot
            or not prefix and "prefix_canary" in snapshot):
        raise ValueError("unexpected startup evidence")
    if prefix:
        groups = [reduction_session.warmup_tasks(2), *reduction_session.prefix_pairs()]
        _check_startup(snapshot, scope, "prefix_canary", groups, check_prefix)
    elif widths:
        groups = [reduction_session.warmup_tasks(2)]
        groups.extend(reduction_session.warmup_tasks(width, COLUMN_SEED) for width in widths)
        _check_startup(snapshot, scope, "column_canary", groups, check_column)
    else:
        check_pair(snapshot, scope)


def _commit(memory, base, state, payload, artifacts=None, extra=(), *, at_ns=None):
    deps = [k for k in (state.event, state.active, *extra) if k is not None]
    key = memory.append(champion_store.DECISION, base,
                        dict(payload, parent=state.active, previous=state.event,
                             at_ns=time.time_ns() if at_ns is None else at_ns),
                        dependencies=list(dict.fromkeys(deps)), artifacts=artifacts)
    return champion_store.commit(memory, base, state, key)


def decide(memory, base, history, proposal, archive, source, oracle, verdict, canary, seconds, *,
           layout_header=None, folder=None, checks=None):
    """Only a successful independent replay followed by a real canary advances the pointer."""
    scope = archive["scope"]
    shape = scope["shape"]
    state = history.state
    # Python equality equates False, 0 and 0.0. A mismatch here can commit
    # a trial that no longer replays against its actual previous observations.
    if encode(asdict(load(memory, base))) != encode(asdict(history)):
        raise ValueError("stale champion or mismatched generation history")
    strategy = scope.get("strategy")
    check_layout(strategy, state.active, layout_header)
    mmvq_check.bind_original(archive, history.origin)
    _check_decode(archive, history.origin)
    if strategy is not None:
        ttft_feedback.bind(archive["screen"], state.active)
    if any(t["shape"] == shape and t.get("strategy") == strategy for t in history.trials):
        raise ValueError("already tried this generation shape")
    row = next(r for r in memory.entries(kind=PROPOSAL, scope=base) if r["id"] == proposal and not r["imported"])
    model = row["payload"]
    grid = next(r for r in memory.entries(kind=CALIBRATION, scope=base)
                if r["id"] == model["calibration"] and not r["imported"])
    check_training(base, row, grid, history.grids, history.trials, history.champion, history.watch)
    if (encode(model["shape"]) != encode(shape) or model["parent"] != state.active
            or encode(scope) != encode(_specialized(base, shape, scope["binary"], model.get("strategy")))
            or encode(model.get("screen")) != encode(archive.get("screen"))
            or strategy is not None and (not history.champion or shape != history.champion["shape"]
                                         or archive["screen"]["tried"] != evolution.tried(history.trials))
            or sha(source) != scope["generated_sha256"] or encode(oracle) != encode(ORACLE)
            or encode(archive["watch_history"]) != encode(history.watch)
            or encode(archive["champion"]) != encode(history.champion)
            or archive.get("origin_binary") != (None if history.champion else history.origin or grid["payload"]["binary"])
            or encode(verdict) != encode(reduction_session.watch(archive))
            or verdict["status"] not in ("passed", "veto")):
        raise ValueError("unverified generation decision")
    passed = verdict["passed"]
    data = {"status": verdict["status"], "shape": shape, "passed": passed, "seconds": seconds,
            "generation": state.generation + int(passed), "proposal": proposal, "oracle": oracle,
            "verdict_sha256": sha(encode(verdict)), "observation": verdict["observation"]}
    data.update(performance.result(base, model, archive, verdict, seconds))
    if strategy is not None:
        data["strategy"] = strategy
        data.update(timing_credit(base, archive))
    if passed:
        check_canary(canary, scope)
        data.update(canary=canary, log_ratio=_effect(verdict))
    else:
        data["active"] = state.active
    artifacts = {"trial.json": encode(archive), "reduction.cu": source}
    deps = [proposal]
    if layout_header is not None:
        from . import layout_check

        layout_check.verify(memory, base, archive)
        artifacts["layout.cuh"] = layout_header
        deps.append(archive["layout_test"]["event"])
    from . import generation_recovery

    if generation_recovery.enabled(base):
        calibration = {k: grid["payload"][k] for k in ("timings", "oracle")}
        if type(checks) is not dict or encode(checks.get("oracle")) != encode(oracle):
            raise ValueError("missing verified probe")
        check_probe(base, checks, shape)
        data["files"] = generation_recovery.seal(folder, memory, base, history, artifacts, archive, model,
                                                calibration, checks, verdict, canary)
    return _commit(memory, base, state, data, artifacts, deps)


def failed(memory, base, history, proposal, shape, seconds, reason, artifacts):
    state = history.state
    data = {"status": "error", "proposal": proposal, "reason": reason, "shape": shape, "passed": False,
            "generation": state.generation, "active": state.active, "seconds": seconds}
    model = next(r["payload"] for r in memory.entries(kind=PROPOSAL, scope=base) if r["id"] == proposal)
    data.update(performance.technical(base, model, reason))
    if "strategy" in model:
        data["strategy"] = model["strategy"]
    return _commit(memory, base, state, data, artifacts, [proposal])


def withdraw(memory, base, history, reason):
    state = history.state
    if state.active is None:
        raise ValueError("cannot withdraw the origin")
    at_ns = time.time_ns()
    champion_store.seal_withdrawal(memory, base, state, reason, at_ns)
    return _withdraw(memory, base, history, reason, at_ns)


def resume_withdrawal(memory, base):
    """Recheck the entire blocked branch before completing the one sealed rollback."""
    pending = champion_store.pending_withdrawal(memory, base)
    if pending is None:
        return None
    state, request = pending
    if request is None:
        return state
    memory.verify()
    return _withdraw(memory, base, _replay(memory, base, state), **request)


def _withdraw(memory, base, history, reason, at_ns):
    state = history.state
    winner = history.decisions[state.active]
    parent = winner["parent"]
    data = {"status": "withdrawn", "shape": winner["shape"], "reason": reason,
            "passed": False, "generation": state.generation - 1, "active": parent}
    # A retry reuses the exact timestamp, reason and dependency list. Appending
    # an existing identical local observation returns the same journal key.
    return _commit(memory, base, state, data, extra=[parent], at_ns=at_ns)
