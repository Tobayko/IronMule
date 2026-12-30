"""Analysis inside the existing local generation journal.

The proposal freezes the prediction before any candidate build. The outcome
is derived only after independent Watcher replay. No forecast, diagnostic,
training state or budget travels to that process. Historical branches replay
with the fields they originally had.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from ironmule import (
    critical_path,
    performance_architecture,
    performance_balance,
    performance_fifo,
    performance_metrics,
    performance_plan,
    performance_work,
    resource_roofline,
    trial_forecast,
    trial_history,
)
from ironmule import performance_audit as audit
from ironmule import performance_learning as pl
from ironmule import performance_limits as limits
from ironmule import performance_paths as paths
from ironmule._experience_store import encode, sha

from . import dream_performance_input as inputs
from . import dream_performance_qwen as qwen
from . import performance_observation as obs

V1 = "generation-performance/1"
VERSION = "generation-performance/2"
FIELD = "performance_model"
FORECAST = "performance_forecast"
OUTCOME = "performance_result"
WINDOW = 24


def _check(rule):
    if not rule:
        raise ValueError("unverified local performance model")


def sources():
    files = (
        critical_path,
        qwen,
        qwen.hardware,
        performance_architecture,
        performance_balance,
        performance_fifo,
        pl,
        audit,
        performance_metrics,
        paths,
        performance_plan,
        performance_work,
        resource_roofline,
        trial_forecast,
        trial_history,
        obs,
        inputs,
        limits,
    )
    return [Path(__file__), *(Path(m.__file__) for m in files)]


def enabled(base):
    runtime = base.get("runtime")
    if type(runtime) is not dict or FIELD not in runtime:
        return False
    _check(
        runtime[FIELD] in (V1, VERSION)
        and runtime.get("training") == "local-reduction-v1"
    )
    return True


def _signal(raw):
    _check(type(raw) is list and len(raw) == 8)
    return pl.Signal(*raw[:6], tuple(raw[6]), tuple(raw[7]))


def _fit(signal, trials):
    """Use only the active branch and current local predecessor.

    Keep all predecessor records in the journal. Withdrawal, technical error,
    and identity divergence cannot masquerade as usable timing measurements.
    """
    eligible = []
    skips = Counter()
    for t in trials:
        if t["status"] in ("error", "withdrawn", "invalid"):
            skips[t["status"]] += 1
            continue
        entry = t[OUTCOME]
        other = _signal(entry["signal"])
        _check(other.device == signal.device and other.scope == signal.scope)
        if other.parent != signal.parent or other.domain != signal.domain:
            skips["prior_generation"] += 1
            continue
        if not entry["observation"]["identity"]:
            skips["identity"] += 1
            continue
        eligible.append(inputs.effect(other, entry["observation"], t["seconds"]))
    model = pl.Learner(signal)
    for row in eligible[-WINDOW:]:
        model.observe((row,))
    return model, {
        "excluded": dict(skips),
        "older": max(0, len(eligible) - WINDOW),
        "max_local": WINDOW,
    }


def _focus(x, history, forecast=None):
    """Locate end-to-end risk without asserting a kernel explanation."""
    # An active parent can supply an initial reference even before a child
    # exists. Only the matching parent or a comparison against it is relevant.
    samples = []
    for t in history:
        if t["status"] not in ("passed", "veto"):
            continue
        row = t[OUTCOME]
        if not row["observation"]["identity"]:
            continue
        same = _signal(row["signal"]).parent == x.parent
        # The parent is the last live promotion on this reconstructed branch.
        if t["status"] == "passed" and not same:
            samples = [(row, "promoted")]
        elif same:
            samples.append((row, "comparison"))
    if not samples:
        return {"evidence": "none", "priority": None, "cause": None}
    latest, mode = samples[-1]
    controls = ("B",) if mode == "promoted" else ("A", "AA")
    clocks = [r[k] for r in latest["clock"] for k in controls]
    # Minimum fraction across repeats. Never sum aggregate + widths, or
    # attribute the full response to a prefill or decode kernel.
    observed = {
        k: min(c["halving_ns"][k] / c["wall_ns"] for c in clocks)
        for k in ("to_first", "after_first")
    }
    loads = {
        k: min(c["widths_ns"][k] / c["wall_ns"] for c in clocks)
        for k in clocks[0]["widths_ns"]
    }
    loads["mixed"] = min(sum(c["mixed_ns"]) / c["wall_ns"] for c in clocks)
    repeated = Counter()
    for record, role in samples:
        if role == "comparison":
            for j in record["diagnosis"]["gain"]["actual"]:
                repeated["/".join(obs.AXES[j].split("/")[1:])] += 1
    phase = min(observed, key=lambda k: (-observed[k], k))
    return {
        "evidence": latest["observation"]["trial"],
        "reference": mode,
        **(_forecast_path(latest, mode, forecast) if forecast is not None else {}),
        "observed_load_shares_min": loads,
        "conditional_halving_gain_min": observed,
        "priority": phase,
        "repeated_worst": dict(repeated),
        "next_check": latest["diagnosis"]["next_check"],
        "cause": None,
        "limit": "insufficient_evidence",
        "hardware_maximum": False,
    }


def _forecast_path(latest, mode, forecast):
    """Preserve two stages. Hardware assumptions never enter the pass bit."""
    panel = latest["work"]
    fifo = latest["fifo"]
    totals = {}
    for name, wave in panel["waves"].items():
        phases = wave["phases"]
        totals[name] = {
            "prefill_work": phases[0]["logical_ops"],
            "decode_work": sum(p["logical_ops"] for p in phases[1:]),
            "peak_private_kv_bytes": wave["private_kv_high_bytes"],
            "conditional_cold_bytes": [
                sum(p["cold_bytes"][i] for p in phases) for i in range(2)
            ],
        }
    return {
        "workload_cost": totals,
        "work_source": sha(encode(panel)),
        "nominal_bandwidth": panel["nominal_dram"],
        "suffix_exposure": fifo["past_window_serial"],
        "counterexperiment": fifo["hypothesis"],
        "balance": performance_balance.condition(
            latest["clock"], mode, forecast, obs.AXES
        ),
    }


def prepare(base, model, grid, history):
    if not enabled(base):
        return {}
    if model["shape"] is None:
        return {
            FORECAST: {
                "version": base["runtime"][FIELD],
                "pause": "finite_reductions_exhausted",
                "hardware_maximum": False,
                "permission": False,
            }
        }
    history = tuple(history)
    x = inputs.signal(
        sha(encode(obs._canonical(base))),
        base["hardware"],
        model,
        grid,
        model_hash=base["gguf_sha256"],
        workloads=base["workloads"],
    )
    learner, context = _fit(x, history)
    forecast = learner.predict(x)
    envelope = {
        "version": base["runtime"][FIELD],
        "signal": x.wire(),
        "estimate": forecast,
        "training": context,
        "reference": _focus(
            x, history, forecast if base["runtime"][FIELD] == VERSION else None
        ),
        "risk_axes": [
            obs.AXES[i] for i, v in enumerate(forecast["projected"]) if v < 0
        ],
        "device_claim": False,
        "price_micro_usd": None,
        "selection": "existing_verified_policy",
        "permission": False,
    }
    return {FORECAST: envelope}


def check_proposal(base, model, grid, history):
    subset = {FORECAST: model[FORECAST]} if FORECAST in model else {}
    _check(encode(subset) == encode(prepare(base, model, grid, history)))


def result(base, model, archive, verdict, seconds):
    if not enabled(base):
        return {}
    predictor = model[FORECAST]
    x = _signal(predictor["signal"])
    comparison = obs.compact(obs.replay(archive, verdict))
    clocks = [
        {
            arm["name"]: paths.summary(paths.panel(arm["result"]))
            for arm in period["arms"]
        }
        for period in archive["rounds"]
    ]
    analysis = {}
    if comparison["identity"]:
        y = inputs.effect(x, comparison, seconds)
        report = audit.diagnose(predictor["estimate"], y, obs.AXES)
        if base["runtime"][FIELD] == VERSION:
            panel = qwen.panel(archive)
            _check(
                panel["device"] == x.device and panel["model"] == base["gguf_sha256"]
            )
            analysis = {
                "work": panel,
                "fifo": performance_fifo.analyze(archive),
                "balance": performance_balance.compare(
                    clocks, predictor["reference"].get("balance")
                ),
            }
    else:
        _check(not verdict["passed"])
        report = {
            "evidence": "identity_mismatch",
            "cause": None,
            "next_check": "verify_answers_and_token_paths",
            "permission": False,
        }
    return {
        OUTCOME: {
            "version": base["runtime"][FIELD],
            **analysis,
            "prediction": sha(encode(predictor)),
            "signal": x.wire(),
            "clock": clocks,
            "observation": comparison,
            "diagnosis": report,
            "permission": False,
        }
    }


def technical(base, model, reason):
    if not enabled(base):
        return {}
    return {
        OUTCOME: {
            "version": base["runtime"][FIELD],
            "prediction": sha(encode(model[FORECAST])),
            "evidence": "technical_error",
            "reason": reason,
            "observation": None,
            "permission": False,
        }
    }


def check_result(payload, fields):
    _check(
        encode({OUTCOME: payload[OUTCOME]} if OUTCOME in payload else {})
        == encode(fields)
    )


def status(h):
    if not h.trials or OUTCOME not in h.trials[-1]:
        return {}
    row = h.trials[-1][OUTCOME]
    return {
        "performance": {
            "version": row["version"],
            "prediction": row["prediction"],
            **(
                {
                    "wave_balance": row["balance"],
                    "suffix_exposure": row["fifo"]["past_window_serial"],
                    "counterexperiment": row["fifo"]["hypothesis"],
                    "work_source": sha(encode(row["work"])),
                }
                if "work" in row
                else {}
            ),
            "trial": (row.get("observation") or {}).get("trial"),
            "next_check": row.get("diagnosis", {}).get(
                "next_check", "inspect_technical_failure"
            ),
            "mae": row.get("diagnosis", {}).get("gain", {}).get("mae"),
            "quality_verified": (row.get("observation") or {}).get("identity", False),
            "hardware_maximum": False,
            "permission": False,
        }
    }
