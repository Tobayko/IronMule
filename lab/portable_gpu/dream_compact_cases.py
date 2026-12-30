"""Give every isolated response a typed link to measurements and counterchanges."""

from collections import Counter
from itertools import product

from ironmule._experience_store import encode, sha
from ironmule.trial_evidence import Study

from . import dream_compact_archive as arch
from . import dream_compact_learn as contest
from .dream_match import need

audit = arch.audit
load = arch.load
same = arch.same
FACTORS = ("stage_weights", "cache_offset", "wide")


def _hash(*args):
    return sha(encode(args))


def _deltas(values):
    both = []
    for offset in (0, 2):
        both.append(values[1] - values[offset])
    return both


def _response(i, k, a, metrics, timing, response, forecast):
    label = response.label()
    score = contest.study.robust(metrics, len(response.pairs))
    need(not label.success or score, "stricter comparison lost a veto")
    errors = None
    if forecast is not None:
        p = forecast["prediction"]
        errors = {
            "saving": metrics["saved"]["median"] - p["saving"],
            "worst": metrics["saved"]["minimum"] - p["worst"],
            "cost": metrics["acquisition_ns"] / forecast["unit"]
            - p["expected_cost_fraction"],
            "brier": (float(score) - p["probability"]) ** 2,
        }
    vetoes = []
    if metrics["passed"] < metrics["n"]:
        vetoes.append("one_or_more_order_losses")
    if metrics["saved"]["median"] < contest.study.FLOOR:
        vetoes.append("width_median")
    if score and not label.success:
        vetoes.append("supplementary_layer_rule")
    same(
        [timing["failed"], timing["saved"], timing["vetoes"], timing["measured_ns"]],
        [
            not score,
            metrics["saved"]["median"],
            metrics["n"] - metrics["passed"],
            metrics["total"][1],
        ],
    )
    need(
        label.elapsed == metrics["acquisition_ns"] and (not vetoes) == label.success,
        "unexplained decision",
    )
    return {
        "case": i,
        "shape": k,
        "arm": a,
        "witness": response.witness,
        "forecast": None if forecast is None else forecast["prediction"],
        "forecast_error": errors,
        "worker_and_clock_reasons": timing["worker_bounds"],
        "insufficient_setup_only_if_fixed": timing[
            "setup_alone_insufficient_fixed_starts"
        ],
        "wall_delta_to_A_AA_ns": _deltas(metrics["total"]),
        "charge_delta_to_A_AA_ns": _deltas(metrics["cpu"]),
        "median_saving": metrics["saved"]["median"],
        "lowest_saving": metrics["saved"]["minimum"],
        "median_worker_saving": metrics["worker_saved"]["median"],
        "orders_won": metrics["passed"],
        "orders": metrics["n"],
        "orders_above_control_spread": metrics["above_spread"],
        "acquisition_ns": metrics["acquisition_ns"],
        "cpu_ns": metrics["acquisition_cpu_ns"],
        "strict_order_and_width": score,
        "strict_per_layer": label.success,
        "vetoes": vetoes,
        "evidence": "observation",
        "cause": "unresolved",
        "adopt": False,
        "eligible_as_training_observation": i in contest.TRAIN,
    }


def _task(index):
    i, k = index
    return contest.Load(i, k).task


def index(raw):
    """Do not convert validation results into labels for another policy."""
    payload = raw["cpu456.json"]
    study = Study.restore(payload, sha(payload))
    frozen = load(raw, "prediction456")
    forecasts = frozen["forecasts"]["learning"][-1]
    predictions = {(v["case"], v["shape"], v["arm"]): v for v in forecasts["rows"]}
    need(
        set(predictions) == set(product(contest.VALID, range(2), contest.ARMS))
        and len(forecasts["rows"]) == 128,
        "prediction coverage",
    )
    hardware, scope = arch.identities(raw)
    same((hardware, scope), (frozen["hardware"], frozen["design"]))
    same(hardware, study.hardware)
    uid = _hash(study.hardware, study.design, study.model, study.parent, study.protocol)
    table = {}
    panels = {}
    choices = {}
    for version, tasks, groups in (
        (455, contest.TRAIN, study.training),
        (457, contest.VALID, study.validation),
    ):
        scores = load(raw, f"attest{version}")
        diagnostics = load(raw, f"diagnosis{version}")["shapes"]
        prompts = {
            p["case"]: p["inputs"]
            for j in arch.RANGES[version]
            for p in audit.unpack(raw[f"wave{version}-stock-{j}.z"])["panels"]
        }
        for (i, k), panel in zip(product(tasks, range(2)), groups, strict=True):
            same(panel.task.sample, _task((i, k)).sample)
            panels[panel.task.sample] = {
                "group": panel.task.group,
                "case": i,
                "shape": k,
                "width": audit.WIDTHS[i],
                "input": prompts[i],
                "source": f"series{version}.z",
                "sha256": sha(raw[f"series{version}.z"]),
                "layers": len(panel.controls),
                "role": "training" if version == 455 else "validation",
            }
            for a, response in enumerate(panel.responses, 1):
                key = i, k, a
                metrics = scores["shapes"][str(k)]["programs"][str(a)]["cases"][str(i)]
                timing = diagnostics[k]["programs"][a - 1]["cases"][i % 8]
                same(timing["width"], audit.WIDTHS[i])
                row = _response(*key, metrics, timing, response, predictions.get(key))
                code = {
                    "factors": audit.PROGRAMS[a - 1],
                    "ordinal": a,
                    "signature": audit.TAGS[a - 1],
                    "source": arch.UNIT,
                    "binary": arch.BINS[1],
                }
                same(choices.setdefault(response.program, code), code)
                table[key] = row | {
                    "task": panel.task.sample,
                    "program": response.program,
                    "id": _hash(
                        uid, panel.task.sample, response.program, response.witness
                    ),
                }
    for (i, k, a), row in table.items():
        neighbors = {}
        for name, bit in zip(FACTORS, (4, 2, 1), strict=True):
            b = 1 + ((a - 1) ^ bit)
            other = table[i, k, b]
            need(
                audit.PROGRAMS[a - 1][name] != audit.PROGRAMS[b - 1][name],
                "wrong ablation",
            )
            neighbors[name] = {
                "edge": "remove" if b < a else "add",
                "target": other["id"],
                "median_saved_delta": other["median_saving"] - row["median_saving"],
                "worker_saved_delta": other["median_worker_saving"]
                - row["median_worker_saving"],
                "additional_wins": other["orders_won"] - row["orders_won"],
                "changes_layer_decision": row["strict_per_layer"]
                != other["strict_per_layer"],
            }
        row["counterexperiments"] = neighbors
    items = [v for _, v in sorted(table.items())]
    need(
        len(panels) == 32
        and len(choices) == 8
        and len({v["id"] for v in items}) == len(items) == 256,
        "incomplete graph",
    )
    return {
        "uid": uid,
        "revision": "compact-1",
        "ancestor": arch.cpu.ir.PARENT,
        "hardware": study.hardware,
        "software": scope,
        "model": study.model,
        "operator_reference": study.parent,
        "protocol": study.protocol,
        "portable_study": sha(payload),
        "shape_table": audit.SHAPES,
        "interventions": choices,
        "tasks": panels,
        "responses": items,
        "learning_rows": 128,
        "holdout_rows": 128,
        "directed_counterchanges": 768,
        "training_forecasts_unavailable": True,
        "veto_counts": dict(Counter(reason for r in items for reason in r["vetoes"])),
        "dollars": 0,
        "adopt": False,
        "activation": False,
        "production_updates": 0,
        "transfer": False,
    }
