"""Private study identities are fixtures. Gains are replayed from the public two-slab aggregate."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from ironmule import experience, layout_codegen, load_memory
from ironmule._experience_store import DB, encode, sha

RESULT = Path(__file__).resolve().parents[2] / "lab/portable_gpu/results/rtx-a6000-mixed-dual-20261219.json"


@pytest.fixture
def study():
    data = json.loads(RESULT.read_bytes())
    scope = {k: data[k] for k in ("model", "gguf_sha256", "hardware", "runtime")}
    scope.update(workloads=["a"*64, "b"*64])
    scope["hardware"]["device_sha256"] = "c"*64
    identity = sha(encode(scope))
    scope.update(shape=data["shape"], binary={"fixture": "d"*64})
    base = "1"*64
    groups = [{"parent": None, "scope_sha256": identity, "origin_binary_sha256": "e"*64},
              {"parent": base, "scope_sha256": identity, "origin_binary_sha256": None}]
    trials, rows = [], []
    for i, stage in enumerate(data["comparisons"]):
        event = str(i+1)*64
        trials.append({"active": base, "event": event, "parent": base if i else None,
                       "generation": 1, "status": "veto" if i else "passed", "answers": 636, "shape": data["shape"]})
        if i:
            bits, short = stage["layout_bits"], stage["short_layout_bits"]
            header = layout_codegen.digest(tuple(bits), short_bits=tuple(short), dual=True)
            layout = {"bits": bits, "short_bits": short, "dual": True, "parent": base,
                      "routing": "f"*64, "sha256": header}
            trials[-1]["strategy"] = dict(stage["strategy"], layout=layout)
        rows.append({"correct": stage["answers_correct"], "quality_correct": stage["mixed_answers_correct"],
                     "decision": event, "retained": base, "orders": stage["timings"],
                     **{k: stage[k] for k in ("matched", "qualified", "quality_by_category",
                                             "max_perplexity_ratio_upper")}})
    return {"scope": scope, "records": groups, "trials": trials, "raw_recalculation": rows, "answers": 2544,
            "reported_winner": base, "promotions": 1, "serving_authorized": False, "import_authorized": False,
            "audit_verified": True, "rollback_verified": True}


def extract(study):
    raw = encode(study)
    return load_memory.extract(raw, expected_sha256=sha(raw))


def test_replay_preserves_only_per_load_candidates_and_falls_back_on_unseen_and_mixed(study):
    profile = extract(study)
    assert {k: v["event"] for k, v in profile["records"].items()} == {"2": "3"*64, "8": "2"*64, "16": "4"*64}
    report = load_memory.compact(profile)
    assert report["source"] == sha(encode(study))
    assert report["loads"] == {key: {"packed": int(key == "2"), "stripe": 32, "burst": 1}
                               for key in ("2", "8", "16")}
    gap = profile["diagnostics"][-1]["orders"][1]
    assert gap["max_second_gap_us"] == 50208 and gap["mixed_output_gain"] < 0
    assert "ttft_p95_ms" in gap["losses"]["2"]
    for load in (1, 4, 17, "quality", "aggregate"):
        advice = load_memory.hint(profile, study["scope"], parent="1"*64, load=load)
        assert advice == {"mode": "fallback", "serving_authorized": False, "knobs": None}


def test_local_restore_and_changed_scope_require_new_qualification(tmp_path, study):
    profile = extract(study)
    key = load_memory.store(tmp_path, profile)
    assert key == load_memory.store(tmp_path, profile)
    restored = load_memory.restore(tmp_path, key)
    assert restored == profile
    assert study["scope"]["hardware"]["device_sha256"].encode() not in encode(restored)
    scope = study["scope"]
    original = load_memory.hint(restored, scope, parent="1"*64, load=2)
    assert original["mode"] == "local_probe" and not original["serving_authorized"]
    assert load_memory.hint(restored, scope, parent="2"*64, load=2)["mode"] == "transfer_probe"
    scope["hardware"]["device_sha256"] = "b"*64
    transferred = load_memory.hint(restored, scope, parent="1"*64, load=2)
    assert transferred == dict(original, mode="transfer_probe")
    scope["workloads"].reverse()
    assert load_memory.proposal(restored, scope) is None
    scope["workloads"].reverse()
    scope["gguf_sha256"] = "c"*64
    assert load_memory.proposal(restored, scope) is None
    with pytest.raises(ValueError):
        load_memory.restore(tmp_path, "2"*64)
    with closing(sqlite3.connect(tmp_path / "load-advice" / DB)) as db:
        db.execute("UPDATE records SET body = ?", (b"{}",))
        db.commit()
    with pytest.raises(ValueError):
        load_memory.restore(tmp_path, key)


def test_foreign_or_unexpected_payload_cannot_resume(tmp_path, study):
    profile = extract(study)
    key = load_memory.store(tmp_path, profile)
    saved = experience.Memory(tmp_path / "load-advice").export(tmp_path / "export.zip")
    experience.Memory(tmp_path / "other" / "load-advice").import_file(saved)
    with pytest.raises(ValueError):
        load_memory.restore(tmp_path / "other", key)
    profile["diagnostics"][0]["prompt"] = "unwanted input"
    with pytest.raises(ValueError):
        load_memory.store(tmp_path, profile)


def test_incomplete_or_rejected_observation_never_exports(study):
    profile = extract(study)
    record = profile["records"]["2"]
    record["gains"][1]["output_tps"] = record["floor"] = -0.01
    with pytest.raises(ValueError):
        load_memory.compact(profile)
    record["gains"].pop()
    record["floor"] = min(record["gains"][0].values())
    with pytest.raises(ValueError):
        load_memory.compact(profile)


@pytest.mark.parametrize("fault", ["approval", "binary", "model", "workload", "device", "trial_parent",
                                   "layout_parent", "shuffle", "missing", "accuracy", "mixed", "perplexity",
                                   "convergence", "control", "mislabeled_gain", "digest", "gap", "seed"])
def test_failed_replay_is_never_an_advisory_record(study, fault):
    sample = study["raw_recalculation"][2]
    trial = study["trials"][2]
    order = sample["orders"][1]
    if fault == "digest":
        with pytest.raises(ValueError):
            load_memory.extract(encode(study), expected_sha256="b"*64)
        return
    if fault == "approval":
        study["serving_authorized"] = True
    if fault == "binary":
        study["records"][0]["origin_binary_sha256"] = None
    if fault == "model":
        study["scope"]["gguf_sha256"] = "b"*64
    if fault == "workload":
        study["scope"]["workloads"].reverse()
    if fault == "device":
        study["scope"]["hardware"]["device_sha256"] = "b"*64
    if fault == "trial_parent":
        trial["parent"] = "f"*64
    if fault == "layout_parent":
        trial["strategy"]["layout"]["parent"] = "e"*64
    if fault == "shuffle":
        sample["orders"].reverse()
    if fault == "missing":
        sample["orders"].pop()
    if fault == "accuracy":
        sample["correct"] -= 1
    if fault == "mixed":
        sample["quality_correct"] -= 1
    if fault == "perplexity":
        sample["max_perplexity_ratio_upper"] = 1.005
    if fault == "convergence":
        sample["matched"] = 1
    if fault == "control":
        order["per_load"]["AA"]["2"]["output_tps"] *= 2
    if fault == "mislabeled_gain":
        order["relative_gains"]["2"]["per_user_tps"] = True
    if fault == "gap":
        order["width_two"]["B"]["copy"]["first_to_second_us"][0] += 1
    if fault == "seed":
        order["seed"] += 1
    with pytest.raises(ValueError):
        extract(study)


@pytest.mark.parametrize("field,value", [("stripe", 128), ("packed", False), ("burst", 1.0), ("lead", 3)])
def test_compact_accepts_no_new_knobs_or_implicit_conversions(study, field, value):
    candidate = load_memory.compact(extract(study))
    candidate["loads"]["2"][field] = value
    with pytest.raises(ValueError):
        load_memory.validate_compact(candidate)


def test_promising_mixed_latency_does_not_override_an_inactive_kernel(study):
    orders = study["raw_recalculation"][2]["orders"]
    for timing in orders:
        metrics = timing["per_load"]
        for key in timing["relative_gains"]["quality"]:
            lo = key.endswith("_ms")
            ref = (min if lo else max)(metrics["A"]["quality"][key], metrics["AA"]["quality"][key])
            new = ref * (.98 if lo else 1.02)
            metrics["B"]["quality"][key] = new
            timing["relative_gains"]["quality"][key] = ((ref-new) if lo else (new-ref)) / ref
    assert "quality" in extract(study)["records"]
    orders[1]["arrivals"]["B"]["quality"]["short_mmq_calls_by_wave"][0] = 0
    assert "quality" not in extract(study)["records"]


def _rebind(study):
    scope = study["scope"]
    fields = ("hardware", "runtime", "model", "gguf_sha256", "workloads")
    for group in study["records"]:
        group["scope_sha256"] = sha(encode({k: scope[k] for k in fields}))


@pytest.fixture
def adaptive(study):
    """Synthetic dispatch receipts exercise the new format, never a new GPU result."""
    seed = load_memory.compact(extract(study))
    study["scope"]["runtime"].update(load_dispatch="load-aware-v1", parity_dispatch="odd-first-v1", load_advice=seed)
    _rebind(study)
    for i, trial in enumerate(study["trials"][1:], 1):
        trial["strategy"].update(stripe=0, stripe_map=[16, 0, 8], bins=1)
        for order in study["raw_recalculation"][i]["orders"]:
            by_load = order["arrivals"]["B"]
            for width in ("2", "4", "8", "16", "quality"):
                by_load[width]["stripe_calls"] = {"2": 1, "8": int(width in ("8", "16", "quality"))}
            by_load["quality"].update(bin_enabled=True, bin_moves_by_wave=[1, 0], bin_capacity_bound_by_wave=[2, 0],
                                      bin_moves=1, bin_capacity_bound=2)
    return study


def test_adaptive_export_is_bound_to_measured_columns_only(tmp_path, adaptive):
    prior = adaptive["scope"]["runtime"]["load_advice"]
    profile = extract(adaptive)
    result = load_memory.compact(load_memory.restore(tmp_path, load_memory.store(tmp_path, profile)))
    assert result["source"] == sha(encode(adaptive)) != prior["source"]
    assert result["loads"] == {
        "2": {"packed": 1, "stripe": 16, "burst": 1},
        "8": {"packed": 0, "stripe": 8, "burst": 1},
        "16": {"packed": 0, "stripe": 0, "burst": 1},
    }
    result["loads"]["16"]["stripe"] = 16
    with pytest.raises(ValueError):
        load_memory.validate_compact(result)


@pytest.mark.parametrize("fault", ["legacy", "unknown", "prior", "missing", "inactive", "misplaced", "bins"])
def test_adaptive_export_refuses_unbound_dispatch(adaptive, fault):
    runtime = adaptive["scope"]["runtime"]
    feeds = adaptive["raw_recalculation"][2]["orders"][1]["arrivals"]["B"]
    if fault == "legacy":
        del runtime["load_advice"], runtime["load_dispatch"]
        for trial in adaptive["trials"][1:]:
            del trial["strategy"]["bins"]
    if fault == "unknown":
        runtime["load_dispatch"] = "untested"
    if fault == "prior":
        runtime["load_advice"]["loads"]["2"]["packed"] = 42
    if fault == "missing":
        del feeds["8"]["stripe_calls"]
    if fault == "inactive":
        feeds["2"]["stripe_calls"]["2"] = 0
    if fault == "misplaced":
        feeds["2"]["stripe_calls"]["8"] = 1
    if fault == "bins":
        feeds["quality"]["bin_moves_by_wave"] = [0, 1]
    _rebind(adaptive)
    with pytest.raises(ValueError):
        extract(adaptive)
