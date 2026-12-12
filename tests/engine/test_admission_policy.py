"""Measured admission search, isolated arm state and withdrawal without an accelerator."""
import json
import os
from types import SimpleNamespace

import pytest

from ironmule import admission_policy as policy
from ironmule import compare_learning as core
from ironmule_product.admission_learning import AdmissionLearning
from ironmule_product.live_view import admission_learning
from tests.engine.test_compare_learning import args, measured, own
from tests.engine.test_ggml_engine import _stub_engine


def paired(payload, *limits):
    pairs = measured(payload, *limits)
    for pair in pairs:
        for name in ("incumbent", "candidate"):
            pair[name].update(requests=len(payload["lengths"]), correct=len(payload["lengths"]))
    return pairs


def test_packed_gpu_search_uses_physical_and_logical_limits(tmp_path, monkeypatch):
    cfg = args(tmp_path)
    cfg["binding"].update(provider="cuda", cuda_uuid="a" * 32, pack=True, ubatch=1024, batch_cap=4096, cap=32)
    monkeypatch.setattr(core, "_run_child", lambda *a: (0, json.dumps(paired(*a))))
    result = core.respond(own(lengths=(250,) * 8), **cfg)
    # First cut is a whole-prompt boundary near the physical batch, above one 512-token sequence.
    assert result["candidate_budget"] == 1000
    assert core.read_rules(tmp_path, cfg["binding"]) == {result["workload_key"]: 1000}
    assert not core.read_rules(tmp_path, dict(cfg["binding"], ubatch=512))
    assert not core.read_rules(tmp_path, dict(cfg["binding"], w4_table_sha256="b" * 64))
    assert policy.propose([250] * 8, 0, dict(cfg["binding"], batch_cap=1000), [])["budget"] == 750
    assert policy.propose([250] * 8, 0, dict(cfg["binding"], cap=2), [])["budget"] == 250


@pytest.mark.parametrize("speed,late,mismatch,expected", [(10, False, False, 256), (7, False, False, 448),
                                                          (15, True, False, 448), (15, False, True, 448)])
def test_prior_outcome_changes_next_trial_without_authorizing_the_prediction(
        tmp_path, monkeypatch, speed, late, mismatch, expected):
    def child(payload, *limits):
        pairs = paired(payload, *limits)
        for pair in pairs:
            pair["candidate"]["tokens_per_second"] = speed
            if late:
                pair["candidate"]["p95_ttft_ms"] = 48
            if mismatch:
                pair["candidate"]["output_digest"] = "f" * 64
        return 0, json.dumps(pairs)

    monkeypatch.setattr(core, "_run_child", child)
    cfg = args(tmp_path)
    rows = own(lengths=(64,) * 8)
    first = core.respond(rows, **cfg)
    assert first["candidate_budget"] == 64 and first["status"] == "retained_incumbent"
    next_rows = own(first=4, lengths=(64,) * 8)
    second = core.respond(next_rows, **cfg)
    assert second["proposal"]["method"] == "linucb"
    assert second["proposal"]["observations"] == 1
    assert second["candidate_budget"] == expected
    assert not core.read_rules(tmp_path, cfg["binding"])
    assert policy.propose([64] * 8, 0, cfg["binding"], [first] * policy.MAX_TRIALS) is None


def test_expensive_known_queue_does_not_starve_new_recurring_load(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "_run_child", lambda *a: (0, json.dumps(paired(*a))))
    cfg = args(tmp_path)
    rows = own(ttft=500)
    first = core.respond(rows, **cfg)
    assert core.respond(rows, **cfg) == first
    other = core.respond(rows + own(first=7, lengths=(64,) * 8), **cfg)
    assert other["selection"]["concurrency"] == 8
    assert len(core.read_rules(tmp_path, cfg["binding"])) == 2


def test_corrupt_budget_never_serves_or_teaches(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "_run_child", lambda *a: (0, json.dumps(paired(*a))))
    cfg = args(tmp_path)
    result = core.respond(own(), **cfg)
    path, = tmp_path.rglob("workload-*.json")
    record = json.loads(path.read_text())
    record["trials"][result["source_sha256"]]["candidate_budget"] += 1
    path.write_text(json.dumps(record))
    assert not core.read_rules(tmp_path, cfg["binding"])
    assert core.respond(own(first=7), **cfg)["reason"] == "invalid local admission history"


@pytest.mark.parametrize("rate,ttft", [(7, 40), (12, 70)])
def test_live_drift_withdraws_only_after_three_applied_batches_even_during_cooldown(
        tmp_path, monkeypatch, rate, ttft):
    cfg = args(tmp_path)
    monkeypatch.setattr(core, "_run_child", lambda *a: (0, json.dumps(paired(*a))))
    rows = own()
    first = core.respond(rows, **cfg)
    engine = SimpleNamespace()
    worker = AdmissionLearning(tmp_path, "model", engine, cfg["binding"], enabled=True)
    worker.retry_at = cfg["deadline"]
    for index, budget in enumerate([32, 32, 0, 32], 1):
        worker.observe(index, rows[0].prompt_lengths, 6, rate, ttft, budget)
        worker.idle(lambda: False)
        assert bool(engine.admission_budgets) == (index < 4)
    assert worker.status == "withdrawn"
    assert not core.read_rules(tmp_path, cfg["binding"])
    assert core.respond(rows, **cfg)["status"] != "qualified"
    record = json.loads(next(tmp_path.rglob("workload-*.json")).read_text())
    assert first["source_sha256"] in record["withdrawals"]
    assert "active_source" not in record and first["source_sha256"] in record["trials"]


def test_actual_budget_observed_and_hardware_probes_excluded():
    from ironmule.ggml_engine import Job

    engine, _, _ = _stub_engine()
    engine.admission_budgets = {core.shape([3, 3], 2): 3}
    engine.admission_budget_hits = 0
    samples = []
    engine.admission_observer = lambda *a: samples.append(a)
    for probe in (False, True):
        engine.run([Job([n] * 3, 2, hardware_probe=probe) for n in (1, 2)])
    assert len(samples) == 1 and samples[0][-1] == 3 and engine.admission_budget_hits == 1


def test_live_view_shows_search_without_leaking_inputs():
    proposal = {"method": "linucb", "observations": 2, "path": "private"}
    view = admission_learning({"enabled": True, "budget_hits": 7, "last": {"proposal": proposal}})
    assert view["budget_hits"] == 7
    assert view["last"] == {"proposal": {"method": "linucb", "observations": 2}}


def test_trial_opens_once_and_resets_each_arm(tmp_path, monkeypatch):
    from ironmule import ggml_engine as ge
    from ironmule.speculation import CollectiveIndex

    model = tmp_path / "test.gguf"
    model.write_bytes(b"fixture")
    binding = {"gguf_sha256": ge.file_sha256(model), "kg_sha256": None, "threads": 2, "seqs": 8, "seq_ctx": 512,
               "speculate": True, "shared": False, "cap": 8, "max_rows": 32, "settings": {}}
    calls = []
    class Fake:
        def __init__(self, *a, **kw):
            calls.append("open")
            self.pilot = None
            self.max_rows = 32
            self.collective = CollectiveIndex()
            self.speculate = True

        def set_threads(self, threads):
            assert threads == 2
            calls.append("threads")

        def tokenize(self, text):
            return list(text.encode())

        def close(self):
            calls.append("closed")

    def sample(engine, tasks, limit, budget, key):
        assert not engine.policy.times and not engine.collective.table
        engine.policy.times[1] = [1.]
        engine.collective.table["test"] = [1]
        assert all(len(ids) == 96 for ids, _ in tasks)
        calls.append(budget)
        return budget

    monkeypatch.setattr(ge, "GgmlEngine", Fake)
    monkeypatch.setattr(core, "_sample", sample)
    monkeypatch.setattr(core, "engine_binding", lambda *a: binding)
    monkeypatch.setattr("os.environ", dict(os.environ))
    results = core.trial(dict(binding=binding, gguf=model, seed=10, lengths=[96] * 8, limit=8,
                              incumbent=0, candidate=192, key="unused"))
    assert [r["candidate"] for r in results] == [192] * 4
    assert calls == ["open"] + ["threads", 0, "threads", 192, "threads", 192, "threads", 0] * 2 + ["closed"]


def test_moved_evidence_and_unreadable_live_state_fail_closed(tmp_path, monkeypatch):
    cfg = args(tmp_path)
    monkeypatch.setattr(core, "_run_child", lambda *a: (0, json.dumps(paired(*a))))
    result = core.respond(own(), **cfg)
    path, = tmp_path.rglob("workload-*.json")
    foreign = dict(cfg["binding"], gguf_sha256="b" * 64)
    other = core.rule_directory(tmp_path, foreign)
    other.mkdir()
    record = dict(json.loads(path.read_text()), binding=foreign)
    core._save_record(other / path.name, record)
    assert not core.read_rules(tmp_path, foreign)

    engine = SimpleNamespace()
    worker = AdmissionLearning(tmp_path, "model", engine, cfg["binding"], enabled=True)
    assert engine.admission_budgets[result["workload_key"]] == 32
    path.unlink()
    worker.observe(1, own()[0].prompt_lengths, 6, 12, 40, 32)
    worker.idle(lambda: False)
    assert worker.status == "deferred" and not engine.admission_budgets


@pytest.mark.parametrize("shared,expected", [(True, 16), (False, 32)])
def test_width_change_updates_pilot_and_respects_independent_shared_cap(shared, expected):
    engine, _, _ = _stub_engine()
    engine.pilot = SimpleNamespace(max_cap=16)
    engine.shared, engine.cap = shared, 16
    engine._open = lambda seqs, *a, **k: setattr(engine, "seqs", seqs)
    engine.close_context = engine._warm_up = lambda: None
    engine.reconfigure(32, {})
    assert engine.cap == engine.pilot.max_cap == expected


def test_reusing_kernel_binary_does_not_reuse_evidence_for_another_table(monkeypatch, tmp_path):
    from ironmule import ggml_engine as ge

    model, lib, table = [tmp_path / name for name in ("model.gguf", "kernel.so", "dispatch.table")]
    model.write_bytes(b"fixture weights")
    lib.write_bytes(b"unchanged binary")
    monkeypatch.setenv("IRONMULE_KG_LIB", str(lib))
    monkeypatch.setenv("IRONMULE_W4_TABLE", str(table))
    monkeypatch.setenv("IRONMULE_CUDA_GRAPHS_ROWS", "1")
    table.write_text("12 5120 5120 24 11 1\n")
    key = ge.gate_key(str(model), str(model))
    table.write_text("12 5120 5120 24 12 1\n")
    retuned = ge.gate_key(str(model), str(model))
    monkeypatch.setenv("IRONMULE_CUDA_GRAPHS_ROWS", "32")
    assert len({key, retuned, ge.gate_key(str(model), str(model))}) == 3


def test_replay_preserves_calibrated_choices_and_verifies_native_readback(monkeypatch):
    from ironmule import ggml_engine as ge

    binding = {"kernel_mask": {"tokens_served": [1, 8, 24], "q6k_tokens_served": [32]},
               "pad_to": [[5, 6]], "draft_prices": [[5, .012], [6, .010]], "cublas_min_rows": 512}
    costs = {"step_one": .02, "row": .001, "prefill_1k": 1.0, "kv_1k": .001}
    library = SimpleNamespace()
    values = {}
    def install(suffix):
        def write(bits):
            values[suffix] = bits
        setattr(library, "ironmule_kg_set_mask" + suffix, write)
        setattr(library, "ironmule_kg_get_mask" + suffix, lambda: values[suffix])
    for suffix in ("", "6"):
        install(suffix)
    monkeypatch.setattr(core.ctypes, "CDLL", lambda _: library)
    previous = [0]
    def exchange(n):
        old, previous[0] = previous[0], n
        return old
    monkeypatch.setattr(ge, "pk2_set_min_rows", exchange)
    engine = object.__new__(core._replay_engine_type(binding, costs))
    engine.max_rows = 8
    assert engine.measure_costs() == costs
    assert engine.measure_padding() == {5: 6}
    if ge.DRAFT_GROUP:
        assert engine.pad_prices == {5: .012, 6: .010}
    assert engine.measure_pk2() == {"min_rows": 512} and previous == [512]
    assert engine.measure_kg("lib") == binding["kernel_mask"]
    assert values == {"": 0x00FF0081, "6": 0xFF000000}
    library.ironmule_kg_get_mask6 = lambda: 0
    with pytest.raises(ValueError, match="native kernel mask"):
        engine.measure_kg("lib")
    monkeypatch.setattr(ge, "pk2_set_min_rows", lambda n: 0)
    with pytest.raises(ValueError, match="cuBLAS"):
        engine.measure_pk2()
    binding["pad_to"] = [[8, 9]]
    with pytest.raises(ValueError, match="padding"):
        engine.measure_padding()
    costs["step_one"] = float("nan")
    with pytest.raises(ValueError, match="Pilot"):
        engine.measure_costs()


@pytest.mark.parametrize("counts", [[0], [1, 1], [True], [9], [33]])
def test_unmeasured_or_duplicate_kernel_bucket_rejected(counts):
    from ironmule.ggml_engine import kg_token_mask

    with pytest.raises(ValueError):
        kg_token_mask(counts)


def test_skip_nominal_changes_that_cannot_reduce_the_cold_wave(tmp_path):
    cfg = args(tmp_path)["binding"]
    assert policy.propose([240] * 4, 0, cfg, [])["budget"] == 240
    assert policy.propose([270] * 4, 0, cfg, []) is None
    assert policy.propose([70] * 4, 0, dict(cfg, cap=1), []) is None
    first = {"selection": {"prompt_lengths": [240] * 4}, "candidate_budget": 240, "incumbent_budget": 0}
    assert policy.propose([241] * 4, 0, cfg, [first]) is None


def test_one_microbatch_seeds_a_balanced_packed_split(tmp_path):
    cfg = dict(args(tmp_path)["binding"], provider="cuda", pack=True, ubatch=8192, batch_cap=8192, cap=32)
    assert policy.propose([36] * 4 + [444] * 4, 0, cfg, [])["budget"] == 1032
    assert policy.propose([36] * 16 + [444] * 16, 0, cfg, [])["budget"] == 3684


@pytest.mark.parametrize("reason", ["slot", "budget", "warm_cache"])
def test_match_without_delayed_work_is_not_a_budget_hit(reason):
    from ironmule.ggml_engine import Job

    engine, _, _ = _stub_engine(seqs=1 if reason == "slot" else 4)
    if reason == "budget":
        engine.seq_ctx = 5
    jobs = lambda: [Job([i] * 3, 2) for i in (3, 4)]
    if reason == "warm_cache":
        engine.run(jobs())
    engine.admission_budgets = {core.shape([3, 3], 2): 3}
    engine.admission_budget_hits = 0
    samples = []
    engine.admission_observer = lambda *a: samples.append(a)
    engine.run(jobs())
    assert len(samples) == 1 and samples[0][-1] == 0 and not engine.admission_budget_hits
