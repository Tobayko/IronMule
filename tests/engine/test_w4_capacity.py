"""RunPod startup regression: an unpriced full W4 copy can abort tuning."""

import hashlib
import itertools
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from ironmule import ggml_engine as engine
from ironmule import w4_kernels
from ironmule import w4_memory as ram
from ironmule_product import cli, w4_startup
from ironmule_product.errors import InvalidRequest

# Aggregate matrix counts from the pinned Qwen3-32B Q4_K_M tensor directory.
# The token embedding is not a calibrated matmul.
COUNTS = (
    ((12, 1024, 5120), 96),
    ((12, 5120, 8192), 64),
    ((12, 5120, 25600), 32),
    ((12, 8192, 5120), 64),
    ((12, 25600, 5120), 128),
    ((12, 151936, 5120), 1),
    ((14, 1024, 5120), 32),
    ((14, 5120, 25600), 32),
    ((14, 151936, 5120), 1),
)
DENSE = ram.Dense(19762149024, 64, 64, 8, 128, 128, 5120, 25600, 151936, COUNTS)
SHAPES = tuple(s for s, _ in COUNTS if s != (12, 151936, 5120))
# Deliberately sparse test widths. Never fill gaps.
ENTRIES = [
    {"type": t, "N": n, "K": k, "B": b, "variant": 4, "ksplit": 1}
    for t, n, k in SHAPES
    for b in (1, 9, 24)
]
RECORD = {"entries": ENTRIES, "measured": [{"type": 12, "N": 1024, "K": 5120, "B": 19}]}
TABLE = w4_kernels.table_lines(RECORD).encode()
TOTAL = 46068 << 20


def plan(table=TABLE, **changes):
    options = {
        "free": 44 << 30,
        "total": TOTAL,
        "width": 8,
        "context": 2048,
        "physical": 8192,
    }
    return ram.plan(DENSE, table, **(options | changes))


def test_changed_capacity_and_exact_shape_exposure():
    p = plan()
    r = p.record
    assert r["initial_repack"] == 19596984320
    assert TOTAL - DENSE.model_bytes - r["initial_repack"] - r["kv"] == 356731232
    assert r["mode"] == "partial" and r["retained_shapes"] == 5
    assert p.repack == 9196011520 and p.physical == 512 and p.max_width == 16
    assert p.extra_bytes == p.repack + p.workspace
    new = p.dispatch.splitlines()
    kept = {tuple(map(int, line.split()[:3])) for line in new}
    assert new == [
        line for line in TABLE.splitlines() if tuple(map(int, line.split()[:3])) in kept
    ]
    assert not any(line.startswith(b"12 1024 5120 19 ") for line in new)
    # Compare every feasible subset, computed independently from the native tile sizes.
    price = [
        ((n + 15) // 16)
        * (k // 256)
        * (2304 if t == 12 else 3584)
        * dict(COUNTS)[(t, n, k)]
        for t, n, k in SHAPES
    ]
    high = r["free_bucket"] - r["reserve"] - DENSE.model_bytes - r["kv"] - p.workspace
    assert p.repack == max(
        s for s in map(sum, itertools.product(*((0, b) for b in price))) if s <= high
    )
    assert plan(free=34 << 30).dispatch == b""
    assert plan(extra=12 << 30).record["mode"] == "stock"
    assert plan(context=8192).record["mode"] == "stock"
    big = plan(free=79 << 30, total=80 << 30)
    assert big.dispatch == TABLE and big.physical == 8192
    assert (
        plan(physical=256, max_width=4).physical == 256
        and plan(max_width=4).max_width == 4
    )
    assert DENSE.kv(2049, 8, 4) == DENSE.kv(2304, 8, 4)


def test_capacity_is_monotone_and_input_errors_fail_closed():
    # Ignore busy allocator fluctuations inside a GiB bucket.
    assert plan(free=(44 << 30) + 1) == plan()
    sizes = [plan(free=gib << 30).repack for gib in range(20, 45)]
    assert sizes == sorted(sizes)
    for raw in (
        b"",
        TABLE[:-1],
        TABLE + TABLE.splitlines(keepends=True)[0],
        TABLE + b"12 1 1 1 1 1\n",
        TABLE + b"12 1024 5120 33 0 1\n",
        TABLE + b"12 1024 5120 0 0 1\n",
        TABLE + b"\x00\n",
    ):
        with pytest.raises(ValueError):
            plan(raw)
    for changes in (
        {"free": True},
        {"context": -2},
        {"free": TOTAL + 1},
        {"extra": -1},
    ):
        with pytest.raises(ValueError):
            plan(**changes)


def test_table_is_immutable_and_reuse_rejects_replacement(tmp_path):
    p = plan()
    path = ram.install(tmp_path, p)
    assert path.read_bytes() == p.dispatch
    assert ram.install(tmp_path, p).stat().st_ino == path.stat().st_ino
    path.chmod(0o600)
    path.write_bytes(TABLE)
    with pytest.raises(ValueError):
        ram.install(tmp_path, p)
    path.unlink()
    parent = tmp_path / "valid"
    parent.write_bytes(p.dispatch)
    path.symlink_to(parent)
    with pytest.raises(ValueError):
        ram.install(tmp_path, p)
    assert parent.read_bytes() == p.dispatch


def configured(monkeypatch, root):
    for k in (
        *w4_startup.TRACKED,
        "IRONMULE_W4_MEMORY",
        "IRONMULE_GGML_SEQS",
        "IRONMULE_MQ1",
        "IRONMULE_KG5",
        "IRONMULE_GGML_REDUCTION_TRIAL",
        "IRONMULE_GGML_PACK_TOKENS",
        "IRONMULE_W4_SPLIT64",
    ):
        monkeypatch.setenv(k, "")
        monkeypatch.delenv(k)
    library = root / "kernel.so"
    table = root / "dispatch.table"
    model = root / "file.gguf"
    library.write_bytes(b"identity test, never loaded")
    table.write_bytes(TABLE)
    model.write_bytes(b"identity test")
    fp = {
        "cc": "86",
        "devices": [{"uuid": "fixture1", "cc": "86"}],
        "driver": "d",
        "nvcc": "c",
    }
    monkeypatch.setattr(w4_kernels, "fingerprint", lambda: fp)
    entries = [{**entry, "rc": 0, "us": 4.0, "rel_err": 0.003} for entry in ENTRIES]
    rounds = [{**entry, "round": i, "us": 3 + i} for entry in entries for i in range(3)]
    rounds.append(
        {
            **RECORD["measured"][0],
            "variant": 4,
            "ksplit": 1,
            "round": 0,
            "rc": 1,
            "us": None,
            "rel_err": None,
        }
    )
    saved = {
        "table": hashlib.sha256(TABLE).hexdigest(),
        "binary": engine.file_sha256(str(library)),
        "binding": {
            "fp": fp,
            "gguf": engine.file_sha256(str(model)),
            "src": w4_kernels.source_digest(),
            "tuner": engine.file_sha256(w4_kernels.__file__),
            "mq1": False,
            "v": w4_kernels.VERSION,
        },
        "outcome": "built",
        "measurement": {
            "fingerprint": fp,
            "version": w4_kernels.VERSION,
            "error_bound": w4_kernels.ERROR_BOUND,
            "entries": entries,
            "measured": rounds,
        },
    }
    saved["sha256"] = w4_kernels._record_digest(saved)
    (root / "measurement.json").write_text(json.dumps(saved))
    for k, v in {
        "IRONMULE_KG_LIB": str(library),
        "IRONMULE_W4_TABLE": str(table),
        "IRONMULE_GGML_PACK": "1",
        "IRONMULE_GGML_UBATCH": "8192",
        "IRONMULE_CUDA_GRAPHS_ROWS": "32",
    }.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(ram, "read_model", lambda path: DENSE)
    monkeypatch.setattr(engine, "gpu_memory_bytes", lambda: (44 << 30, TOTAL))
    monkeypatch.setattr(engine, "SEQ_CTX", 2048)
    monkeypatch.setattr(engine, "SEQS", 8)
    return model, table, library


@pytest.mark.parametrize("stock", [False, True])
def test_cli_binds_the_actual_gate_width_and_worker_not_a_requested_library(
    tmp_path, monkeypatch, stock
):
    from ironmule import ggml_binary, ggml_gate_diagnostics

    model, table, library = configured(monkeypatch, tmp_path)
    assert w4_startup.prepare(model, tmp_path, managed=False) is None
    monkeypatch.setenv("IRONMULE_W4_MEMORY", "auto")
    monkeypatch.setattr(engine, "available", lambda: None)
    monkeypatch.setattr(engine, "gpu_layers", lambda: 999)
    monkeypatch.setattr(engine, "cuda_kernel_device", lambda: True)
    monkeypatch.setattr(ggml_binary, "cuda_kg1_hook", lambda: True)
    before = os.environ.copy()
    calls = []

    def gate(*a, **kw):
        first = not calls
        calls.append(os.environ.get("IRONMULE_KG_LIB"))
        if first:
            assert (
                os.environ["IRONMULE_GGML_UBATCH"] == "512"
                and Path(os.environ["IRONMULE_W4_TABLE"]).read_bytes()
                == plan().dispatch
            )
            if stock:
                return {
                    "passes": False,
                    "diagnostic": ggml_gate_diagnostics.make(
                        "tuning", "out_of_memory", status=-6
                    ),
                }
        else:
            assert not os.environ.get("IRONMULE_KG_LIB")
            assert all(os.environ[k] == v for k, v in w4_startup.STOCK.items())
        return {"passes": True, "settings": {"flash_attn": True}}

    def choose(*a, **kw):
        assert kw["extra_bytes"] == (0 if stock else plan().extra_bytes)
        assert os.environ.get("IRONMULE_GGML_MAX_SEQS") == (None if stock else "16")
        return {"sequences": 8}

    monkeypatch.setattr(engine, "gate", gate)
    monkeypatch.setattr(engine, "choose_sequences", choose)
    args = SimpleNamespace(
        agent="on", gguf=model, draft_gguf=None, speculate="off", model=None
    )
    config = cli._local_ggml_options(
        args, SimpleNamespace(snapshot_path=model), SimpleNamespace(root=tmp_path)
    )
    assert os.environ.copy() == before and table.read_bytes() == TABLE
    assert calls == ([str(library), None] if stock else [str(library)])
    spec = config["ggml_gate"]["w4_memory"]
    assert spec["proposal"]["mode"] == "partial"
    assert bool(spec["library"]) is not stock
    for k, v in config["ggml_worker_env"].items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("IRONMULE_KG_LIB", config["ggml_kernel_library"])
    w4_startup.verify(spec, model)
    with monkeypatch.context() as env:
        env.setenv("IRONMULE_GGML_UBATCH", "8192")
        with pytest.raises(InvalidRequest):
            w4_startup.verify(spec, model)
    with monkeypatch.context() as env:
        env.setenv("IRONMULE_W4_TABLE", str(table))
        with pytest.raises(InvalidRequest):
            w4_startup.verify(spec, model)
    model.write_bytes(b"someone else's weights")
    with pytest.raises(InvalidRequest):
        w4_startup.verify(spec, model)


def test_managed_plan_rejects_mismatched_library_without_regenerating(
    tmp_path, monkeypatch
):
    model, _, library = configured(monkeypatch, tmp_path)
    library.write_bytes(b"tampered")
    spec = w4_startup.prepare(model, tmp_path, managed=True)
    assert spec["proposal"]["mode"] == "stock"
    assert not os.getenv("IRONMULE_KG_LIB") and os.environ["IRONMULE_W4"] == "0"
    w4_startup.verify(spec, model)


def test_observation_is_separate_from_capacity_and_never_loads_a_library(monkeypatch):
    import ctypes

    class Counter:
        def __call__(self):
            return self.value

    counter = Counter()
    counter.value = 0
    spec = {"library": "name", "proposal": {"repack": 8192}}
    calls = []

    def loaded(path, *, mode):
        calls.append((path, mode))
        return SimpleNamespace(im_w4_repacked_bytes=counter)

    monkeypatch.setattr(os, "RTLD_NOLOAD", 4, raising=False)
    monkeypatch.setattr(os, "RTLD_NOW", 2, raising=False)
    monkeypatch.setenv("IRONMULE_KG_LIB", "pinned.so")
    monkeypatch.setattr(ctypes, "CDLL", loaded)
    assert w4_startup.observed(None) is None and not calls
    assert w4_startup.observed(spec) == 0 and calls == [("pinned.so", 6)]
    counter.value = 8192
    assert w4_startup.observed(spec) == 8192 and counter.restype is ctypes.c_size_t
    counter.value = 8193
    with pytest.raises(InvalidRequest, match="exceed"):
        w4_startup.observed(spec)
    monkeypatch.setattr(ctypes, "CDLL", lambda *a, **kw: object())
    assert w4_startup.observed(spec) is None


def test_worker_rechecks_the_plan_before_loading_weights(tmp_path, monkeypatch):
    from ironmule_product.ggml_bridge import GgmlBridge

    model, _, library = configured(monkeypatch, tmp_path)
    spec = w4_startup.prepare(model, tmp_path, managed=True)
    assert spec["library"]
    monkeypatch.setattr(
        engine,
        "GgmlEngine",
        lambda *a, **kw: pytest.fail("unverified dispatch reached the model"),
    )

    def start(plan):
        GgmlBridge(str(model), None, speculate=False, gate={"w4_memory": plan})

    with pytest.raises(InvalidRequest, match="missing"):
        start(None)
    with pytest.raises(InvalidRequest, match="changed"):
        start({**spec, "library": None})
    library.write_bytes(b"corrupt")
    with pytest.raises(InvalidRequest, match="changed"):
        start(spec)


def test_other_device_requires_local_qualification_at_each_process_boundary(
    tmp_path, monkeypatch
):
    model, _, _ = configured(monkeypatch, tmp_path)
    spec = w4_startup.prepare(model, tmp_path, managed=True)
    assert spec["library"]
    fp = w4_kernels.fingerprint()
    # Same product type and CC, different physical device, after qualification.
    fp["devices"][0]["uuid"] = "fixture2"
    with pytest.raises(InvalidRequest, match="hardware"):
        w4_startup.verify(spec, model)
    model, _, _ = configured(monkeypatch, tmp_path)
    w4_kernels.fingerprint()["nvcc"] = "other"
    fallback = w4_startup.prepare(model, tmp_path, managed=True)
    assert fallback["library"] is None and not os.getenv("IRONMULE_W4_TABLE")


@pytest.mark.parametrize(
    "cause", ("missing", "duplicate", "cost", "error", "reorder", "digest")
)
def test_decline_corrupt_numerical_evidence_even_with_new_checksum(
    tmp_path, monkeypatch, cause
):
    model, _, _ = configured(monkeypatch, tmp_path)
    path = tmp_path / "measurement.json"
    saved = json.loads(path.read_bytes())
    del saved["sha256"]
    record = saved["measurement"]
    rows = record["measured"]
    if cause == "missing":
        rows.pop(0)
    elif cause == "duplicate":
        rows.append(rows[1])
    elif cause == "cost":
        record["entries"][0]["us"] *= 0.9
    elif cause == "error":
        rows[1]["rel_err"] = record["entries"][0]["rel_err"] = (
            w4_kernels.ERROR_BOUND + 1e-8
        )
    elif cause == "reorder":
        rows[1], rows[2] = rows[2], rows[1]
    else:
        record["fingerprint"]["devices"][0]["uuid"] = "wrong"
    saved["sha256"] = w4_kernels._record_digest(saved)
    path.write_text(json.dumps(saved))
    fallback = w4_startup.prepare(model, tmp_path, managed=True)
    assert fallback["proposal"]["mode"] == "stock"
    assert fallback["library"] is None and not os.getenv("IRONMULE_W4_TABLE")


def test_no_profile_survives_two_tuning_ooms(tmp_path, monkeypatch):
    from ironmule import ggml_binary, ggml_gate_diagnostics

    model, source, lib = configured(monkeypatch, tmp_path)
    monkeypatch.setenv("IRONMULE_W4_MEMORY", "auto")
    monkeypatch.setattr(engine, "available", lambda: None)
    monkeypatch.setattr(engine, "gpu_layers", lambda: 999)
    monkeypatch.setattr(engine, "cuda_kernel_device", lambda: True)
    monkeypatch.setattr(ggml_binary, "cuda_kg1_hook", lambda: True)
    attempts = []

    def reject(*a, **kw):
        attempts.append(
            (
                os.getenv("IRONMULE_KG_LIB"),
                os.getenv("IRONMULE_GGML_PACK"),
                os.getenv("IRONMULE_W4"),
            )
        )
        return {
            "passes": False,
            "diagnostic": ggml_gate_diagnostics.make(
                "tuning", "out_of_memory", status=-6
            ),
        }

    monkeypatch.setattr(engine, "gate", reject)
    monkeypatch.setattr(
        engine, "choose_sequences", lambda *a, **kw: pytest.fail("unqualified width")
    )
    args = SimpleNamespace(
        agent="on", gguf=model, draft_gguf=None, speculate="off", model=None
    )
    before = os.environ.copy()
    with pytest.raises(InvalidRequest, match="tuning: out_of_memory"):
        cli._local_ggml_options(
            args, SimpleNamespace(snapshot_path=model), SimpleNamespace(root=tmp_path)
        )
    assert os.environ.copy() == before and source.read_bytes() == TABLE
    assert attempts == [(str(lib), "1", None), (None, "0", "0")]


def test_repeatable_binding_is_stable_across_observed_buckets_but_rejects_a_shortfall(
    tmp_path, monkeypatch
):
    from ironmule import ggml_binary

    model, source, lib = configured(monkeypatch, tmp_path)
    monkeypatch.setenv("IRONMULE_W4_MEMORY", "repeatable")
    monkeypatch.setattr(engine, "available", lambda: None)
    monkeypatch.setattr(engine, "gpu_layers", lambda: 999)
    monkeypatch.setattr(engine, "cuda_kernel_device", lambda: True)
    monkeypatch.setattr(ggml_binary, "cuda_kg1_hook", lambda: True)
    args = SimpleNamespace(
        agent="on", gguf=model, draft_gguf=None, speculate="off", model=None
    )
    before = os.environ.copy()
    actions = []

    def gate(*a, **kw):
        actions.append(
            ("gate", os.environ[w4_startup.MARKER], os.environ["IRONMULE_W4_TABLE"])
        )
        assert os.environ["IRONMULE_KG_LIB"] == str(lib)
        return {"passes": True, "settings": {"flash_attn": True}}

    def width(*a, **kw):
        actions.append(("width", kw["extra_bytes"]))
        return {"sequences": 16}

    monkeypatch.setattr(engine, "gate", gate)
    monkeypatch.setattr(engine, "choose_sequences", width)

    def start(free):
        monkeypatch.setattr(engine, "gpu_memory_bytes", lambda: (free, TOTAL))
        return cli._local_ggml_options(
            args, SimpleNamespace(snapshot_path=model), SimpleNamespace(root=tmp_path)
        )

    records = []
    for free in [44 << 30, (44 << 30) - 1, 42 << 30]:
        config = start(free)
        launch = config["ggml_gate"]
        assert launch["w4_capacity"] == {
            "policy": "repeatable",
            "ceiling": 42 << 30,
            "observed_bucket": free // ram.GIB * ram.GIB,
        }
        records.append(launch["w4_memory"])
        assert os.environ.copy() == before and source.read_bytes() == TABLE
    assert actions[:2] == actions[2:4] == actions[4:]
    assert records[0] == records[1] == records[2]
    assert records[0]["proposal"]["free_bucket"] == 42 << 30
    with pytest.raises(InvalidRequest, match="repeatable W4 capacity"):
        start((42 << 30) - 1)
    assert len(actions) == 6 and os.environ.copy() == before
    for k, v in config["ggml_worker_env"].items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("IRONMULE_KG_LIB", config["ggml_kernel_library"])
    w4_startup.verify(records[0], model)
    monkeypatch.setenv("IRONMULE_W4_MEMORY", "auto")
    with pytest.raises(InvalidRequest):
        w4_startup.verify(records[0], model)


def test_repeatable_comparison_stops_instead_of_qualifying_a_different_engine(
    tmp_path, monkeypatch
):
    from ironmule import ggml_gate_diagnostics

    model, _, lib = configured(monkeypatch, tmp_path)
    monkeypatch.setenv("IRONMULE_W4_MEMORY", "repeatable")
    attempted = []

    def fail(*a, **kw):
        attempted.append(os.environ.get("IRONMULE_KG_LIB"))
        return {
            "passes": False,
            "diagnostic": ggml_gate_diagnostics.make(
                "tuning", "out_of_memory", status=-6
            ),
        }

    monkeypatch.setattr(engine, "gate", fail)
    with pytest.raises(InvalidRequest, match="tuning: out_of_memory"):
        cli._qualify_ggml_kernels(model, model, tmp_path)
    assert attempted == [str(lib)]
    lib.write_bytes(b"replaced")
    with pytest.raises(InvalidRequest, match="repeatable W4 capacity"):
        w4_startup.prepare(model, tmp_path, managed=False)


def test_only_authenticated_startup_checks_may_cross_private_comparison_roots(
    tmp_path, monkeypatch
):
    from ironmule import ggml_binary
    from ironmule_product.errors import StateError

    model, _, _ = configured(monkeypatch, tmp_path)
    parent = tmp_path / "session"
    parent.mkdir(mode=0o700)
    a, b = [parent / k for k in ("first", "second")]
    for p in (a, b):
        p.mkdir(mode=0o700)
    (a / "agent.json").write_text("private history")
    monkeypatch.delenv("IRONMULE_W4_SHARED_CHECKS", raising=False)
    assert w4_startup.qualification_root(a) == a
    monkeypatch.setenv("IRONMULE_W4_SHARED_CHECKS", "1")
    with pytest.raises(InvalidRequest):
        w4_startup.qualification_root(a)
    monkeypatch.setenv("IRONMULE_W4_MEMORY", "repeatable")
    parent.chmod(0o750)
    with pytest.raises(StateError):
        w4_startup.qualification_root(a)
    parent.chmod(0o700)
    output = parent / ".w4-qualification"
    output.symlink_to(a)
    with pytest.raises(StateError):
        w4_startup.qualification_root(b)
    output.unlink()
    assert (
        w4_startup.qualification_root(a) == w4_startup.qualification_root(b) == output
    )
    with pytest.raises(InvalidRequest):
        w4_startup.qualification_root(output)
    monkeypatch.setattr(engine, "available", lambda: None)
    monkeypatch.setattr(engine, "gpu_layers", lambda: 999)
    monkeypatch.setattr(engine, "cuda_kernel_device", lambda: True)
    monkeypatch.setattr(ggml_binary, "cuda_kg1_hook", lambda: True)
    paths = []
    histories = []

    def gate(*a, **kw):
        paths.append(kw["cache"])
        return {"passes": True, "settings": {"flash_attn": True}}

    def width(*a, **kw):
        paths.append(kw["cache"])
        histories.append(kw["experience_root"])
        return {"sequences": 16}

    monkeypatch.setattr(engine, "gate", gate)
    monkeypatch.setattr(engine, "choose_sequences", width)
    args = SimpleNamespace(
        agent="on", gguf=model, draft_gguf=None, speculate="off", model=None
    )
    seen = []
    for root in (a, b):
        config = cli._local_ggml_options(
            args, SimpleNamespace(snapshot_path=model), SimpleNamespace(root=root)
        )
        seen.append(config["ggml_worker_env"])
        assert config["ggml_gate"]["admission_state_root"] == str(root)
    assert seen[0] == seen[1] and paths == [output / "ggml-gate"] * 4
    assert histories == [a, b]
    assert (a / "agent.json").read_text() == "private history"
    assert not (output / "agent.json").exists() and not (b / "agent.json").exists()
    assert Path(seen[0]["IRONMULE_W4_TABLE"]).parent == output / "w4-plans"
