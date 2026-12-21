"""The CUDA trial policy and process boundaries can be checked without a CUDA device."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ironmule import dream, reduce_codegen, reduction_policy
from ironmule.experience import Memory
from lab.portable_gpu import cuda_dream, reduction_build, reduction_session


def grid():
    return [{"threads": t, "parts": p, "rows": width,
             "us": (260 / t + p / 128) * width}
            for t, p in reduce_codegen.schedules() for width in reduction_policy.WIDTHS]


@pytest.mark.skipif(dream._lib() is None, reason="Rust Dream planner unavailable")
def test_retrain_on_restart_and_veto_replay(tmp_path):
    scope = {"device": "a", "gguf": "abc"}
    mem = Memory(tmp_path / "session")
    calibration = mem.append(cuda_dream.CALIBRATION, scope, {"timings": grid()})
    model_id, model = cuda_dream._plan(mem, scope, calibration)
    assert model["training_rows"] == 90
    assert model["shape"] == [512, 4]
    # The policy is fit to timings, not a fixed preference for a thread count.
    inverted = [dict(r, us=1 / r["us"]) for r in grid()]
    assert reduction_policy.train([inverted])["shape"] != model["shape"]
    data = {"shape": model["shape"], "passed": False, "seconds": .7}
    mem.append(reduction_session.DECISION, dict(scope, binary="one"), data, dependencies=[model_id])
    reopened = Memory(mem.root)
    _, second = cuda_dream._plan(reopened, scope, calibration)
    assert second["shape"] != model["shape"]
    assert second["replay"]["512x4"]["failures"] == 1
    assert second["weights"] == model["weights"]
    alien = dict(scope, device="b")
    with pytest.raises(ValueError, match="no measurements"):
        cuda_dream._plan(reopened, alien, calibration)
    imported = Memory(tmp_path / "foreign")
    imported.import_file(mem.export(tmp_path / "trial.zip"))
    with pytest.raises(ValueError, match="no measurements"):
        cuda_dream._plan(imported, scope, calibration)


@pytest.mark.parametrize("damage", ["missing", "duplicate", "nan", "bool", "zero"])
def test_corrupt_grid_cannot_propose(damage):
    rows = grid()
    if damage == "missing":
        rows.pop()
    elif damage == "duplicate":
        rows[-1] = rows[0]
    else:
        rows[0]["us"] = {"nan": float("nan"), "bool": True, "zero": 0.}[damage]
    with pytest.raises(ValueError):
        reduction_policy.train([rows])


def test_child_timeout_failure_and_credential_isolation(monkeypatch):
    monkeypatch.setenv("SERVICE_PASSWORD", "private")
    code = "import os; print('SERVICE_PASSWORD' in os.environ)"
    assert reduction_build.controlled([sys.executable, "-c", code], timeout=10).strip() == b"False"
    with pytest.raises(subprocess.TimeoutExpired):
        reduction_build.controlled([sys.executable, "-c", "import time; time.sleep(20)"], timeout=.1)
    with pytest.raises(RuntimeError, match="status 5"):
        reduction_build.controlled([sys.executable, "-c", "raise SystemExit(5)"], timeout=10)


def test_pinned_rebuild_rejects_source_change(tmp_path, monkeypatch):
    import os

    original = os.environ.get("IRONMULE_TEST_MODERN_LLAMA_SOURCE")
    if not original:
        pytest.skip("pinned llama.cpp 0.3.38 source not configured")
    for relative in (reduce_codegen.TARGET, reduce_codegen.BUILD, "src/llama-context.cpp", "src/llama-context.h"):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(original) / relative, target)
    calibration = reduction_build._prepare(tmp_path, None)
    generated = reduction_build._prepare(tmp_path, [512, 8])
    assert generated != calibration and generated == reduce_codegen.generate([(512, 8)], default=(512, 8))
    assert reduction_build._prepare(tmp_path, None) == calibration
    with (tmp_path / reduce_codegen.TARGET).open("ab") as f:
        f.write(b"altered")
    with pytest.raises(ValueError, match="unexpected generated"):
        reduction_build._prepare(tmp_path, [512, 8])


@pytest.mark.skipif(dream._lib() is None, reason="Rust Dream planner unavailable")
def test_rollback_updates_dream_and_preserves_audit_dependencies(tmp_path):
    memory = Memory(tmp_path / "session")
    base = {"hardware": "a"}
    calibration = memory.append(cuda_dream.CALIBRATION, base, {"timings": grid()})
    proposal, model = cuda_dream._plan(memory, base, calibration)
    scope = dict(base, shape=model["shape"])
    data = {"shape": model["shape"], "passed": True, "log_ratio": -.1, "seconds": .7}
    outcome = memory.append(reduction_session.DECISION, scope, data, dependencies=[proposal])
    before = memory.backup(tmp_path / "before-withdrawal.zip")
    reduction_session.rollback(memory, scope, outcome, "canary")
    revoked = list(memory.entries(kind=reduction_session.REVOKE))[0]
    _, second = cuda_dream._plan(Memory(memory.root), base, calibration)
    assert second["replay"]["512x4"]["failures"] == 1
    assert second["shape"] != model["shape"]
    latest = list(memory.entries(kind=cuda_dream.PROPOSAL))[-1]
    assert latest["dependencies"] == [calibration, outcome, revoked["id"]]
    with pytest.raises(ValueError, match="no measurements"):
        cuda_dream._plan(memory, base, outcome)
    memory.restore(before)
    _, restored = cuda_dream._plan(Memory(memory.root), base, calibration)
    assert restored["shape"] == second["shape"]
    assert restored["replay"] == second["replay"]
