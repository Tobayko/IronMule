"""Offline corruption and coverage checks for the optional GGML route capture."""
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from lab.portable_gpu import profile_routes as routes


def _fixture(n, width, offset=0):
    # Every row chooses the same eight experts. Rotate their destination ranks.
    ids = np.asarray([8*i+(j+offset) % 8 for j in range(8) for i in range(n)], dtype="<i4")
    seams = (8*n+width-1)//width
    table = np.zeros((seams+256, 4), dtype="<i4")
    for e in range(256):
        low, high = min(e, 8)*n, min(e+1, 8)*n
        while min(low+width, high) > ((low+width-1)//width)*width:
            end = min(low+width, high)
            table[(low+width-1)//width] = [e, low, end, 0]
            low = end
        table[seams+e] = [e, low, high, 0]
    return np.tile(np.r_[table.ravel(), ids], (39, 1))


@pytest.mark.parametrize("n,width", [(26, 8), (31, 8), (62, 8), (110, 8), (298, 16)])
def test_exact_tile_and_destination_round_trip(n, width):
    raw = _fixture(n, width)
    table, ids = routes._batch(raw.tobytes(), n, width)
    assert table.shape == (39, 256+8*n//width, 4)
    assert np.array_equal(ids, raw[:, -8*n:])
    assert np.all(table[:, -256:, 0] == np.arange(256))


@pytest.mark.parametrize("change", ["seam", "tail", "rank", "order", "padding", "partial"])
def test_corrupt_layer_rejected(change):
    rows = _fixture(31, 8)
    if change == "seam":
        rows[18, 2] -= 1
    elif change == "tail":
        rows[31, 31*4] = 3
    elif change == "rank":
        rows[0, -1] = rows[0, -3]
    elif change == "order":
        rows[38, -2:] = rows[38, -2:][::-1]
    elif change == "padding":
        rows[12, 3] = 1
    else:
        rows = rows[:-1]
    with pytest.raises(ValueError):
        routes._batch(rows.tobytes(), 31, 8)


def test_archive_replay_keeps_seed_order_and_rejects_replaced_observation(tmp_path, monkeypatch):
    shapes = [{"prompt": 31, "decode": 0, "logits": 1}]
    waves = {f"{s}-demo": {"width": 8, "full_shapes": shapes} for s in routes.paired_35b.SEEDS}
    monkeypatch.setattr(routes.kernel_profile, "CASES", ("demo",))
    reference = routes.encode({"model": routes.paired_watch.MODEL_SHA256, "profile": routes.PROFILE,
                               "workload": [routes.paired_35b.workload_digest(s) for s in routes.paired_35b.SEEDS],
                               "waves": waves})
    monkeypatch.setattr(routes, "REFERENCE", routes.sha(reference))
    hw = {"gpu": "NVIDIA RTX A6000", "cc": "8.6", "device_sha256": "c"*64, "vram_mib": 46068,
          "cpu": "test", "arch": "test", "driver": "test"}
    objects = {k: "a"*64 for k in ("backend/CUDA", "llama_backend_init", "ggml_init", "ggml_backend_reg_count")}
    data = {k: _fixture(31, 8, i).tobytes() for i, k in enumerate(waves)}
    scope = {"version": routes.VERSION, "hardware": hw, "binary": objects, "model": routes.paired_watch.MODEL_SHA256,
             "workload": [routes.paired_35b.workload_digest(s) for s in routes.paired_35b.SEEDS],
             "reference": routes.REFERENCE, "source": routes.sha(Path(routes.__file__).read_bytes()),
             "oracle": {"matched": 40, "fallback_batches": 3}, "graphs_disabled": True, "serving_authorized": False,
             "performance_evidence": False, "tables_sha256": {k: routes.sha(v) for k, v in data.items()}}
    path = tmp_path / "test.zip"

    def write(observed):
        with ZipFile(path, "w") as z:
            for k, raw in data.items():
                z.writestr(k+".i32", raw)
            z.writestr("scope.json", routes.encode(scope))
            z.writestr("reference.json", reference)
            z.writestr("observed.json", routes.encode(observed))

    write(waves)
    assert routes.load_tables(path)[31].shape == (78, 287, 4)
    assert routes.load_destinations(path)[31][39, 0] == 1
    assert routes.load_destinations(path, seed=44021)[31][0, 0] == 0
    assert routes.load_destinations(path, seed=44117)[31][0, 0] == 1
    with pytest.raises(ValueError, match="filter"):
        routes.load_tables(path, seed=0)
    write({})
    with pytest.raises(ValueError, match="native shapes"):
        routes.audit(path)


def test_failed_capture_restores_both_engine_hooks(monkeypatch):
    def native(*args):
        raise RuntimeError("interrupted native call")

    def run(engine, *args):
        engine._decode_batch(SimpleNamespace(n_tokens=31), [0])

    monkeypatch.setattr(routes.kernel_profile, "_run", run)
    prompts = [[1]*31]
    tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **k: prompts[0])
    engine = SimpleNamespace(_decode_batch=native, observer=None, _clear=lambda: None)
    finished = []
    lib = SimpleNamespace(ironmule_routes_begin=lambda n, j: 1,
                          ironmule_routes_end=lambda buf, count: finished.append(count))
    expected = {"width": 8, "prompt_sha256": routes.sha(routes.encode(prompts)),
                "full_shapes": [{"prompt": 31, "decode": 0, "logits": 1}]}
    with pytest.raises(RuntimeError, match="interrupted"):
        routes._capture(engine, lib, tokenizer, [SimpleNamespace(prompt="test")], None, expected)
    assert engine._decode_batch is native and engine.observer is None
    assert finished == [routes._words(31, 8)*39]
