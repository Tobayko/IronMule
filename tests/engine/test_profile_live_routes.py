"""CPU checks for the eight-way routed broadcast probe. No serving authority."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from lab.portable_gpu import profile_live_routes as g


def reference(n):
    picks = g.inputs(n)
    tables = np.full((39, 256 + n, 4), -1, dtype="<i4")
    dest = np.empty((39, 8 * n), dtype="<i4")
    inverse = np.empty_like(dest)
    for layer, labels in enumerate(picks):
        col = 0
        for expert in range(256):
            matches = np.flatnonzero(labels.ravel() == expert)
            end = col + len(matches)
            dest[layer, col:end] = matches
            inverse[layer, matches] = np.arange(col, end)
            # Assign by the only multiple of eight in the covered interval.
            # An interval with no multiple belongs in the expert's tail.
            tables[layer, n + expert] = [expert, end, end, 0]
            while col < end:
                stop = min(col + 8, end)
                multiples = [k // 8 for k in range(col, stop) if k % 8 == 0]
                idx = multiples[0] if multiples else n + expert
                tables[layer, idx] = [expert, col, stop, 0]
                col = stop
    return picks, tables, dest, inverse


def test_singleton_last_vector_and_all_empty_expert_endpoints():
    values = reference(29)
    report = g.validate(29, *values)
    table = values[1][0]
    assert np.array_equal(table[29 + 232 :, 0], np.arange(232, 256))
    assert np.all(table[29 + 232 :, 1:3] == 232)
    assert np.count_nonzero(table[:, 2] - table[:, 1]) == 232
    assert np.max(table[:, 2] - table[:, 1]) == 1
    assert np.all(table[:29, 1] == np.arange(0, 232, 8))
    assert tuple(table[29 + 231]) == (231, 231, 232, 0)
    assert report["offsets"] == list(range(8))
    assert report["by_width"] == [7510, 1935, 736, 192, 153, 55, 12, 70, 452]


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("other experts", "expert identity"),
        ("rank", "destination rank"),
        ("inverse", "inverse rank"),
        ("seam", "seam"),
        ("tail", "seam"),
        ("padding", "padding"),
        ("repeated", "top eight"),
        ("outside", "top eight"),
    ],
)
def test_valid_permutation_alone_is_insufficient(change, error):
    picks, table, dest, inverse = reference(29)
    if change == "other experts":
        # Both maps have the same valid destination order, different owners.
        picks[1] = picks[2]
    elif change == "rank":
        dest[0, :2] = [1, 0]
        inverse[0, :2] = [1, 0]
    elif change == "inverse":
        inverse[38, -1] = inverse[38, -2]
    elif change == "seam":
        table[0, [0, 1]] = table[0, [1, 0]]
    elif change == "tail":
        table[0, -1, 1] = 231
    elif change == "padding":
        table[0, -1, 3] = 1
    elif change == "repeated":
        picks[0, 0, 1] = picks[0, 0, 0]
    elif change == "outside":
        picks[38, -1, -1] = 256
    if change in {"rank", "inverse", "other experts"}:
        g.routes._validate(table, dest, 29, 8)
    with pytest.raises(ValueError, match=error):
        g.validate(29, picks, table, dest, inverse)


def test_build_keeps_veto_and_source_boundaries(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="live Y"):
        g.specialize(b"other parent")
    monkeypatch.setattr(
        g.live,
        "replay",
        lambda *a: {
            "hypothesis": g.live.MODE,
            "serving_authorized": True,
            "g2": False,
            "device_measurements": 0,
        },
    )
    with pytest.raises(ValueError, match="diagnosis"):
        g.build(None, None, None, None, None, tmp_path / "attempt")
    assert not (tmp_path / "attempt").exists()
    root = tmp_path / "ggml/src/ggml-cuda"
    root.mkdir(parents=True)
    (root / next(iter(g.PINS))).write_bytes(b"edited")
    with pytest.raises(ValueError, match="producer source"):
        g._sources(tmp_path)


def test_pinned_cpp_mapper_matches_python_and_catches_reused_frames(
    monkeypatch, tmp_path
):
    path = os.environ.get("IRONMULE_TEST_MODERN_LLAMA_SOURCE")
    compiler = shutil.which("c++")
    if not path or not compiler:
        pytest.skip("requires a C++ compiler and the pinned GGML source tree")
    # Only the offline harness is exercised here. The real build separately
    # requires the original raw replay, eleven-grid overlay and sanitizers.
    monkeypatch.setattr(g.live.profile_panel, "LENGTHS", g.profile_feedback.ROWS)
    sources = g._sources(Path(path))
    original = g.profile_fixed.generate(sources["mmq.cuh"].encode())
    parent = g.live.specialize(g.profile_y_copy.specialize(original))
    header = g.specialize(parent)
    assert header.count(g._EXTRA.encode()) == 1
    assert header.replace(g._EXTRA.encode(), b"") == parent
    with pytest.raises(ValueError, match="guarded header"):
        g._instrument(sources, parent)
    with pytest.raises(ValueError, match="instrumentation"):
        g._instrument(
            {
                **sources,
                "mmid.cu": sources["mmid.cu"].replace(
                    "iex_used << 22", "iex_used << 21"
                ),
            },
            header,
        )
    code = g._instrument(sources, header)
    (tmp_path / "routes.cpp").write_bytes(code)
    g.layout_lab._run(
        [Path(compiler).resolve(), "-std=c++17", "-O2", "routes.cpp", "-o", "routes"],
        tmp_path,
    )
    payload = b"".join(g.inputs(n).tobytes() for n in g.profile_feedback.ROWS)
    raw = g.layout_lab._run([tmp_path / "routes"], tmp_path, payload=payload)
    reports = g.audit(raw)
    assert sum(r["slots"] for r in reports) == 161304
    size = 4 * (g.routes._words(29, 8) + 232)
    last = np.frombuffer(raw[-39 * size :], "<i4").reshape(39, -1)
    _, table, dest, inverse = reference(29)
    assert np.array_equal(last, np.column_stack((table.reshape(39, -1), dest, inverse)))
    with pytest.raises(ValueError):
        g.audit(raw[:-size] + raw[-2 * size : -size])
    with pytest.raises(ValueError):
        g.audit(raw[:-1])
    with pytest.raises(ValueError, match="trailing"):
        g.audit(raw + b"\x00")
