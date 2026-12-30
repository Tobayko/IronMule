"""Integrity checks for the graph-free two-mapper observer, using no CUDA device."""

from copy import deepcopy

import numpy as np
import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import dream_dual181 as code
from lab.portable_gpu import dream_sim183 as sim

reader = sim.reader
dual = reader.dual
fixture = sim.fixtures
KEY = sha(b"independent pass")
N = 26


def template():
    return [
        [prefix + "fixture)", grid, block]
        for _ in range(39)
        for prefix, grid, block in reader.pattern(N, 8)
    ]


def pack(key=KEY):
    return fixture.packet(fixture.spare(N, 8), N, 8, key)[1]


def test_dense_map_agreement_is_not_a_stride_witness():
    dst = np.array([9, 0, 17, 7, 8], dtype="<i4")
    assert dual.forward(dst, 8).tolist() == dst.tolist()
    assert dual.forward(dst, 13).tolist() == [14, 0, 27, 7, 13]
    for stride in (True, 7, 4097):
        with pytest.raises(ValueError):
            dual.forward(dst, stride)


def test_refuse_mutated_header_and_stock_before_compilation():
    with pytest.raises(ValueError, match="changed source"):
        code.generate(b"#include <cstdint>", code.HEADER.read_bytes())
    assert sha(code.HEADER.read_bytes()) == code.PIN
    assert code.HOOK.count(b"im181_submit<77>") == 1


def test_down_changes_even_when_old_view_and_both_tile_tables_are_intact():
    pairs = fixture.spare(N, 8)
    base = pack()
    up, down = pairs[-1]
    pairs[-1] = (up, down[8:16] + down[:8] + down[16:])
    bad = fixture.packet(pairs, N, 8, KEY)[1]
    assert base[: -4 * dual.words(N, 8)] == bad[: -4 * dual.words(N, 8)]
    rows = dual.compare(dual.decode(bad, N, 8, KEY))
    assert rows[-1]["table_matches"] and not rows[-1]["scatter_matches"]
    assert sum(r["changed_rows"] for r in rows) == 2
    with pytest.raises(ValueError, match="disagreement"):
        dual.unpack(bad, N, 8, KEY)


def test_common_mode_swap_is_not_observable_without_input_origin():
    pairs = fixture.spare(N, 8)
    p = pairs[0][0]
    q = p[8:16] + p[:8] + p[16:]
    pairs[0] = (q, q)
    changed = fixture.packet(pairs, N, 8, KEY)[1]
    before, after = (dual.unpack(data, N, 8, KEY) for data in (pack(), changed))
    assert before[0]["routing"] != after[0]["routing"] and after[0]["changed_rows"] == 0


def test_wrong_map_direction_rank_or_metadata_fails_before_comparison():
    valid = pack()
    matrix = np.frombuffer(valid, "<i4").reshape(78, -1)
    start = 20 + 4 * (N + 256)
    for slot, col in [
        (1, 0),
        (1, 1),
        (1, 4),
        (1, 8),
        (1, 16),
        (1, 17),
        (1, 18),
        (1, 19),
        (1, 20),
        (1, start),
        (0, start + 8 * N),
        (1, start + 8 * N),
        (77, -1),
    ]:
        corrupt = matrix.copy()
        corrupt[slot, col] ^= 1
        with pytest.raises(ValueError):
            dual.decode(corrupt.tobytes(), N, 8, KEY)
    for raw in (valid[:-4], valid + b"xxxx", matrix[::-1].tobytes()):
        with pytest.raises(ValueError):
            dual.decode(raw, N, 8, KEY)
    with pytest.raises(ValueError):
        dual.decode(valid, N, 8, sha(b"other pass"))


def test_shape_matched_quantizer_replacement_is_rejected():
    seq = template()
    seq[1][0] = seq[1][0].replace("1, true", "0, false")
    with pytest.raises(ValueError, match="chain"):
        reader.layout(seq, N, 8)


def test_controls_carry_neither_snapshot_nor_packet():
    seq = template()

    def raw(b):
        return encode({"traceEvents": sim.generate(seq, N, 8, KEY, b)})

    proof = reader.inspect(raw(False), b"", KEY, N, 8, seq, False)
    assert proof["span_ns"] == sum(proof["partition_ns"].values())
    for data, packet in ((raw(False), pack()), (raw(True), b"")):
        with pytest.raises(ValueError):
            reader.inspect(data, packet, KEY, N, 8, seq, False)


def test_closed_series_rejects_retries_and_changed_pair_orders(monkeypatch):
    seq = template()
    ref = {
        "prompt_sha256": sha(b"fixture"),
        "width": 8,
        "full_shapes": [{"prompt": N, "logits": 1, "decode": 0}],
    }
    monkeypatch.setattr(reader.cov, "inventory", lambda *_: ({}, {"26/1": seq}))
    monkeypatch.setattr(
        reader.cov.routes, "_reference", lambda _: {"waves": {"fixture": ref}}
    )

    def fresh():
        return reader.Series(b"", b"", "fixture", 0, KEY, [KEY])

    def submit(series, role, bad=False):
        key = series.key()
        events = sim.generate(seq, N, 8, key, role == "B")
        pairs = fixture.spare(N, 8)
        if bad:
            pairs.reverse()
        frame = fixture.packet(pairs, N, 8, key)[1] if role == "B" else b""
        series.add(role, encode({"traceEvents": events}), frame)

    s = fresh()
    for role in reader.steps:
        submit(s, role)
    assert s.finish()["device_row_identity"] is None
    with pytest.raises(ValueError):
        s.finish()
    t = fresh()
    for role in reader.steps[:3]:
        submit(t, role)
    with pytest.raises(ValueError, match="unstable witness"):
        submit(t, "B", True)
    with pytest.raises(ValueError, match="closed"):
        submit(t, "B")
    with pytest.raises(ValueError, match="incomplete"):
        fresh().finish()


@pytest.mark.parametrize(
    "fault",
    [
        "lost",
        "stream",
        "thread",
        "correlation",
        "reverse",
        "overlap",
        "ordinal",
        "missing",
        "graph",
        "stale",
    ],
)
def test_raw_edges_cannot_be_hidden_by_an_equal_kernel_count(fault):
    seq = template()
    events = deepcopy(sim.generate(seq, N, 8, KEY, True))
    data = {"traceEvents": events}
    if fault == "lost":
        data["dropped_records"] = 1
    if fault == "stream":
        events[16]["args"]["stream"] += 1
    if fault == "thread":
        events[15]["tid"] += 1
    if fault == "correlation":
        events[15]["args"]["correlation"] += 1
    if fault == "reverse":
        events[15]["ts"] = events[13]["ts"] - 1
    if fault == "overlap":
        events[16]["ts"] = events[14]["ts"]
    if fault == "ordinal":
        events[16]["name"] = events[8]["name"]
    if fault == "missing":
        events.pop(15)
    if fault == "graph":
        events[15]["name"] = "cudaGraphLaunch"
    if fault == "stale":
        events[0]["name"] = reader.PREFIX + sha(b"other")
    with pytest.raises(ValueError):
        reader.inspect(encode(data), pack(), KEY, N, 8, seq, True)
