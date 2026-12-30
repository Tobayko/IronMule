"""Expert selection provenance, disjoint timing and a common-mode failure."""

import struct

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import dream_mirror207 as fixture
from lab.portable_gpu import dream_observe205 as timeline
from lab.portable_gpu import dream_observe206 as build
from lab.portable_gpu import dream_observe207 as observer

KEY = sha(b"independent acquisition")


def template(n=110, j=8):
    up = (timeline.PRODUCER, [(n + 7) // 8, 1, 1], [32, 8, 1])
    tail = (timeline.PRODUCER, [1, 1, 1], [32, 8, 1])
    return [up, *observer.reader.pattern(n, j)] * 39 + [tail]


def test_topk_comes_out_of_the_residual_once():
    seq = template()
    times = [2, 3, 5, 7, 11, 13, 17] * 39 + [19]
    clock = {
        "width": 110,
        "roles": {
            "q4": [[3, 5, 7]] * 39,
            "q5": [[11, 13, 17]] * 39,
            "pre": [[20, 0, 0]],
            "post": [[21, 0, 0]],
        },
        "suffix": [22, 0, 0],
        "other_ns": 39 * 2 + 19 + 23,
        "gap_ns": 29,
        "observer_ns": 31,
        "span_ns": sum(times) + 146,
    }
    profile = timeline.partition(clock, seq, times, 8)
    assert profile["rest_ns"] == {
        "final_selection": 19,
        "other": 23,
        "dense_controls": 63,
        "gaps": 29,
        "observer": 31,
    }
    assert profile["stages_ns"]["selection"] == [2] * 39
    for change in ({"other_ns": 96}, {"gap_ns": 28}, {"observer_ns": 0}):
        with pytest.raises(ValueError, match="overlapping"):
            timeline.partition({**clock, **change}, seq, times, 8)


@pytest.mark.parametrize(
    "fault", ["extra", "missing", "wrong_tail", "wrong_grid", "wrong_variant", "gap"]
)
def test_match_the_actual_producer_and_pruned_layer(fault):
    seq = template()
    if fault == "extra":
        seq.append(seq[0])
    elif fault == "missing":
        seq.pop()
    elif fault == "wrong_tail":
        seq[-1] = seq[0]
    elif fault == "wrong_grid":
        seq[7] = seq[-1]
    elif fault == "gap":
        seq.insert(1, ("unrelated", [1, 1, 1], [1, 1, 1]))
    else:
        seq[0] = (seq[0][0].replace("false", "true"), *seq[0][1:])
    with pytest.raises(ValueError, match="producer"):
        timeline.locate(seq, 110, 8)


@pytest.mark.parametrize("n,j,outputs", [(9, 8, 1), (110, 8, 2), (298, 16, 2)])
def test_two_consistent_consumers_can_both_be_wrong(n, j, outputs):
    pairs, _ = fixture.cases.assignment(n, j)
    picks = [a for a, _ in pairs]
    mirror = fixture.mirror(picks, n, j, outputs, KEY)

    def packet(values):
        return fixture.cases.sim.fixtures.packet([(v, v) for v in values], n, j, KEY)[1]

    assert observer.compare(packet(picks) + mirror, n, j, outputs, KEY) == [
        sha(v) for v in picks
    ]
    changed = picks.copy()
    last = picks[-1]
    changed[-1] = last[:-2] + last[-2:][::-1]
    consumers = packet(changed)
    # Both maps, their scatter and all per-expert frequencies still agree.
    assert len(observer.dual.unpack(consumers, n, j, KEY)) == 39
    with pytest.raises(ValueError, match="producer and consumer differ"):
        observer.compare(consumers + mirror, n, j, outputs, KEY)


@pytest.mark.parametrize(
    "offset,mask",
    [
        (0, 1),
        (4, 1),
        (8, 1),
        (12, 1),
        (16, 1),
        (20, 1),
        (24, 1),
        (28, 1),
        (32, 1),
        (64, 1 << 8),
        (68, 1 << 11),
        (-4, 1 << 20),
        (-4, 1 << 31),
    ],
)
def test_every_word_carries_its_own_destination(offset, mask):
    layers = [bytes(range(8)) * 9] * 39
    raw = bytearray(fixture.mirror(layers, 9, 8, 1, KEY))
    value = struct.unpack_from("<I", raw, offset)[0]
    struct.pack_into("<I", raw, offset, value ^ mask)
    with pytest.raises(ValueError, match="producer identity|misplaced winner"):
        observer.decode(bytes(raw), 9, 8, 1, KEY)


def test_partial_payload_and_duplicate_winner():
    bad = [bytes(range(8)) * 9] * 39
    bad[-1] = bad[-1][:-1] + b"\0"
    with pytest.raises(ValueError, match="duplicate winner"):
        observer.decode(fixture.mirror(bad, 9, 8, 1, KEY), 9, 8, 1, KEY)
    size = observer.geometry(9, 8, 1) + 4 * 78 * observer.dual.words(9, 8)
    for count in (size - 1, size + 1):
        with pytest.raises(ValueError, match="incomplete capture"):
            observer.split(bytes(count), 9, 8, 1)


def test_exact_full_logits_even_if_top_one_is_unchanged():
    raw = struct.pack("<f", 3.0) + bytes(4 * observer.VOCAB - 4)
    changed = raw[:-4] + struct.pack("<f", 0.125)
    assert observer.output(raw, 1) != observer.output(changed, 1)
    for bad in (
        raw[:-4],
        raw + raw,
        raw[:-4] + struct.pack("<f", float("nan")),
        raw[:-4] + struct.pack("<f", float("inf")),
    ):
        with pytest.raises(ValueError, match="logit"):
            observer.output(bad, 1)


def test_unrecognized_kernel_cannot_receive_an_instrumentation_patch():
    assert sha(build.HEADER.read_bytes()) == build.PIN
    with pytest.raises(ValueError, match="changed producer"):
        build.generate(b"mmq", b"unknown", build.HEADER.read_bytes())
    for source in (b"other", b"slot slot"):
        with pytest.raises(ValueError, match="ambiguous"):
            build.replace(source, b"slot", b"hook")
