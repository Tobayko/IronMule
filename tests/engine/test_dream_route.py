"""No inference, compilation or GPU. Exercise only V84's rejection boundaries."""

import ctypes as C
from copy import deepcopy

import numpy as np
import pytest

from lab.portable_gpu import dream_route_hypothesis as hypothesis
from lab.portable_gpu import dream_route_recovery as recovery

diag = recovery.diagnosis
counter = diag.experiment
trace = recovery.c.trace


def test_id_stride_ignores_padding_reads_second_row_and_rejects_reuse():
    buf = (C.c_int32 * 512)(*([-95] * 512))
    buf[:8] = list(range(8))
    buf[256:264] = list(range(255, 247, -1))
    value = trace.Tensor()
    value.kind = 26
    value.ne[:] = [8, 2, 1, 1]
    value.nb[:] = [4, 1024, 2048, 2048]
    value.data = C.addressof(buf)
    assert trace.read_ids(value).tolist() == [list(range(8)), list(range(255, 247, -1))]
    buf[263] = 255
    with pytest.raises(ValueError, match="expert"):
        trace.read_ids(value)
    value.nb[1] = 32
    with pytest.raises(ValueError, match="layout"):
        trace.read_ids(value)


@pytest.mark.parametrize("stage", trace.PROJECT)
def test_projection_order_matters_even_if_membership_is_identical(stage):
    ids = np.tile(np.arange(8, dtype=np.int32), (2, 1))
    row = {k: np.zeros(1) for k in trace.SHAPES}
    row.update({k + "_ids": ids for k in trace.PROJECT})
    row["topk"] = ids
    row[stage + "_ids"] = ids[:, ::-1]
    with pytest.raises(ValueError, match="divergent " + stage):
        trace.review(row)


def test_overlaps_include_misaligned_positions_and_require_unique_ids():
    row = {"ids": [list(range(8)), [1, 2, 3, 4, 5, 6, 7, 0]]}
    overlap = hypothesis._overlap([row] * 4)
    assert overlap == {"shared": [8] * 4, "same_rank": [0] * 4}
    row["ids"][1][0] = 7
    with pytest.raises(ValueError):
        hypothesis._overlap([row] * 4)


def test_protocol_fails_even_one_tie_or_wrong_direction():
    seed = 44021
    key = (seed, "tail2", 0)
    z = {"shared": [0] * 4, "same_rank": [0] * 4}
    obs = {"q4": [2, 1, 0, -3], "q5": [1, 1, 1, -4]}
    inputs = {key: z, (seed, "copy2", 0): z}
    record = hypothesis._contrast(inputs, key, obs)
    assert not record["passed"] and record["failures"] == {
        "copy_shared_excess": "tie",
        "q4_delta_ns": "tie",
        "q5_delta_ns": "negative",
    }


def test_derangement_keeps_overlap_and_replacement_keeps_aligned():
    a = [0, 3, 17, 84, 255, 1, 22, 32]
    b = [0, 84, 3, 4, 1, 8, 7, 32]
    o, r, c = counter.aliases([a, b])
    assert len(set(o[0]) & set(o[1])) == len(set(c[0]) & set(c[1])) == 5
    assert set(r[0]) & set(r[1]) == {0, 32}
    assert [i for i in range(8) if r[1][i] != b[i]] == [1, 2, 4]
    assert len(set(r[1])) == 8 and not (set(r[1]) - set(b)) & set(a)


def fixture():
    samples = []
    results = []
    for seed, wave, step in recovery.c.keys("observe"):
        layers = []
        for i in range(4):
            ids = [
                list(range(8)),
                list(range(8 if i == 0 else 0, 16 if i == 0 else 8))[::-1],
            ]
            stages = {k: ["a", "b"] for k in ("gate", "up", "swiglu", "down")}
            layers.append({"ids": ids, "stages": stages})
            results.append(
                {
                    "seed": seed,
                    "wave": wave,
                    "step": step,
                    "block": i,
                    "ids": counter.aliases(ids),
                    "outputs": deepcopy(stages),
                    "ns": [[10, 100 if i else 10, 10] for _ in range(6)],
                }
            )
        samples.append({"seed": seed, "wave": wave, "step": step, "layers": layers})
    return results, samples


def test_any_intermediate_mismatch_discards_all_timings():
    results, samples = fixture()
    assert counter.score(results, samples)["supported"]
    results[39]["outputs"]["down"][0] = "changed"
    bad = counter.score(results, samples)
    assert (
        bad["mismatches"] == [[39, "down"]]
        and bad["timing"] is None
        and not bad["eligible"]
    )
    assert diag.select(bad, "") is None


@pytest.mark.parametrize("fault", ["timing", "rank", "duplicate", "clock"])
def test_no_silent_repair_of_native_controls(fault):
    results, samples = fixture()
    if fault == "timing":
        results[0]["ns"].pop()
    if fault == "rank":
        results[1]["ids"][1][1][0] = 255
    if fault == "duplicate":
        results[-1] = results[0]
    if fault == "clock":
        results[1]["ns"][2][1] = True
    with pytest.raises(ValueError):
        counter.score(results, samples)


def test_repacked_success_cannot_enable_timing_or_service():
    results, samples = fixture()
    for r in results:
        r["ns"] = [[0] * 3] * 6
    report = recovery.audit(results, samples)
    assert report["layout_explains_mismatch"] and report["original_veto_retained"]
    assert not report["timing_eligible"] and not any(
        report[k] for k in recovery.p.plan.DENY
    )
    results[0]["ns"][0][0] = 123
    with pytest.raises(ValueError, match="untimed"):
        recovery.audit(results, samples)


def test_no_repack_recommendation_without_complete_layout_evidence():
    result = {"eligible": False, "mismatches": [[0, "gate"]]}
    layout = [
        f"repack tensor blk.{i}.ffn_{k}_exps.weight with q4_K_8x8"
        for i in range(4)
        for k in ("gate", "up")
    ]
    assert diag.select(result, "\n".join(layout * 2)) is None
    proposal = diag.select(result, "\n".join(layout * 3))
    assert (
        proposal["max_workers"] == 1
        and not proposal["timing_eligible"]
        and not proposal["repeat"]
    )


def test_private_worker_rejects_foreign_model_and_symlink(tmp_path):
    p = tmp_path / "model.gguf"
    p.write_bytes(b"GGUF")
    link = tmp_path / "linked.gguf"
    link.symlink_to(p)
    for path in (p, link):
        with pytest.raises(ValueError):
            trace.data.validate(path)


def test_instability_or_unmatched_anchor_blocks_companion_inference():
    from lab.portable_gpu import dream_route_lesson as lesson

    pair = lesson.cohort
    index = {}
    samples = []
    for seed in trace.data.SEEDS:
        for i, k in enumerate(pair.CELLS + pair.CELLS[::-1]):
            for step in (0, 1):
                ids = list(range(8))
                index[seed, step] = {
                    "logits": ["a", "z"],
                    "layers": [{"ids": [ids, ids]}] * 4,
                }
                points = {
                    k: {"sha256": "a", "changed": 0, "max_abs": 0.0}
                    for k in (*pair.POINTS, "logits")
                }
                samples.append(
                    {
                        "seed": seed,
                        "step": step,
                        "placement": i,
                        "condition": k,
                        "points": points,
                        "ids": [ids] * 4,
                        "argmax_same": True,
                    }
                )
    assert all(r["first_observed"] is None for r in lesson.grade(samples, index))
    samples[-1]["points"]["logits"]["sha256"] = "b"
    with pytest.raises(ValueError, match="unstable"):
        lesson.grade(samples, index)
    samples[-1]["points"]["logits"]["sha256"] = "a"
    index[44117, 1]["logits"][0] = "other"
    with pytest.raises(ValueError, match="original"):
        lesson.grade(samples, index)


def test_unpack_high_bit_and_minimum_follow_each_group():
    from lab.portable_gpu import dream_route_oracle as oracle

    block = np.zeros((2048, 2, 176), dtype=np.uint8)
    block[0, 1, 16] = 0b01011010
    block[0, 1, 4] = 255
    block[0, 1, 8] = 128
    block[0, 1, 12] = 0x23
    codes, scale, minimum, _ = oracle.unpack(block)
    assert codes[0, 0, 1, :, 0].tolist() == [0, 16, 0, 16, 16, 0, 16, 0]
    assert scale[0, 0, 1, 0] == 63 and scale[0, 0, 1, 4] == 51
    assert minimum[0, 0, 1, 4] == 34
    assert not np.any(codes[0, 0, 0])
