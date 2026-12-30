"""Protect the writer's argument boundary independently of final stores."""

from struct import pack

import numpy as np
import pytest

from lab.portable_gpu import dream_glu242 as plan
from lab.portable_gpu import dream_glu243 as emitter
from lab.portable_gpu import dream_glu244 as trial
from lab.portable_gpu import dream_glu245 as sensitivity


def test_gate_enum_and_control_conditions_reject_wrong_clamp_or_abi():
    files = dict.fromkeys(plan.SOURCES, ())
    files["src/models/qwen35moe.cpp"] = ["init", "LLM_FFN_SILU, true"]
    files["src/llama-model.cpp"] = [
        "swiglu_clamp_exp.end(),   0.0f",
        "load_arch_hparams",
        "ffn_gate_up_exps == nullptr",
    ]
    files["src/llama-graph.cpp"] = ["limit > eps; ggml_swiglu_split(ctx0, cur, up)"]
    files["ggml/include/ggml.h"] = ["op\nrelu\ngelu\nGGML_GLU_OP_SWIGLU,"]
    files["ggml/src/ggml.c"] = ["", "", "a, b, GGML_GLU_OP_SWIGLU, false"]
    files[plan.ROOT + "ggml-cuda.cu"] = [
        "gate = glu->src[0]; up   = glu->src[1]",
        "ggml_get_glu_op(glu)",
    ]
    files[plan.ROOT + "unary.cuh"] = [
        "x / (1.0f + expf(-x))",
        "return up * ggml_cuda_op_silu_single(gate);",
    ]
    assert plan.contract(files)["enum"] == 2
    for name, i, old, new in (
        ("src/models/qwen35moe.cpp", 0, "init", "swiglu_clamp"),
        ("ggml/include/ggml.h", 0, "gelu", "gelu\nother"),
        ("ggml/src/ggml.c", 2, "false", "true"),
        (plan.ROOT + "ggml-cuda.cu", 0, "src[0]", "src[1]"),
        (plan.ROOT + "unary.cuh", 1, "(gate)", "(up)"),
    ):
        changed = list(files[name])
        changed[i] = changed[i].replace(old, new)
        with pytest.raises(ValueError, match="different GLU"):
            plan.contract({**files, name: changed})


def test_held_out_schedules_cover_every_single_and_paired_tail(monkeypatch):
    monkeypatch.setattr(plan.prior, "cases", lambda *_: ())
    (_, a), (_, b) = plan.cases("02" * 32, b"", b"")
    counts, packet = plan.plan.mapping(a)
    jobs = plan.plan.group(packet[1])
    assert sorted(x[2] + x[3] for x in jobs) == list(range(1, 17))
    assert sum(counts) == 136 and plan.plan.certify(a, packet, jobs)["pairs"] == 8
    assert len(b) == 97 * 8 and all(
        len(set(b[i : i + 8])) == 8 for i in range(0, len(b), 8)
    )
    assert list(plan.cases("03" * 32, b"", b""))[-1][1] != b


def test_same_output_wrong_operands_is_detected():
    g = np.array([0, 2, -1], dtype="<f4")
    u = np.array([1, -3, 1], dtype="<f4")
    out = np.array([0, -5, -0.4], dtype="<f4")
    direct = trial.digest(g, u, out)
    wrong = trial.digest(u, g, out)
    head = pack("<8i", 0, 4, 0, 8, 512, 0, 4096, 0)
    trial.check_record(head + direct * 3 + wrong, 0, 4, 0, 8, direct, wrong)
    for payload in (
        direct * 4,
        direct + wrong + direct + wrong,
        wrong + direct * 2 + wrong,
        direct * 2 + wrong * 2,
    ):
        with pytest.raises(ValueError):
            trial.check_record(head + payload, 0, 4, 0, 8, direct, wrong)
    with pytest.raises(ValueError):
        trial.check_record(head + direct * 3 + wrong, 0, 4, 1, 8, direct, wrong)


def test_wrong_binary_or_missing_exponential_is_rejected():
    code = b".target sm_86\n.entry im_glu243(\n ex2.approx.ftz.f32 atom.global\n.entry im_down243(\n atom.global"
    assert not emitter.inspect_ptx(code)["device_execution"]
    for before, after in [
        (b"sm_86", b"sm_80"),
        (b"ex2.", b"log2."),
        (b"atom.", b"skip."),
        (b"im_down243", b"im_glu243"),
    ]:
        with pytest.raises(ValueError):
            emitter.inspect_ptx(code.replace(before, after, 1))


def test_dyadic_boundary_changes_q8_while_peak_stays_fixed():
    results = sensitivity.boundaries()
    q = results["q8"]
    assert q["before"] == [0x3F800000, 0x3F000000]
    assert q["after"] == [0x3F800000, 0x3EFFFFFE]
    assert q["q8"] == [[127, 64], [127, 63]]
    assert q["changed"]["scale"] == 0 and q["changed"]["sum"] == 1


def test_quantized_bytes_alone_miss_both_kinds_of_half_metadata_change():
    w = sensitivity.boundaries()
    for name, other in (("scale", "sum"), ("sum", "scale")):
        case = w[name]
        assert case["q8"] == [[127, 0], [127, 0]]
        assert case["changed"][name] == 1 and case["changed"][other] == 0
        assert case["changed"]["ds4_groups"] == 1


def test_finite_exp_table_and_off_grid_rejection():
    table = trial.ideal_table()
    assert np.all(np.diff(table) < 0)
    assert table.view("<u4")[128] == 0x3F800000
    assert table.view("<u4")[144] == 0x3EBC5AB2
    gate = np.zeros((1, 32), "<f4")
    for value in (8, 0.0624, -8.5, np.nan):
        gate[0, 0] = value
        with pytest.raises(ValueError, match="finite grid"):
            sensitivity.response(gate, np.ones_like(gate), table)


def test_broken_packet_and_model_proof_are_rejected():
    with pytest.raises(ValueError, match="response framing"):
        trial.audit(
            b"J8v243.\n" + bytes(trial.EXTENT - 16) + b"DONE239\n",
            None,
            None,
            None,
            None,
        )
    with pytest.raises(ValueError, match="invalid exp table"):
        trial.audit(
            b"J8v243.\n" + bytes(trial.EXTENT - 16) + b"DONE243\n",
            None,
            None,
            None,
            None,
        )
    with pytest.raises(ValueError, match="wrong GGUF"):
        plan.directory(bytes(46256))


def test_counterfactual_q5_separates_field_effects():
    data = sensitivity.boundaries()
    result = sensitivity.downstream("18" * 32, data)
    assert result["rows"] == 4096
    effects = result["sensitivity"]
    for field in ("scale", "sum"):
        group = effects[field]
        assert group["combined"] == group[field + "_only"]
        assert group["combined"]["changed"] > 0
    assert set(effects["q8"]) == {"combined", "codes_only", "sum_only"}
    for record in data.values():
        record["q8"][1] = record["q8"][0]
        record["scale_sum_bits"][1] = record["scale_sum_bits"][0]
    control = sensitivity.downstream("18" * 32, data)
    assert all(
        set(g) == {"combined"} and g["combined"]["bits"] == 0
        for g in control["sensitivity"].values()
    )
