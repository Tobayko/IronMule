"""Protect measured GDN fractions against phase, symbol and grouping mistakes."""

import json

import pytest

from lab.portable_gpu import dream_delta_gpu as delta


def test_disjoint_phase_and_symbol_totals_reconcile_with_all_waves():
    report = delta.analyze()
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert len(report["waves"]) == 12 and report["events"] == 369399
    assert report["total"] == {
        "gdn_launches": 5760,
        "gdn_ns": 196915413,
        "kernel_ns": 3803064071,
        "gdn_fraction": 196915413 / 3803064071,
    }
    for phase, n, ns, total in (
        ("prefill", 2280, 123726110, 2576167732),
        ("decode", 3480, 73189303, 1226896339),
    ):
        values = report["phases"][phase]
        assert values["gdn_launches"] == n and values["gdn_ns"] == ns
        assert values["gdn_fraction"] == ns / total
        for field in ("gdn_ns", "kernel_ns", "gdn_launches"):
            assert (
                sum(wave[phase][field] for wave in report["waves"].values())
                == values[field]
            )
    assert report["symbols"][delta.MMA] == {"launches": 180, "ns": 19486820}
    assert report["symbols"][delta.VECTOR] == {"launches": 5580, "ns": 177428593}
    for key in (
        "causal_proof",
        "ttft_measured",
        "http_comparison",
        "g2",
        "launch_authorized",
        "serving_authorized",
        "performance_evidence",
    ):
        assert report[key] is False


def test_fixed_other_kernel_bound_is_pair_mean_minus_full_single():
    seeds = delta.analyze()["seeds"]
    for seed, pair_ns, single_ns, gap, cross in (
        (
            "44021",
            2932411.5,
            1530329,
            7747620.5,
            {"2+14": 5322441.5, "mixed16": 5058833.5},
        ),
        ("44117", 2923389, 1520345, 7962292, {"2+14": 5397604.5, "mixed16": 5238981.5}),
    ):
        same = seeds[seed]["same_wave_55"]
        assert same["pair"]["calls"] == 2 and same["single"]["calls"] == 1
        assert same["extra_gdn_ns"] == pair_ns - single_ns
        assert same["gap_if_pair_gdn_free_ns"] == gap
        assert (
            same["pair"]["mean_kernel_ns"] - pair_ns - same["single"]["mean_kernel_ns"]
            == gap
        )
        assert {
            k: v["gap_if_pair_gdn_free_ns"]
            for k, v in seeds[seed]["cross_wave_26"].items()
        } == cross


def test_reject_modified_projection_and_untrusted_archive(tmp_path, monkeypatch):
    bad = tmp_path / "changed"
    bad.write_bytes(delta.prompt.DATA.read_bytes() + b" ")
    with pytest.raises(ValueError, match="archive digest"):
        delta.verify_archive(bad)
    monkeypatch.setattr(delta.prompt, "DATA", bad)
    with pytest.raises(ValueError, match="public projection"):
        delta.analyze()
    monkeypatch.delitem(delta._DATA, "44117-tail2")
    with pytest.raises(ValueError, match="batch projection"):
        delta.analyze()


def _batch(prompt=110, logits=2):
    return {
        "prompt": prompt,
        "logits": logits,
        "decode": 0,
        "events": [[i, 1, 0] for i in range(30)],
    }


def test_gated_unary_operators_and_split_decode_are_not_extra_prompt_launches():
    symbols = [[delta.VECTOR, [32, n, 8], [32, 4, 1]] for n in (2, 1)]
    symbols.append(["void unary_gated_op_kernel<op_silu>", [992, 1, 1], [256, 1, 1]])
    prefill = _batch()
    prefill["events"].append([31, 50, 2])
    decode = dict(_batch(0, 3), decode=3)
    decode["events"].extend([i, 1, 1] for i in range(30, 60))
    assert delta._project({"batches": [prefill, decode], "symbols": symbols}) == (
        60,
        60,
        ((110, 30, 80),),
    )
    with pytest.raises(ValueError, match="decode width"):
        delta._batch(dict(decode, decode=4, logits=4), symbols)


@pytest.mark.parametrize(
    "damage",
    [
        "grid",
        "block",
        "symbol",
        "partial",
        "joint",
        "sequence_count",
        "copy",
        "unknown",
    ],
)
def test_failed_attribution_never_counts(damage):
    b = _batch()
    s = [delta.VECTOR, [32, 2, 8], [32, 4, 1]]
    if damage == "grid":
        s[1] = [32, 2, 1]
    elif damage == "block":
        s[2] = [32, 8, 1]
    elif damage == "symbol":
        s[0] = s[0].replace("128", "64")
    elif damage == "partial":
        b["events"].pop()
    elif damage == "joint":
        b["decode"] = 1
    elif damage == "sequence_count":
        s[1] = [32, 1, 8]
    elif damage == "copy":
        b["prompt"] = 298
    else:
        s[0] = "unrecognized kernel"
    with pytest.raises(ValueError, match="unverified GDN"):
        delta._batch(b, [s])
