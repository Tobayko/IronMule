"""A selection must be able to return no candidate even with low static counts."""

import pytest

from lab.portable_gpu import dream_warp438_decision as choose


def _images():
    table = {}
    for arm in choose.study.ARMS:
        n = 32 if arm in ("lxmf1", "lxmf0") else 16
        doc = dict.fromkeys(choose.study.METRICS, 1)
        doc.update(
            loop_sites=40,
            registers=32,
            instructions=200,
            extra_bank_rounds=0,
            local_loads=0,
            local_stores=0,
            forks=0,
            elapsed_ns=None,
            qualified=False,
            dynamic_execution=False,
            unresolved=[],
            index_sites={"prologue": 4, "inside": 0, "distinct": 4},
            channels={
                "logical_sources": 4,
                "pair_consumers": 8192,
                "scalar_components": 16384,
                "broadcasts": n,
            },
            shuffle_sites=n,
            old_addresses={"elements": 6912},
            other_addresses={
                "elements": 20736,
                "columns": "bounded_reverse",
                "model": "sm86_guarded_swiglu",
            },
            numerical_device_result=None,
            matrix_loads=8,
            shared_waves=530,
            sum_order=list(range(8)),
        )
        table[arm] = doc
    return table


def test_missing_obligations_and_different_matrix_path_cannot_win():
    data = _images()
    assert choose.screen(data)["for_followup_only"] == "lxmh0"
    data["lxmf1"]["registers"] = 31
    data["xm"]["registers"] = 15
    a = choose.screen(data)
    assert a["for_followup_only"] == "lxmf1" and a["service_choice"] is None
    data["lxmf1"]["other_addresses"]["elements"] -= 1
    with pytest.raises(ValueError):
        choose.screen(data)
    for k in choose.CHOICE:
        data[k]["unresolved"] = ["local_memory"]
    a = choose.screen(data)
    assert a["for_followup_only"] is None and not a["eligible"]
    assert a["performance_prediction"] is None


def test_controls_never_smuggle_a_different_width_into_layout_contrasts():
    panels = choose.audit_widths()
    cells, pairs = choose.experiments(panels)
    assert len(cells) == 14 and len(pairs) == 17
    for role, base, target in pairs:
        x, y = cells[base], cells[target]
        assert x["width"] == y["width"] and x["actual_ns"] is y["actual_ns"] is None
        if role == "footprint":
            assert x["program"] == y["program"] and x["allocation"] < y["allocation"]
        elif role == "rotation":
            assert (
                x["allocation"] == y["allocation"]
                and x["slots"] == 1
                and y["slots"] == 2
            )
        elif role == "copy_order":
            assert x["expected_collectives"] == y["expected_collectives"] == 16
            assert y["max_prefetched_steps"] - x["max_prefetched_steps"] == 7
        elif role == "reader_retirement":
            assert x["max_prefetched_steps"] == y["max_prefetched_steps"] == 7
            assert x["expected_collectives"] - y["expected_collectives"] == 8
        elif role == "combined_timeline":
            assert x["width_scope"] == y["width_scope"] == "descriptor_2384"
        else:
            assert role == "pitch_and_allocation" and x["program"] == y["program"]


def test_total_prompt_count_does_not_identify_a_pair_with_an_ambiguous_shape():
    from lab.portable_gpu.dream_warp437_scope import paired_shape

    accepted = {"decode": 0, "prompt": 110, "logits": 2}
    history = [26, 55, 31, 55, 26]
    paired_shape(history, accepted, (55, 55))
    for other in (history + [84], history + [54, 56], [84, 26], [55, 55.0]):
        with pytest.raises(ValueError):
            paired_shape(other, accepted, (55, 55))
    for changed in ({"decode": 1}, {"logits": 1}, {"logits": 2.0}, {"prompt": 109}):
        with pytest.raises(ValueError):
            paired_shape(history, accepted | changed, (55, 55))
