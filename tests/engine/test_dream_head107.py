"""Contract checks for Q6_K scheduling. Generated clocks are never evidence."""

import pytest

from lab.portable_gpu import dream_head107_check as check
from lab.portable_gpu import dream_head107_codegen as gen


def test_generated_addressing_covers_every_bit_once_per_subblock():
    # The GGUF 6-bit format stores low and high bits separately. Duplicating
    # a plane passes zero fixtures and corrupts arbitrary signed activations.
    used = set()
    for part in range(8):
        low, high, left, right = gen.offsets(part)
        for i in range(32):
            for bit in range(6):
                index = (
                    (low + i) * 8 + left + bit
                    if bit < 4
                    else (128 + high + i) * 8 + right + bit - 4
                )
                assert index not in used
                used.add(index)
            # Check every code address against the
            # independent scalar half, plane and subblock addressing rule.
            k = part * 32 + i
            assert low + i == (k // 128) * 64 + k % 64
            assert high + i == (k // 128) * 32 + k % 32
            assert left == 4 * ((k // 64) % 2)
            assert right == 2 * ((k // 32) % 4)
    assert used == set(range(192 * 8))


def test_reject_foreign_parent_or_unsupported_register_file():
    recipe = {"parent": gen.PARENT, "isa": sorted(gen.ISA), "group": 8}
    for change in ({"parent": "a" * 64}, {"group": 16}, {"isa": ["avx2"]}):
        with pytest.raises(ValueError):
            gen.emit({**recipe, **change})
    with pytest.raises(ValueError):
        gen.wide(3)


def synth():
    identity = {
        "native": {"libggml-cpu": "b" * 64},
        "blocks": 4,
        "gpu": False,
        "threads": 2,
    }
    rows = []
    for seed, n, length in gen.CASES:
        count = n * 248320
        rows.append(
            {
                "case": [seed, n, length],
                "inputs": [
                    {"prompt": f"{seed * 100 + i:064x}", "length": length}
                    for i in range(n)
                ],
                "tokens": "a" * 64,
                "events": "b" * 64,
                "logits": "c" * 64,
                "runs": [
                    [mode, ns, count, count, 0, 0]
                    for mode, ns in zip(
                        (1, 2, 1, 2, 1, 1), (102, 95, 101, 99, 105, 100), strict=True
                    )
                ],
            }
        )
    return {"records": rows, "identity": identity, "rss_kib": 500}


@pytest.mark.parametrize(
    "index,value", [(0, 1), (1, True), (1, 0), (2, 0), (3, 0), (4, 1), (5, 1)]
)
def test_stop_on_missing_execution_wrong_comparison_or_fault(index, value):
    panel = synth()

    stock = synth()
    stock["identity"]["native"]["libggml-cpu"] = check.STOCK
    for row in stock["records"]:
        row["runs"] = []

    def verify():
        check.validate(
            panel,
            "timed",
            panel["identity"],
            "b" * 64,
            [r["inputs"] for r in panel["records"]],
            stock,
        )

    verify()
    panel["records"][-1]["runs"][3][index] = value
    with pytest.raises(ValueError):
        verify()


@pytest.mark.parametrize("index", [0, 1])
def test_one_tie_in_reverse_order_stops_the_entire_regime(index):
    panel = synth()
    panel["records"][index]["runs"][3][1] = 100
    result = check.assess(panel)
    assert result["rows"][index]["orders"][0]["both"]
    assert not result["rows"][index]["orders"][1]["both"]
    assert result["integration_eligible"] == ["wide" if index == 0 else "narrow"]
    assert (
        not result["all_widths"]
        and not result["adopt"]
        and not result["serving_authorized"]
    )


@pytest.mark.parametrize(
    "ref", [None, False, {}, [], {"records": []}, {"records": [{}]}]
)
def test_a_false_or_truncated_reference_cannot_skip_output_equality(ref):
    panel = synth()
    with pytest.raises(ValueError):
        check.validate(
            panel,
            "timed",
            panel["identity"],
            "b" * 64,
            [r["inputs"] for r in panel["records"]],
            ref,
        )
