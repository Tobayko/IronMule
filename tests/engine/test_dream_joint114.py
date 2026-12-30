"""Only target the observed dense shape with hardware-supported compact kernels."""

import pytest

from lab.portable_gpu import dream_joint114_codegen as gen


def test_bias_correct_unsigned_activation_dot_and_tail_layout():
    for weight in range(-128, 128):
        bias = -128 * weight
        for y in range(-127, 128):
            assert weight * ((y & 255) ^ 128) + bias == weight * y
    for count in range(16, 65):
        writes = []
        for start in range(0, count, 2):
            group = min(2, count - start)
            for depth in range(64):
                for t in range(group):
                    writes.append(start * 64 + depth * group + t)
        assert writes == list(range(count * 64))


def test_new_program_requires_supported_host_shape_and_pinned_input():
    row = {
        "mode": 3,
        "case": [1, 2, 55],
        "prefill_ns": 200,
        "shapes": {"MUL_MAT/q8_0/2048/8192/110/1": 12},
    }
    profile = {"next": "isolate_dense", "largest": "dense", "rows": [row] * 10}
    recipe = gen.plan(profile, gen.ISA, 32768)
    assert (recipe["rows"], recipe["pairs"], recipe["if_twice_as_fast"]) == (8, 2, 0.03)
    assert b"case 1:im114_1" in gen.emit(recipe)
    with pytest.raises(ValueError):
        gen.emit(recipe | {"pairs": 3})
    with pytest.raises(ValueError):
        gen.generate(b"foreign", recipe, "", "")
    for hardware in (gen.ISA - {"avx512_vnni"}, set()):
        with pytest.raises(ValueError):
            gen.plan(profile, hardware, 32768)
    row["shapes"]["MUL_MAT/q8_0/2048/4096/110/1"] = 18
    with pytest.raises(ValueError):
        gen.plan(profile, gen.ISA, 32768)
