"""Narrow decode dispatch with real host compilation and strict device receipt checks."""

import json
import os
import shutil
import subprocess

import pytest
from test_moe_codegen import tree  # noqa: F401

from ironmule import layout_codegen, moe_codegen, ttft_policy
from lab.portable_gpu import mmvq_check, mmvq_oracle, strategy_probe


def _plan(*, dual=True):
    bits = (0, 1, 2)
    layout = {"bits": list(bits), "parent": "1"*64, "routing": "2"*64, "short_bits": list(bits),
              "sha256": layout_codegen.digest(bits, short_bits=bits, dual=dual)}
    if dual:
        layout["dual"] = True
    return dict(ttft_policy.DEFAULT, layout=layout, stripe_map=[0, 16, 32])


def _flags():
    return {"IRONMULE_MOE_STRIPE_MAP": "[0,16,32]", "IRONMULE_MOE_STRIPE_2": "0",
            "IRONMULE_MOE_STRIPE_4": "16", "IRONMULE_MOE_STRIPE_8": "32",
            "IRONMULE_MOE_STRIPE": "0", "IRONMULE_MOE_ROWS": "2", "IRONMULE_MOE_TRACE": "1"}


def test_sixteen_requires_map_dual_layout_and_bound_mmvq():
    plan = _plan()
    assert moe_codegen._plan(plan) == plan
    assert 16 not in moe_codegen.STRIPES
    scope = {"runtime": {"mmvq_oracle": mmvq_check.VERSION}, "strategy": plan}
    with pytest.raises(ValueError, match="unbound MMVQ"):
        mmvq_check.required(scope)
    scope["runtime"]["load_dispatch"] = "load-aware-v1"
    assert mmvq_check.required(scope)
    with pytest.raises(ValueError):
        mmvq_check.required(dict(scope, strategy=dict(plan, layout={"dual": True})))
    with pytest.raises(ValueError):
        mmvq_check.required(dict(scope, strategy=dict(ttft_policy.DEFAULT, stripe_map=[0, 8, 32])))
    for bad in (_plan(dual=False), dict(plan, stripe=16), dict(ttft_policy.DEFAULT, stripe=16),
                dict(plan, stripe_map=[0, 16., 32]), dict(plan, stripe_map=[0, 16, True])):
        with pytest.raises(ValueError):
            moe_codegen._plan(bad)
    old = dict(_plan(dual=False), stripe_map=[0, 8, 32])
    assert moe_codegen._plan(old) == old


def test_fixed_bins_are_optional_and_strictly_bound_to_dual_map():
    plan = dict(_plan(), bins=1)
    assert moe_codegen._plan(plan) == plan
    with pytest.raises(ValueError, match="unbound MMVQ"):
        mmvq_check.required({"runtime": {"mmvq_oracle": mmvq_check.VERSION},
                             "strategy": dict(plan, stripe_map=[0, 8, 32])})
    for bad in (dict(plan, short=3), dict(plan, lead=3), dict(ttft_policy.DEFAULT, bins=1),
                dict(_plan(dual=False), stripe_map=[0, 8, 32], bins=1),
                {k: v for k, v in plan.items() if k != "stripe_map"},
                *(dict(plan, bins=v) for v in (0, 2, True, 1., None, "1"))):
        with pytest.raises(ValueError, match="bins"):
            moe_codegen._plan(bad)


@pytest.mark.parametrize("field,value", [
    ("STRIPE", "8"), ("STRIPE_4", "8"), ("STRIPE_8", None), ("STRIPE_3", "16"),
    ("TRACE", "0"), ("ROWS", "4"), ("STRIPE_MAP", "[0,16.0,32]"), ("STRIPE_MAP", None),
])
def test_probe_rejects_mismatched_map_flags_and_header(field, value):
    flags = _flags()
    layout = _plan()["layout"]
    assert strategy_probe._column_map(flags, layout) == [0, 16, 32]
    with pytest.raises(ValueError):
        strategy_probe._column_map(flags, _plan(dual=False)["layout"])
    with pytest.raises(ValueError):
        strategy_probe._column_map(flags, dict(layout, short_bits=[0, 1, 4]))
    if value is None:
        del flags["IRONMULE_MOE_" + field]
    else:
        flags["IRONMULE_MOE_" + field] = value
    with pytest.raises(ValueError):
        strategy_probe._column_map(flags, layout)


def test_host_dispatch_uses_only_observed_column_count(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a host C++ compiler")
    for mapping in ("screen", [0, 16, 32]):
        executable = tmp_path / "dispatch"
        source = moe_codegen._ENV_HELPER + moe_codegen._width_function(mapping) + """
int main() {
    for (int n = 0; n <= 16; ++n) std::printf("%d ", ironmule_width_stripe(n));
}
"""
        subprocess.run([compiler, "-std=c++17", "-Werror", "-x", "c++", "-", "-o", executable],
                       text=True, input=source, check=True, timeout=30)
        flags = _flags() if mapping == "screen" else {"IRONMULE_MOE_STRIPE_4": "8"}
        raw = subprocess.check_output([executable], env={"PATH": os.defpath, **flags}, timeout=5)
        assert list(map(int, raw.split())) == [0]*4 + [16] + [0]*3 + [32] + [0]*8


def test_recover_exact_old_screen_and_new_frozen_image(tree):  # noqa: F811
    mmvq = tree / moe_codegen.TARGET / "mmvq.cu"
    stock = mmvq.read_bytes()
    moe_codegen.patch(tree, "screen")
    assert b"stripe_4_options[] = {0, 8, 16, 32}" in mmvq.read_bytes()
    old = moe_codegen._mmvq(stock, None, None, "screen", options=(0, 8, 32))
    assert moe_codegen._sha(old) == "ba890d6eeb0dcb0f2178d0e0aa2f35e209ef291486c6be3e9c2c32555f5abe9f"
    mmvq.write_bytes(old)
    moe_codegen.patch(tree, dict(_plan(), bins=1))
    generated = mmvq.read_bytes()
    assert b"IRONMULE_MOE_STRIPE" not in generated
    assert b"ironmule.columns.v1=[0,16,32]" in generated
    assert b"if (columns == 4) return 16;" in generated
    assert b'"bins":1' in (mmvq.parent / "mmq.cu").read_bytes()
    assert json.dumps([0, 16, 32], separators=(",", ":")).encode() in (mmvq.parent / "mmq.cu").read_bytes()
    mmvq.write_bytes(generated.replace(b"return 16;", b"return 8;"))
    with pytest.raises(ValueError, match="unexpected modified"):
        moe_codegen.patch(tree, None)
    mmvq.write_bytes(generated)
    assert moe_codegen.patch(tree, None) == moe_codegen.PINS


def test_device_oracle_rejects_stale_grid_even_with_correct_values():
    plan = _plan()
    frames = mmvq_oracle.frames(plan, True)
    assert frames[10] == [12, 512, 4, 16, 16, 8, 16, 1, 0, 1, 1]
    assert frames[13] == [12, 65, 4, 16, 16, 9, 3, 1, 0, 1, 1]
    assert frames[5] == [12, 512, 3, 0, 256, 8, 1, 0, 0, 0, 0]
    stale = mmvq_oracle.frames(dict(plan, stripe_map=[0, 8, 32]), True)
    raw = b"".join(mmvq_oracle.FRAME.pack(*row) + ref
                   for row, ref in zip(stale, mmvq_oracle.expected(), strict=True))
    with pytest.raises(ValueError, match="grid"):
        mmvq_oracle.parse(raw, plan, True)
