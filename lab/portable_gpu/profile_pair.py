"""Private SM86 kernel for exactly two paired 149-token prefill prompts.

Use the same eight complete Q4_K blocks as the mixed J8 case. The paired
case has one fixed number of routed destinations and a distinct J16 launch.
Original CUDA kernels, single prompts and stream-K remain unchanged.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from ironmule import expert_layout
from ironmule._experience_store import encode, sha

from . import layout_lab, layout_oracle, profile_fixed, profile_mmq, profile_panel

MODE = "fixed-pair"
ARMS = ("stock", MODE)
GRID = [405, 8, 1, 32, 8, 1, 42048]
SYMBOL = profile_fixed.SYMBOL.replace("ILi8E", "ILi16E")
HEADER = "119d6faaca018c9167377d790f76578cf59eab8c98f0d59274c2345318265fe0"
MIXED_HEADER = "d137d31931bd1447209cc2dcc87a62212d8e4e72525db2e5c63402e15762846f"
INPUT = "3720fa7528231bae9d16984176e3ec722d3a70f32c4fce0f3414664c1d203823"
HOST = "3757b299f2cfd7dbfed918b19338a15ec28d87bf9b465ba3f9c1a2fd42b114eb"


def _launch():
    """Keep the original J8 guard, changing only the dimensions unique to J16."""
    sizes = " || ".join(f"args.ncols_dst == {8 * n}" for n in profile_panel.LENGTHS)
    source = profile_fixed._launch()
    for old, new in (
        ("J == 8 &&", "J == 16 &&"),
        ("args.J_best == 8", "args.J_best == 16"),
        ("nbytes_shared == 40992", "nbytes_shared == 42048"),
        ("args.ntj == args.ncols_dst / 8 + 256", "args.ntj == 405"),
        (sizes, "args.ncols_dst == 2384"),
        ("im_fixed_mmq<8>", "im_fixed_mmq<16>"),
    ):
        source = profile_mmq._once(source, old, new)
    return source.replace("IRONMULE_FIXED_SUBMITTED", "IRONMULE_FIXED_PAIR_SUBMITTED")


def generate(stock: bytes) -> bytes:
    """Standalone paired oracle. Pin the exact header used to isolate J16."""
    if type(stock) is not bytes or sha(stock) != expert_layout.PIN:
        raise ValueError("unexpected upstream MMQ header")
    kernel = profile_mmq._once(profile_fixed._KERNEL, "J == 8 && row_stride", "J == 16 && row_stride")
    kernel = profile_mmq._once(kernel, "row_stride, ncols, 512,", "row_stride, 2384, 512,")
    kernel = profile_mmq._once(kernel, "int ncols, ggml_glu_op", "int /* ncols */, ggml_glu_op")
    declaration = "struct mmq_args {"
    call = "        mul_mat_q<type, J, fallback, prec_src1, has_fusion><<<block_nums_xy_tiling, block_dims, nbytes_shared, stream>>>"
    source = profile_mmq._once(stock.decode(), declaration, kernel + declaration)
    header = profile_mmq._once(source, call, _launch() + call).encode()
    if sha(header) != HEADER:
        raise ValueError("pinned J16 header changed")
    return header


def combined(stock: bytes) -> bytes:
    """Instantiate both widths by static dispatch with independent launch hooks."""
    source = profile_fixed.generate(stock)
    if sha(source) != MIXED_HEADER:
        raise ValueError("pinned J8 header changed")
    generate(stock)
    code = profile_mmq._once(source.decode(), "J == 8 && row_stride", "(J == 8 || J == 16) && row_stride")
    code = profile_mmq._once(code, "row_stride, ncols, 512,", "row_stride, J == 16 ? 2384 : ncols, 512,")
    mixed = profile_fixed._launch()
    return profile_mmq._once(code, mixed, mixed + _launch()).encode()


def worker(mode="stock") -> bytes:
    """Require the captured graph node to target the exact selected kernel."""
    if mode not in ARMS:
        raise ValueError("unknown J16 arm")
    symbol = "mul_mat_q<GGML_TYPE_Q4_K, 16, false, GGML_PREC_Q8, true, false>" if mode == "stock" else "im_fixed_mmq<16>"
    anchor = "    CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));"
    return profile_mmq._once(layout_lab._service_workers()["stock"].decode(), anchor,
                             anchor + "\n    require(params.func == (void *) " + symbol + ");").encode()


def _verify(sections, controls, *, combined=False):
    """Only the isolated J16 symbol, or the two combined symbols, may be added."""
    new = {SYMBOL, profile_fixed.SYMBOL} if combined else {SYMBOL}
    if not controls or set(sections) - set(controls) != new or any(
        sections.get(k) != v for k, v in controls.items()
    ):
        raise ValueError("stock MMQ device code changed or missing fixed kernel")
    code = {sections[name] for name in new}
    if len(code) != len(new) or code.intersection(controls.values()):
        raise ValueError("duplicate fixed MMQ kernel")
    return sections[SYMBOL]


def build(root: Path, tree: Path, routes: Path, *, libraries=None):
    """Build the J16-only harness. The frame contains three tables without a length prefix."""
    compiler = shutil.which("nvcc")
    if not compiler:
        raise RuntimeError("NVCC missing")
    headers = layout_lab._headers(tree)
    _, tables = profile_mmq._fixture(16, routes)
    frame = tables.tobytes()
    if tables.shape != (3, 405, 4) or sha(frame) != INPUT:
        raise ValueError("unknown paired routing fixture")
    root.mkdir(mode=0o700, exist_ok=False)
    for name, body in headers.items():
        dest = root / name
        dest.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        dest.write_bytes(body)
    (root / "298.bin").write_bytes(frame)
    flags = [compiler, *layout_lab.SERVICE_FLAGS, layout_lab.WORKER.name]
    version = layout_lab._run([compiler, "--version"], root, timeout=15).decode().strip().splitlines()[-1]
    stock = headers[layout_lab.TARGET]
    controls, arms = {}, {}
    reference = layout_oracle.expected(tables)
    for name in ARMS:
        header = stock if name == "stock" else generate(stock)
        (root / layout_lab.TARGET).write_bytes(header)
        (root / layout_lab.WORKER.name).write_bytes(worker(name))
        layout_lab._run([*flags, "--cubin", "-o", name + ".cubin"], root, timeout=160)
        sections = profile_mmq._code((root / (name + ".cubin")).read_bytes(), 16)
        if name == "stock":
            controls = sections
            target = sections["routed"]
        else:
            target = _verify(sections, controls)
        layout_lab._run([*flags, "-o", name], root, timeout=160)
        raw = layout_lab._run([root / name, "--host"], root, payload=frame, libraries=libraries, timeout=90)
        layout_oracle.check_numerics(layout_oracle.parse(raw, None)[1], reference, device=False)
        if sha(raw) != HOST:
            raise ValueError("changed J16 host reference")
        arms[name] = {"header": sha(header), "device_code": target, "binary": sha((root / name).read_bytes())}
    (root / "298.host").write_bytes(raw)
    spec = {"arms": arms, "fixtures": {"298": {"input": INPUT, "host": HOST}}, "worker": sha(worker()),
            "fixed_worker": sha(worker(MODE)), "nvcc": version, "capture": profile_panel.CAPTURE, "lengths": [298]}
    (root / "panel.json").write_bytes(encode(spec))
    return spec
