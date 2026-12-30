"""Replay both controls and both new producer maps on the frozen host oracle."""

import zlib

from ironmule._experience_store import encode, sha

from . import dream_matrix415 as host
from . import dream_matrix418 as device
from .dream_match import need

planner = device.planner
ARMS = tuple(x + suffix for x in planner.PARENTS for suffix in ("", "m"))


def _physical_sources(raw, design, headers):
    stock = zlib.decompress(raw["stock293.z"])
    need(
        set(headers) == set(planner.ARMS) | set(planner.PARENTS),
        "incomplete projection",
    )
    prior = device.gen.planner.plan(raw)
    base = {k: device.gen.generate(stock, raw, prior, k) for k in planner.PARENTS}
    images = base | {k: device.generate(stock, raw, design, k) for k in planner.ARMS}
    need({k: sha(v) for k, v in images.items()} == headers, "wrong device header")
    plain = {}
    for arm in ARMS:
        bound = arm + "b"
        cfg = design["cases"][bound]
        parent = cfg["parent"]
        origin = device.gen.name(parent)
        text = (
            images[bound]
            .decode("ascii")
            .replace(device.MARKER, device.gen.MARKER)
            .replace(device.name(bound), origin)
        )
        text = host.once(
            text,
            f"static __global__ void __launch_bounds__(256, 3) {origin}(",
            f"static __global__ void {origin}(",
        )
        if arm == parent:
            normal = images[arm].decode("ascii")
        else:
            normal = (
                images[arm]
                .decode("ascii")
                .replace(device.MARKER, device.gen.MARKER)
                .replace(device.name(arm), origin)
            )
        need(normal == text, "resource bound altered the algorithm")
        plain[arm] = normal
    return plain


def _active(sources, arm):
    parent = arm.removesuffix("m")
    text = sources[arm]
    if parent == arm:
        need(device.ROW in text, "unexpected default")
        writer = "static int im418_writer(int tid) { return tid/2; }\n"
    else:
        expression = host._slice(text, "IM275_FN int im418_writer(", "#undef IM275_FN")
        writer = expression.replace("IM275_FN ", "static ")
        text = host.once(text, expression, "")
        text = host.once(text, device.MAPPED, device.ROW)
        need(text == sources[parent], "additional row migration")
    return host.once(
        host._emulate(text, device.gen.planner.treatment(parent)),
        f"struct Matrix_{parent} {{",
        f"struct Matrix_{arm} {{\n" + writer,
    )


def program(template, raw, design, headers):
    need(
        sha(template) == host.HOST and encode(design) == encode(planner.plan(raw)),
        "different test",
    )
    controls = _physical_sources(raw, design, headers)
    cpp = host.once(
        template.decode("ascii"),
        "const int h = tid%2, r = tid/2;",
        "const int h = tid%2, r = T::im418_writer(tid);",
    )
    # The activation-header intervention is excluded in this study.
    for unused in (
        "static U __ushort_as_half(uint16_t x) { return x; }\n",
        "static U __halves2half2(U a, U b) { return a | (b << 16); }\n",
        "static uint4 make_uint4(U a, U b, U c, U d) { return {a, b, c, d}; }\n",
    ):
        cpp = host.once(cpp, unused, "")
    declarations = host.old.decode(
        host.gen.planner.CONTROL, host.gen.base.planner.plan(raw)
    )
    selectors = []
    for arm in ARMS:
        declarations += _active(controls, arm)
        selectors.append(
            f'    if (!std::strcmp(argv[1],"{arm}")) dispatch=project<Matrix_{arm}>;'
        )
    return host.once(cpp, "    // IM415_SELECT", "\n".join(selectors)).encode(
        "ascii"
    ), declarations.encode("ascii")
