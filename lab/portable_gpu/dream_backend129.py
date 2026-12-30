"""Reconstruct the fixed, graph-free diagnostic image from a clean GGML tree.

This is a build verifier. It never writes to the source tree, compiles in the
parent process, accepts compiler options from Dream or grants launch authority.
"""

import re
import shlex

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_capture128_memory as prior
from . import dream_inner105_sandbox as box
from . import dream_reap115 as reap
from . import layout_lab, reduction_build
from .dream_match import need

source = prior.source
wire = prior.wire
INPUTS = {
    "inventory.json": "aed49ffe44b52e4445c21cfe4476bf8f7093d3a32ba7d57e9dc6bb96ac82dca3",
    "steps125.json": prior.PINS["steps125.json"],
    "compile129.py": "dd5532cb155fd8d6eb68e06b6a0bb677c053d25dba5009c7d95f01f373475e08",
    "staged.json": "8943e906b0413c84f3f09776e9a56b6be291eaf6c61228f424d3920308fd5c32",
    "routing.json": "2cdd14c910a27a84d4aebe65d077cb4ff3e2cc4397c9fe93a7802e775c70fa15",
}
CORE = [
    "mmq.cu",
    "mmid.cu",
    "quantize.cu",
    "ggml-cuda.cu",
    "template-instances/mmq-instance-q4_k.cu",
]
EXPORTS = [
    "ironmule125_begin",
    "ironmule125_end",
    "ggml_backend_cuda_reg",
    "ironmule_reduce_cuda",
    "ironmule_reduce_set",
    "ironmule_reduce_test",
    "ironmule_reduce_measure",
]
FORBIDDEN = (
    "cudaGraphLaunch",
    "cudaStreamBeginCapture",
    "cudaStreamEndCapture",
    "cuGraphLaunch",
    "ggml_cuda_graph::",
)


def check_inputs(raw):
    need({k: sha(v) for k, v in raw.items()} == INPUTS, "changed build manifest")
    spec = source.PARSE(raw["inventory.json"])
    initial = spec["sources"]
    staged = source.PARSE(raw["staged.json"])
    names = staged["units"]
    need(
        len(names) == len(initial) == 150
        and set(names) == set(initial)
        and names[:5] == CORE,
        "unknown units",
    )
    need(
        {k for k in names if initial[k] != staged["sources"][k]}
        == {"ggml-cuda.cu", "mmq.cu"}
        and staged["sources"]["mmq.cu"] == wire.UNIT,
        "unexpected source edits",
    )
    flags = shlex.split(" ".join(spec["defines"]))
    commands = source.PARSE(raw["steps125.json"])
    plan = encode([commands, flags, names])
    need(
        sha(plan) == staged["plan"]
        and b"USE_GRAPHS" not in plan
        and b"USE_CUDA_GRAPH" not in plan
        and b"sm_86" in plan
        and len(flags) == 72,
        "graph or target mismatch",
    )
    return spec, staged, plan


def generate(tree, raw):
    """Pin upstream routing, context, tensor names and top-k sources before generation."""
    spec, staged, plan = check_inputs(raw)
    for k, d in source.PARSE(raw["routing.json"]).items():
        source.pinned(tree / k, d, 4 << 20)
    files = layout_lab._headers(tree)
    for k, pin in spec["sources"].items():
        path = "src/ggml-cuda/" + k
        data = source.pinned(tree / "ggml" / path, pin)
        if k == "mmq.cu":
            data = wire.source.sources(tree)
        elif k == "ggml-cuda.cu":
            need(pin == reduction_build.codegen.PIN, "reduction base")
            data += (
                reduction_build._generated((256, 64))
                + reduction_build.reduce_oracle._TEST.encode()
            )
        need(sha(data) == staged["sources"][k], "changed generated unit")
        files[path] = data
    files["plan"] = plan
    files["compile129.py"] = raw["compile129.py"]
    need(
        sha(encode({k: sha(v) for k, v in files.items()})) == staged["staged"],
        "invalid tree",
    )
    return files


def verify_objects(paths, hashes):
    """Refuse ambiguous paths and any cross-build object substitutions."""
    need(
        len(hashes) == 150 and len(paths) == len(hashes) and len(set(hashes)) == 150,
        "incomplete or duplicated build",
    )
    result = {}
    for i, (path, pin) in enumerate(zip(paths, hashes, strict=True)):
        need(type(pin) is str and DIGEST.fullmatch(pin), "missing object hash")
        need(
            path.name == f"{i}.o"
            and source.pinned(path, pin, 24 << 20).startswith(b"\x7fELF"),
            "foreign object",
        )
        result["/obj/" + path.name] = path
    return result


def sandbox(args, mounts, out=None, timeout=120):
    """Launch a trusted tool on explicit, private inputs in a dedicated coordinator."""
    with reap.collector() as children:
        result = box.run(args, mounts, out, timeout=timeout)
    need(children == [0] and not result.stderr, "worker warning or lingering child")
    return result.stdout


def symbols(nm):
    """Independently require concrete definitions, including both fused J variants."""
    names = []
    for line in nm.splitlines():
        need(not any(k in line for k in FORBIDDEN), "graph path")
        match = re.fullmatch(r"[a-f0-9]+ ([TtW]) (.+)", line)
        if match:
            names.append((match[1], match[2]))
    need(all(names.count(("T", k)) == 1 for k in EXPORTS), "missing diagnostic exports")
    slots = sorted(
        int(m[1])
        for _, s in names
        if (
            m := re.fullmatch(
                r"void im125_snapshot<(\d+)>\(im125_ticket, int const\*, ggml_cuda_mm_id_tile_spec const\*, int const\*, int const\*, unsigned int\*\)",
                s,
            )
        )
    )
    need(slots == list(range(39)), "missing snapshot definition")
    prefixes = [
        "ggml_cuda_mul_mat_q(",
        "ggml_cuda_launch_mm_ids_helper(",
        "quantize_scatter_mmq_q8_1_cuda(",
        "void mul_mat_q_case<(ggml_type)12, (ggml_prec)30>(",
    ]
    prefixes.extend(
        f"void mul_mat_q<(ggml_type)12, {j}, false, (ggml_prec)30, true, false>("
        for j in (8, 16)
    )
    # GCC can emit a local cold clone of the public dispatcher.
    # Require the definition with the expected binding and full argument list.
    for prefix, kind in zip(prefixes, "TTTWtt", strict=True):
        need(
            sum(
                n.startswith(prefix) and n.endswith(")") and t == kind for t, n in names
            )
            == 1,
            "missing routed specialization",
        )
    return {"exports": EXPORTS, "slots": slots, "resolved": prefixes}


def dependencies(dynamic):
    need(
        all(tag not in dynamic for tag in ("(RUNPATH)", "(RPATH)", "(TEXTREL)")),
        "untrusted link path",
    )
    libs = re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", dynamic)
    expected = {
        "libggml-base.so.1",
        "libcuda.so.1",
        "libcudart.so.12",
        "libcublas.so.12",
        "libcublasLt.so.12",
        "libstdc++.so.6",
        "libm.so.6",
        "libgcc_s.so.1",
        "libc.so.6",
        "ld-linux-x86-64.so.2",
    }
    need(
        len(libs) == len(expected)
        and set(libs) == expected
        and re.findall(r"\(SONAME\).*?\[([^\]]+)\]", dynamic) == ["libggml-cuda.so.1"],
        "dependency mismatch",
    )
    return sorted(libs)


def inspect_image(image):
    """Require the whole image. Neither symbol inspection nor ABI loading runs a kernel."""
    mount = {"/image": image}
    result = symbols(sandbox(["/usr/bin/nm", "-C", "/image"], mount).decode())
    result["dependencies"] = dependencies(
        sandbox(["/usr/bin/readelf", "-Wd", "/image"], mount).decode()
    )
    return result


LINK_INPUTS = {
    "libggml-base.so.1": "d5bb839afb9859670d4d6a23d558c876a6b94d6bc3362f3d08beeadd453dd7c4",
    "libcudart.so.12": "c3a75b33af334a3486d197dbd1584a2985183ba4688d237a2be5f2f679329920",
    "libcublas.so.12": "031ce6c2cbfbb9468f040527cab5c599069ce5609e73e28f87503881063eac21",
    "libcublasLt.so.12": "10b5e6631cf8115c661eb895ed1533826308b58f7956466f53d236a40c9b622c",
    # Link only. The driver stub is never a device or serving prerequisite.
    "libcuda.so.1": "055e044be132c1e3037739a194b137072fe6117aaeccd63eb86ffd53c20a15e8",
}


def libraries(inputs):
    from ironmule import ggml_binary

    need(inputs.keys() == LINK_INPUTS.keys(), "dependency inventory")
    for name, pin in LINK_INPUTS.items():
        path = inputs[name]
        st = path.stat()
        need(
            path.resolve(strict=True) == path
            and path.is_file()
            and st.st_size < 1 << 30
            and ggml_binary._digest(str(path), ggml_binary._stat_id(st)) == pin,
            "dependency image",
        )
    return {"/deps/" + k: inputs[k] for k in LINK_INPUTS}


def link(units, hashes, inputs, output):
    """Only for the pinned offline link. Do not copy the resulting library to a server."""
    need(
        units.resolve(strict=True) == units
        and {p.name for p in units.iterdir()} == {f"{i}.o" for i in range(150)},
        "object directory",
    )
    objects = verify_objects([units / f"{i}.o" for i in range(150)], hashes)
    deps = libraries(inputs)
    arch = "/usr/lib/x86_64-linux-gnu"
    gcc = "/usr/lib/gcc/x86_64-linux-gnu/14"
    args = [
        "/usr/bin/ld",
        "-shared",
        "--no-undefined",
        "-z",
        "defs",
        "-z",
        "relro",
        "-z",
        "now",
        "-z",
        "noexecstack",
        "--no-as-needed",
        "-soname",
        "libggml-cuda.so.1",
        "-o",
        "/out/libggml-cuda.so",
        arch + "/crti.o",
        gcc + "/crtbeginS.o",
        *objects,
        *deps,
        "-L" + gcc,
        "-L" + arch,
        "-lstdc++",
        "-lm",
        "-lgcc_s",
        "-lc",
        "/lib64/ld-linux-x86-64.so.2",
        gcc + "/crtendS.o",
        arch + "/crtn.o",
    ]
    output.mkdir(mode=0o700)
    need(not sandbox(args, {"/obj": units, **deps}, output), "unexpected linker output")
    path = output / "libggml-cuda.so"
    need(
        list(output.iterdir()) == [path]
        and path.is_file()
        and not path.is_symlink()
        and path.stat().st_nlink == 1
        and path.stat().st_size <= 128 << 20,
        "unexpected link result",
    )
    return {
        "build": INPUTS["staged.json"],
        "objects": hashes,
        "image": sha(path.read_bytes()),
        "dependency_pins": LINK_INPUTS,
        "link": args,
        "inspection": inspect_image(path),
        "graph_build": False,
        "driver_stub": True,
        "device_execution": False,
        "launch_authorized": False,
        "serving_authorized": False,
        "performance_evidence": False,
    }
