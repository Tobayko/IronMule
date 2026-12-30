"""One fixed arithmetic probe for disjoint reuse of predecoded SM86 operands."""

import re
from pathlib import Path

from ironmule._experience_store import sha

from .dream_match import need

ENTRIES = ("im_fragment",)
OP = "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"
PINS = {
    "mmq.cu": "eea6ee27bbab8d2fe85f6738231127519e72985f93c0c5a3be914e7b14ecef25",
    "mmq.cuh": "eb43a3d506bc6a90cd33357c27b493ef704308fe082c4948ed940ca7f8c29c89",
    "mmq-config-ampere.cuh": "6de9336a6c2f65c0ad83cbe9303dcd03e8cbb6185d15346133a31421000f6408",
    "mmq-vec-dot.cuh": "c038cf45ca87552e8c7c81f71f8c908c7d07460a55a571522abd562640c692b3",
    "mmq-load-tiles.cuh": "2583bb2f978afafc8bbcd9cba40e4cd7c1abbecfaba1bfc93bb2b420ee31f283",
    "mmid.cu": "11021543682099fdc7e4dfc1b22c00bb6192ddf386f5613ef30af0a9db796f3b",
    "mma.cuh": "f99e42aa30a62668271d601722467d5d7df8caf0d448a2bfbb77c8d18eb1564d",
}
RANGES = {
    "mmq.cu": (318, 390),
    "mmq.cuh": (829, 840, 944, 1015, 1074, 1146, 1152, 1232, 1497, 1511, 1562, 1574),
    "mmq-config-ampere.cuh": (162, 162, 179, 179),
    "mmq-vec-dot.cuh": (367, 435),
    "mmq-load-tiles.cuh": (774, 785, 886, 901),
    "mmid.cu": (222, 236),
    "mma.cuh": (1091, 1097),
}


def extract(root):
    sections = {}
    for name, pin in PINS.items():
        data = (root / name).read_bytes()
        need(sha(data) == pin, "source mismatch")
        numbers = iter(RANGES[name])
        sections[name] = [
            "\n".join(data.decode().splitlines()[l - 1 : h])
            for l, h in zip(numbers, numbers, strict=True)
        ]
    return sections


def shared():
    # PTX 16x8x32. In a group of four lanes, one word is four adjacent K
    # bytes. A has two row and two K halves, B has two K halves.
    lines = [
        "struct Job {int e,start,first,second;};",
        "static __device__ __forceinline__ void fragment(const int *x,int lane,int *a) {",
    ]
    for i in range(4):
        lines.append(f"    a[{i}]=x[(lane/4+{8 * (i % 2)})*8+(lane%4)+{4 * (i // 2)}];")
    lines += [
        "}",
        "static __device__ __forceinline__ void columns(const int *y,int lane,int count,int *b) {",
    ]
    for i in range(2):
        lines.append(f"    b[{i}]=lane/4<count ? y[(lane/4)*8+(lane%4)+{4 * i}] : 0;")
    lines += [
        "}",
        "static __device__ __forceinline__ void scatter(int *out,const int *dst,int lane,int count,const int *c) {",
    ]
    for i in range(4):
        col = f"(2*(lane%4)+{i % 2})"
        lines.append(
            f"    if({col}<count) STORE(out[16*dst[{col}]+lane/4+{8 * (i // 2)}],c[{i}]);"
        )
    lines += ["}"]
    return "\n".join(lines) + "\n"


def generate(sections):
    need(
        set(sections) == set(PINS)
        and OP in sections["mma.cuh"][0]
        and "tile_y_j_sup" in sections["mmq.cuh"][1]
        and "col_low" in sections["mmid.cu"][0],
        "incomplete stock evidence",
    )
    code = shared()
    gpu = (
        "#define STORE(place,value) ((place)=(value))\n"
        + code
        + r"""
// Each job references two independent J8 intervals or a single remainder.
// The host verifies expert identity, lengths and destination bijection.
extern "C" __global__ void im_fragment(const int *weights,const int *compact,
    const Job *jobs,const int *dst,int *out,int n,int count) {
    if(blockDim.x!=32 || blockDim.y!=1 || blockDim.z!=1 || blockIdx.x>=count) return;
    const Job j=jobs[blockIdx.x];
    if(j.e<0 || j.e>=256 || j.first<=0 || j.first>8 || j.second<0 || j.second>8 ||
       (j.second && j.first!=8) || n<=0 || n>2048 || j.start<0 || j.start>n-j.first-j.second) return;
    const int lane=threadIdx.x;
    int a[4];
    fragment(weights+j.e*128,lane,a);
"""
    )
    for half, field in enumerate(("first", "second")):
        gpu += f"""    if(j.{field}) {{
        int b[2],c[4]={{0,0,0,0}};
        columns(compact+(j.start+{8 * half})*8,lane,j.{field},b);
        asm volatile("{OP} {{%0,%1,%2,%3}}, {{%4,%5,%6,%7}}, {{%8,%9}}, {{%0,%1,%2,%3}};"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        scatter(out,dst+j.start+{8 * half},lane,j.{field},c);
    }}
"""
    host = Path(__file__).with_suffix(".cpp").read_text()
    need(host.count("// INSERT_LANES") == 1, "missing simulator")
    return (gpu + "}\n").encode(), host.replace("// INSERT_LANES", code).encode()


def inspect_ptx(ptx):
    text = ptx.decode("ascii")
    need(
        re.findall(r"^\.target (\S+)", text, re.MULTILINE) == ["sm_86"]
        and re.findall(r"\.entry (\w+)\(", text) == list(ENTRIES),
        "wrong target",
    )
    matches = re.findall(
        re.escape(OP) + r"\s+\{([^}]+)\},\s*\{([^}]+)\},\s*\{([^}]+)\},\s*\{([^}]+)\};",
        text,
    )
    need(len(matches) == text.count("mma.sync") == 2, "wrong instruction count")
    regs = [[re.findall(r"%r[0-9]+", s) for s in group] for group in matches]
    need(
        all(
            [len(set(x)) for x in group] == [4, 4, 2, 4] and group[0] == group[3]
            for group in regs
        )
        and regs[0][1] == regs[1][1],
        "unshared fragment",
    )
    # In this pinned scalar PTX, require exactly one occurrence per A word
    # outside the instructions themselves, a global load before either use.
    # This rejects aliases, hidden clobbers and copies, even in predicated code.
    first, between, after = text.split(OP)
    for reg in regs[0][1]:
        uses = [
            line.strip() for line in text.splitlines() if re.search(reg + r"\b", line)
        ]
        need(
            len(uses) == 3
            and uses[0] in first
            and uses[0].startswith("ld.global.u32")
            and all(line.startswith(OP) for line in uses[1:])
            and all(group[0].count(reg) == group[2].count(reg) == 0 for group in regs),
            "clobbered fragment",
        )
    need(not any("mma.sync" in x for x in (first, between, after)), "unexpected opcode")
    return {"opcode": OP, "registers": regs, "physical_loads": None}
