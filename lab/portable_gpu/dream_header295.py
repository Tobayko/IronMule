"""Generate C++20 with the same coefficient expressions and independent transfers.

The host functions simulate ownership and shuffles, never a GPU cache.
Use the V278 pre-activation challenge and its independent coordinate reader.
"""

from ironmule._experience_store import encode, sha

from . import dream_bank279 as old
from . import dream_header293 as emit
from .dream_match import need

planner = emit.planner


def loaders(arm, design):
    if arm == planner.SCALAR:
        return "\n".join(
            f"    U w{i}; std::memcpy(&w{i},raw+{4 * i},4);" for i in range(4)
        )
    if arm == planner.WIDE:
        return """
    U words[4];
    std::memcpy(words,raw,16);
    const U w0=words[0], w1=words[1], w2=words[2], w3=words[3];"""
    need(arm == planner.PEER, "missing loader")
    program = design["exchange"]
    begin = program["bases"]
    steps = program["moves"]
    need(len(begin) == len(steps) == 2 and sorted(begin) == [0, 2], "bad exchange")
    lines = [
        "    U pair[2][4]{};",
        *(
            f"    std::memcpy(pair[{i}],raw+{4 * base},8);"
            for i, base in enumerate(begin)
        ),
    ]
    for pos, (a, b) in enumerate(steps, 2):
        lines += [
            f"    pair[0][{pos}]=pair[1][{b}];",
            f"    pair[1][{pos}]=pair[0][{a}];",
        ]
    lines.extend(
        [
            "    const U *mine=pair[half_index];",
            "    const U w0=mine[0], w1=mine[1], w2=mine[2], w3=mine[3];",
        ]
    )
    return "\n".join(lines)


def decode(arm, design):
    return f"""
[[gnu::noinline]] static Header293 read_{emit.name(arm)}(const Q4 &x, int half_index) {{
    require(half_index==0 || half_index==1);
    const auto *raw=reinterpret_cast<const unsigned char *>(&x);
    require(reinterpret_cast<uintptr_t>(raw)%16==0);
{loaders(arm, design)}
{emit.operands(arm, design)}
    return {{dm293,sc293,mn293}};
}}
"""


def program(stock, raw, design):
    need(
        sha(stock) == planner.history.OTHER["lab/portable_gpu/dream_bank279.cpp"]
        and encode(design) == encode(planner.plan(raw)),
        "different host target",
    )
    inserted = "struct Header293 {U base,sc,mn;};\n"
    inserted += "".join(decode(k, design) for k in planner.ARMS)
    inserted += (
        """
static uint64_t visits[3]{};
template<int Arm> static Header293 checked_header(const Q4 &b, int half) {
    const Header293 expected{b.dm,unpack(b,half),unpack(b,half+2)};
    static_assert(0<=Arm && Arm<3);
    ++visits[Arm];
    Header293 x{};
"""
        + "\n".join(
            f"    if constexpr (Arm=={i}) x=read_{emit.name(arm)}(b,half);"
            for i, arm in enumerate(planner.ARMS)
        )
        + """
    require(x.base==expected.base && x.sc==expected.sc && x.mn==expected.mn);
    return x;
}
"""
    )
    once = emit.cuda.once
    text = once(stock.decode(), "struct Left {", inserted + "\nstruct Left {")
    text = once(text, "template<class View>", "template<class View, int Arm>")
    for i, layout in enumerate(("packed", "separate", "permuted")):
        text = once(text, f"matrix<{layout}>(", f"matrix<packed,{i}>(")
    text = once(
        text,
        "    return 0;",
        "    for(auto count:visits) require(count==uint64_t(cases)*8*8*256);\n    return 0;",
    )
    text = once(
        text,
        "        const U s=unpack(b,half), m=unpack(b,half+2);",
        """        const Header293 z=checked_header<Arm>(b,half);
        const U s=z.sc, m=z.mn;""",
    )
    for term in ("lo", "hi"):
        text = once(text, term + "(b.dm)", term + "(z.base)")
    return text.encode()


def warp(design, observations):
    return old.header(design["solver"], observations, old.change.propose(*observations))
