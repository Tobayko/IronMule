"""Checked C++20 projection of the two warps' dataflow on CPU tiles.

The model reads the exact writer and source-lane expressions emitted for
each arm. A different producer can be wrong even when coefficients happen
to be equal. Track every producer's unique eight consumers, including
inactive columns. No simulated clock is used for model selection.
"""

import zlib

from ironmule._experience_store import encode, sha

from . import dream_matrix419 as parent
from . import dream_warp433 as gen
from .dream_match import need

planner = gen.planner
host = parent.host
once = gen.once
ARMS = tuple(x + u for x in planner.PARENTS for u in ("", *planner.ACTIONS))

_CHANNELS = r"""
struct Envelope433 {
    int row,group;
    U packed,mask;
    float2 widened;
};
struct Left {
    Envelope433 wire[256][4]{};
"""
_STORE = r"""            if constexpr (T::transport==0) {
                shared.put_pair(2*T::im275_dm(r,4*h+l),__half22float2(word));
            } else {
                auto &reg=out.wire[tid][l];
                require(reg.mask==0);
                reg.row=r;
                reg.group=4*h+l;
                if constexpr (T::transport==1)
                    reg.widened=__half22float2(word);
                else
                    reg.packed=word;
                reg.mask=256;
            }
"""
_FINISH = r"""    if constexpr (T::transport==0) {
        for (int r = 0; r < 128; ++r)
            for (int g = 0; g < 8; ++g)
                out.dm[r][g] = shared.get_pair(2*T::im275_dm(r,g));
        shared.finish(128*(32 + 16));
    } else {
        shared.finish(128*32);
    }
}

template<class T> static float2 scale433(Left &x, int r, int g, int warp, int lane, int l, int j) {
    if constexpr (T::transport==0) {
        return x.dm[r][g];
    } else {
        const int from=T::im433_owner(lane,l/2,g);
        require(from>=0 && from<32 && 0<=j && j<8);
        auto &source=x.wire[32*warp+from][g&3];
        require(source.row==r && source.group==g && (source.mask&256) && !(source.mask&(1u<<j)));
        source.mask|=1u<<j;
        if constexpr (T::transport==1) return source.widened;
        return __half22float2(source.packed);
    }
}
"""


def _structure(template):
    need(sha(template) == host.HOST, "unsupported projection")
    cpp = template.decode("ascii")
    for unused in (
        "static U __ushort_as_half(uint16_t x) { return x; }\n",
        "static U __halves2half2(U a, U b) { return a | (b << 16); }\n",
        "static uint4 make_uint4(U a, U b, U c, U d) { return {a, b, c, d}; }\n",
    ):
        cpp = once(cpp, unused, "")
    cpp = once(cpp, "struct Left {\n", _CHANNELS)
    cpp = once(
        cpp,
        "const int h = tid%2, r = tid/2;",
        "const int h = tid%2, r = T::im418_writer(tid);",
    )
    a = host._slice(
        cpp, "            const int p = T::im275_dm(r,4*h+l);", "        }\n    }"
    )
    cpp = once(cpp, a, _STORE)
    key = "    for (int r = 0; r < 128; ++r)\n        for (int g = 0; g < 8; ++g)"
    a = host._slice(cpp, key, "template<class T> static void activations")
    cpp = once(cpp, a, _FINISH + "\n")
    cpp = once(
        cpp,
        "const auto dm = x.dm[r][g], ds = y.ds[j][g];",
        "const auto dm = scale433<T>(x,r,g,warp,t,l,j), ds = y.ds[j][g];",
    )
    return once(
        cpp,
        """        }
    }
    for (auto &row : completed)""",
        """            if constexpr (T::transport!=0) {
                for (auto &s:x.wire) for (auto &item:s) require(item.mask==511);
            }
        }
    }
    for (auto &row : completed)""",
    )


def _line(text, prefix):
    need(text.count(prefix) == 1, "unknown channel expression")
    at = text.index(prefix)
    return text[at : text.index("\n", at) + 1]


def _projection(text, arm, plain):
    # The checked source is reconstructed before this point. Only transfer
    # and producer operations may differ from the original Q and Y paths.
    changed = arm not in planner.PARENTS
    parent_name = arm[:-2] if changed else arm
    mode = arm[-2] if changed else "s"
    writer = _line(text, "IM275_FN int im418_writer(")
    need(text.count(gen.old.MAPPED) == 1, "unbound writer")
    tags = writer.replace("IM275_FN ", "static ")
    index = {"s": 0, "f": 1, "h": 2}[mode]
    if index:
        need(
            "im275_dm" not in text
            and gen.STORE not in text
            and gen.READ not in text
            and text.count(gen._consumer(planner.TRANSPORT[mode])) == 1
            and text.count("gathered433[l/2]") == 1,
            "stale producer",
        )
        tags += _line(text, "IM275_FN int im433_owner(").replace("IM275_FN ", "static ")
    else:
        need(
            text.count(gen.STORE) == text.count(gen.READ) == 1
            and "im433_owner" not in text,
            "stale control",
        )
    base = parent_name[:-1]
    contract = host._emulate(plain, gen.old.gen.planner.treatment(base))
    return once(
        contract,
        "struct Matrix_" + base + " {",
        "struct Matrix_"
        + arm
        + " {\n    static constexpr int transport="
        + str(index)
        + ";\n"
        + tags,
    )


def program(template, raw, design, headers):
    need(
        encode(design) == encode(planner.plan(raw)) and set(headers) == set(ARMS),
        "unbound transport",
    )
    stock = zlib.decompress(raw["stock293.z"])
    setup = gen.old.gen.planner.plan(raw)
    plain = {
        k: gen.old.gen.generate(stock, raw, setup, k).decode("ascii")
        for k in ("lx", "x")
    }
    prior = gen.old.planner.plan(raw)
    declarations = host.old.decode(
        host.gen.planner.CONTROL, host.gen.base.planner.plan(raw)
    )
    selectors = []
    for arm in ARMS:
        control = arm in planner.PARENTS
        source = (
            gen.old.generate(stock, raw, prior, arm)
            if control
            else gen.generate(stock, raw, design, arm)
        )
        need(sha(source) == headers[arm], "wrong device digest")
        base = arm if control else design["cases"][arm]["base"]
        declarations += _projection(source.decode("ascii"), arm, plain[base[:-1]])
        selectors.append(
            f'    if (!std::strcmp(argv[1],"{arm}")) dispatch=project<Matrix_{arm}>;'
        )
    cpp = once(_structure(template), "    // IM415_SELECT", "\n".join(selectors))
    return cpp.encode("ascii"), declarations.encode("ascii")
