"""Lower frozen device address expressions into a checked C++20 model.

This translates shared-memory ownership, masks and coefficient layout.
It cannot model CUDA visibility, denormal handling, instruction timing,
the fused GLU epilogue or service-visible token accuracy.
"""

import zlib

from ironmule._experience_store import encode, sha

from . import dream_header295 as old
from . import dream_matrix411 as gen
from .dream_match import need

HOST = "ecfa1500829b063aa63f06d17643b17d85b73f5e4d094d1c8272a3547ee01afa"
ARMS = (gen.planner.CONTROL, *gen.planner.ARMS)
once = gen.base.cuda.once


def _slice(src, first, last):
    need(src.count(first) == 1, "unknown producer")
    a = src.index(first)
    return src[a : src.index(last, a)]


def _stage(body, cfg):
    """Integer offsets replace pointer addition. No inactive global access."""
    move = _slice(
        body,
        "        if (v < 128)" if cfg["y"] else "        if (v < 144)",
        "            const unsigned addr =",
    )
    move = once(move, "const int * src", "const int src")
    move = once(move, "int * target", "int target")
    move += """
            require(!(src%4) && !(target%4));
            for (int i=0;i<4;++i)
                shared.put(target+i, valid ? input.read(src+i) : 0u);
        }
"""
    if cfg["y"]:
        head = gen._Y_HEADERS
        need(body.count(head) == 1, "missing header")
        head = once(head, "const int * header", "const int header")
        head = once(
            head,
            "*reinterpret_cast<const uint4 *>(header+36*j)",
            "input.header(header+36*j)",
        )
        head = once(head, "#pragma unroll\n", "")
        head = once(
            head,
            "reinterpret_cast<float2 *>(tile_y+576)[4*v+l]=__half22float2(coeff);",
            "shared.put_pair(tile_y+576+2*(4*v+l),__half22float2(coeff));",
        )
        move += head
    return move


def _consumer(body, cfg):
    if cfg["rhs"]:
        code = _slice(
            body,
            "            const unsigned v411=",
            "            const unsigned right=",
        )
        need(
            "B.x[0]=words411[2*high]; B.x[1]=words411[2*high+1];" in body,
            "different fragment selection",
        )
        return (
            """
        const int pair=g/2;
        const unsigned lane=t/4+8*(2*(g%2)+l);
"""
            + code
            + "        return int(i411);"
        )
    need("load_generic(B,slab+4+8*(g%4),36);" in body, "different B slab")
    return "        return 288*(g/4)+4+8*(g%4)+36*(t/4)+4*l;"


def _coefficient(body, cfg):
    if cfg["y"]:
        token = "const float2 ds=((const float2 *)(tile_y+576))["
        at = _slice(body, token, "];")[len(token) :]
        return "        return shared.get_pair(576+2*(" + at + "));"
    token = "const float2 ds=__half22float2(((const half2 *)slab)["
    at = _slice(body, token, "]);")[len(token) :]
    return "        return __half22float2(shared.get(288*(g/4)+" + at + "));"


def _emulate(text, cfg):
    prologue = _slice(text, "IM275_FN int im275_q", "#undef IM275_FN")
    need(prologue.count("IM275_FN ") == 5, "lost addressing rule")
    addr = prologue.replace("IM275_FN ", "static ")
    body = _slice(
        text, "static __device__ __forceinline__ void im275_process(", "\n}\n"
    )
    x, y = (str(x).lower() for x in (cfg["x"], cfg["y"]))
    store = (
        "((float2 *)tile_x)[im275_dm(r,4*half_index+l)]=__half22float2(dm*make_half2(sc, mn));"
        if cfg["x"]
        else "((half2 *)tile_x)[im275_dm(r,4*half_index+l)]=dm*make_half2(sc, mn);"
    )
    load = (
        "((const float2 *)tile_x)[im275_dm(r,g)]"
        if cfg["x"]
        else "__half22float2(((const half2 *)tile_x)[im275_dm(r,g)])"
    )
    need(
        body.count(store) == 1
        and body.count(load) == 1
        and f"int * tile_x = tile_y + {cfg['y_words']};" in body,
        "mismatched addressing",
    )
    return f"""
struct Matrix_{cfg["arm"]} {{
    static constexpr int pitch={cfg["row"]}, ysize={cfg["y_words"]};
    static constexpr bool x={x}, y={y};
    static_assert(4*(8+ysize+pitch*128)=={cfg["shared_bytes"]});
{addr}
    static void send(Source &input, Shared<ysize> &shared, int v, int kb0, int tile_y_j_sup) {{
        constexpr int y=0, tile_y=0, ncols_y=8, sz=36;
{_stage(body, cfg)}
    }}
    static int supply(int g,int t,int l) {{
{_consumer(body, cfg)}
    }}
    static float2 coefficient(Shared<ysize> &shared, int j, int g) {{
{_coefficient(body, cfg)}
    }}
}};
"""


def program(host, raw, design, headers):
    need(
        sha(host) == HOST and encode(design) == encode(gen.planner.plan(raw)),
        "host drift",
    )
    need(set(headers) == set(ARMS), "incomplete device binding")
    stock = zlib.decompress(raw["stock293.z"])
    command = old.decode(gen.planner.CONTROL, gen.base.planner.plan(raw))
    selectors = []
    for arm in ARMS:
        source = (
            gen.control(raw)
            if arm == gen.planner.CONTROL
            else gen.generate(stock, raw, design, arm)
        )
        need(sha(source) == headers[arm], "wrong device source")
        command += _emulate(source.decode("ascii"), design["cases"][arm])
        selectors.append(
            f'    if (!std::strcmp(argv[1],"{arm}")) dispatch=project<Matrix_{arm}>;'
        )
    return once(
        host.decode("ascii"), "    // IM415_SELECT", "\n".join(selectors)
    ).encode(), command.encode("ascii")
