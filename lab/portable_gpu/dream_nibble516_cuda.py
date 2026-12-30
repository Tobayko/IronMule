"""Lower a proven unsigned high fragment and an exact binary correction.

The compiler reads a typed, finite construction. Neither the integer proof
nor any checkpoint can supply source text, flags, paths or launch dimensions.
"""

from ironmule._experience_store import encode, sha
from ironmule.expert_transfer import Action

from . import dream_lanes495_cuda as g
from . import dream_nibble514_exact as oracle
from .dream_match import need

FREEZE = "4449d40b3f465f1496f04f9b0d0c6e0a3f20d4789f2d95e6987ce811352366fa"
ARITHMETIC = "5cad9925445cd2c90eb96048558406c98409606f991d022ed69e921ef1b072f1"
DOT = """if (high) {
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+r"(C.x[0]), "+r"(C.x[1]), "+r"(C.x[2]), "+r"(C.x[3])
                        : "r"(A.x[0]), "r"(A.x[1]), "r"(A.x[2]), "r"(A.x[3]), "r"(B.x[0]), "r"(B.x[1]));
                } else mma(C,A,B);"""
DM = "const float2 dm=gathered433[l/2];"
DS = "const float2 ds=__half22float2(((const half2 *)slab)[36*j+g%4]);"
WIDE = "scale495[l]=__half22float2(kept433[l]);"
EXPAND = "A.x[l]=im275_expand(packed[l], high);"


def symbol(action):
    need(
        type(action) is Action and action.correction in ("x", "y"), "unknown correction"
    )
    return "im_nibble516_" + action.key


def lower(parent, route, action, selected):
    """Use only the two inverse locations justified by the scalar witness."""
    target = symbol(action)
    p = action.program
    n = 4 if p.paired else 2
    text = g.lower(parent, p, route).decode("utf8")
    need(
        type(selected) is dict
        and selected["source"] == [240, 0, False]
        and selected["exponent"] == 4
        and selected["word_mask"] == 0xF0F0F0F0,
        "unsupported integer proposal",
    )
    mask = f"0x{selected['word_mask']:08x}u"
    inverse = f"0x1p-{selected['exponent']}f"
    text = g.CHANGE(
        text,
        EXPAND,
        "A.x[l]=high ? (unsigned(packed[l]) & "
        + mask
        + ") : im275_expand(packed[l], 0);",
        n,
    )
    text = g.CHANGE(text, "mma(C,A,B);", DOT, n)
    late = "\n                    if (high) ds.x*=" + inverse + ";"
    if action.correction == "y":
        text = g.CHANGE(text, DS, DS.removeprefix("const ") + late, n)
    else:
        if p.mask & 10:
            early = f"\n                if ((l & 1) && (({p.mask}u >> l) & 1u)) scale495[l].x*={inverse};"
            text = g.CHANGE(text, WIDE, WIDE + early, n)
        if p.mask & 10 != 10:
            late = f"\n                    if (high && !(({p.mask}u >> (g & 3)) & 1u)) dm.x*={inverse};"
            text = g.CHANGE(text, DM, DM.removeprefix("const ") + late, n)
    need(
        text.count("sum[l] += dm.x*ds.x*C.x[l];")
        == text.count("sum[l] += dm.y*ds.y;")
        == n
        and text.count("tile<16,8,int> C;") == n
        and text.count(DOT) == n
        and text.count("C.x[") == 5 * n
        and text.count("const int g=2*pair+high;") == n
        and text.count("18720, stream>>>") == 1,
        "arithmetic envelope changed",
    )
    stub = g.wrap(text.encode("utf8"), p)
    stub = g.CHANGE(stub, "inspect495_" + p.key, "inspect516_" + action.key)
    stub = g.CHANGE(stub, g.symbol(p), target, 2)
    header = g.CHANGE(text, g.symbol(p), target, 2).encode("utf8")
    return header, stub


def prepare(stock, raw, parents, proof, scalar, freeze):
    need(
        sha(freeze) == FREEZE
        and sha(encode(oracle.audit(scalar)) + b"\n") == ARITHMETIC,
        "unsealed decision or scalar witness",
    )
    oracle.prepare(proof)
    high = proof["per_nibble"]["high"]["selected"]
    need(
        sha(stock[g.base.INSTANTIATION]) == g.g.UNIT
        and tuple(map(sha, parents)) == (g.PARENT, g.PAIRED),
        "different scope",
    )
    schedule, route = g.schedule()
    coverage = [g.channels.verify(schedule, route, grouped=p) for p in (False, True)]
    recipe = g.base.compile_steps(raw, False)
    units = {}
    entries = {}
    files = {}
    for i, programs in enumerate(g.channels.panel()):
        for correction in ("x", "y"):
            tag = correction + str(i)
            bodies = []
            arms = []
            for p in programs:
                action = Action(p, correction)
                parent = parents[int(p.paired)]
                header, stub = lower(parent, route, action, high)
                arms.append(action.key)
                bodies.append(stub)
                entries[action.key] = {
                    "name": symbol(action),
                    "unit": tag,
                    "full": sha(header),
                    "stub": sha(stub.encode()),
                    "parent": sha(parent),
                    "program": [p.paired, p.segmented, p.mask],
                    "correction": correction,
                    "estimate": action.estimate,
                    "control": "ec" if p.paired else "sgc",
                }
            code = g.CHANGE(
                stock[g.base.INSTANTIATION].decode("utf8"),
                "DECL_MMQ_CASE(GGML_TYPE_Q4_K);",
                "\n".join(bodies),
            )
            need(
                code.count("<<<") == len(arms) == 8
                and all(code.count(entries[k]["name"]) == 2 for k in arms),
                "unbound compiler targets",
            )
            content = code.encode()
            sources = stock | {g.base.INSTANTIATION: content}
            units[tag] = {
                "files": sha(encode({k: sha(v) for k, v in sources.items()})),
                "source": sha(content),
                "arms": arms,
            }
            files[tag] = sources, recipe
    need(
        len(entries) == len({r["full"] for r in entries.values()}) == 128,
        "incomplete interventions",
    )
    return files, {
        "units": units,
        "entries": entries,
        "writer": g.WRITER,
        "protocol": FREEZE,
        "witness": ARITHMETIC,
        "coverage": coverage,
        "recipe": sha(encode(recipe)),
        "shared_bytes": 18720,
        "device": False,
        "grant": False,
    }
