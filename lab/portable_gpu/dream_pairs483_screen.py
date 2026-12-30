"""Bundle offline screen targets and force the guarded probes to stay live.

Only the representative translation unit is reduced. Every dependency
comes from the pin-checked full study. There is no mechanism to run
the resulting binary or authorize a serving change.
"""

import re

from ironmule._experience_store import encode, sha

from . import dream_pairs480_build as prior
from . import dream_pairs480_host as address
from . import dream_pairs482_image as image
from .dream_match import need

PROTOCOL = "b7d2a3558e276f124d47ae5ca0173c4a597b2906c17452c00abeec0032a329fc"
UNIT = "2ab47361d40a9ece25406c20693424a466c93bcb5cdb5c06cee8f9d03a806beb"
BASE = image.BASE
CUDA = prior.gen
REFERENCES = (BASE, *CUDA.ARMS)
NEW = tuple("c" + v for v in CUDA.ARMS)
ORDER = REFERENCES + NEW
GUARD = "    if (code480>ncols) return;\n"
WORDS = re.compile(r"\bim(?:275|418|433|440|480)_[a-z_0-9]+\b")


def symbol(a):
    need(type(a) is str and a in ORDER, "unregistered screen target")
    name = CUDA.SYMBOL if a == BASE else CUDA.name(a[-2:])
    return name.replace("im_pairs480_", "im_check483_") if a in NEW else name


def chunk(body, arm):
    """Select a checked declaration, not the broad host dispatcher."""
    need(
        type(arm) is str
        and arm in REFERENCES
        and sha(body) == (CUDA.PARENT if arm == BASE else address.PINS[arm]),
        "unknown kernel",
    )
    code = body.decode("utf8")
    macro = CUDA.ORIGINAL if arm == BASE else CUDA.MARKER
    start = "#ifdef " + macro + "\n"
    end = "\n#endif\nstruct mmq_args {"
    need(code.count(start) == 2 and code.count(end) == 1, "wrong boundaries")
    section = code[code.index(start) + len(start) : code.index(end)]
    need(
        section.count(symbol(arm)) == 1
        and section.count("__global__") == 1
        and section.count("__launch_bounds__(256, 1)") == 1
        and section.count("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860") == 2,
        "unexpected kernel geometry",
    )
    return section


def guard(section, a):
    need(a in NEW and GUARD not in section, "wrong control")
    arm = a[1:]
    token = CUDA.probe(arm)
    need(
        section.count(token) == 1
        and section.count(symbol(arm)) == 1
        and symbol(a) not in section,
        "probe scope",
    )
    # Keep the identical branch in both treatment and probe-only cells.
    result = section.replace(token, token + GUARD).replace(symbol(arm), symbol(a))
    need(
        result.replace(GUARD, "").replace(symbol(a), symbol(arm)) == section,
        "different intervention",
    )
    return result


def wrap(section, a):
    """Do not modify even a helper expression when avoiding name collisions."""
    target = symbol(a)

    def suffix(m):
        return m[0] + "_s" + a

    revised = WORDS.sub(suffix, section)
    need(
        revised.replace("_s" + a, "") == section and revised.count(target) == 1,
        "helper alias",
    )
    stub = """
void inspect483_@ARM@(
        const char *x, const char *gate, const int *y,
        const int32_t *ids, const ggml_cuda_mm_id_tile_spec *specs,
        float *dst, int ncols, ggml_glu_op op, float limit, cudaStream_t stream) {
    if (ncols<16 || ncols>2048 || (ncols%8)!=0) return;
    const dim3 grid(static_cast<unsigned>(ncols/8+256),8,1);
    const dim3 block(32,8,1);
    @TARGET@<8><<<grid,block,18720,stream>>>(x,gate,y,ids,specs,dst,ncols,op,limit);
}
"""
    return revised + stub.replace("@ARM@", a).replace("@TARGET@", target)


def screen(stock, raw, plan):
    need(
        sha(raw["plan483.md"]) == PROTOCOL and sha(stock[prior.INSTANTIATION]) == UNIT,
        "wrong screen scope",
    )
    official, steps = prior.propose(stock, raw)
    need(encode(plan) == encode(official), "wrong frozen study")
    base = prior.parent(stock, raw)
    sections = {BASE: chunk(base, BASE)}
    for arm in CUDA.ARMS:
        header = CUDA.lower(base, arm)
        address.inspect(base, header, arm)
        sections[arm] = chunk(header, arm)
    for a in NEW:
        sections[a] = guard(sections[a[1:]], a)
    parts = {a: wrap(s, a) for a, s in sections.items()}
    text = stock[prior.INSTANTIATION].decode("utf8")
    token = "DECL_MMQ_CASE(GGML_TYPE_Q4_K);"
    need(text.count(token) == 1 and list(parts) == list(ORDER), "different generation")
    body = text.replace(token, "\n".join(parts.values()))
    need(
        body.count("<<<") == len(ORDER)
        and body.count(GUARD) == len(NEW)
        and all(body.count(symbol(a)) == 2 for a in ORDER),
        "wrong number of targets",
    )
    files = stock | {prior.INSTANTIATION: body.encode("utf8")}
    parameters = steps["reader"]
    return (
        files,
        parameters,
        {
            "plan": PROTOCOL,
            "prior_plan": sha(encode(plan)),
            "order": list(ORDER),
            "sources": sha(encode({k: sha(v) for k, v in files.items()})),
            "unit": sha(files[prior.INSTANTIATION]),
            "recipe": sha(encode(parameters)),
            "toolchain": plan["toolchain"],
            "kernels": {
                a: {
                    "symbol": symbol(a),
                    "core": sha(sections[a].encode("ascii")),
                    "lowered": sha(parts[a].encode("ascii")),
                    "reference": a in REFERENCES,
                    "has_guard": a in NEW,
                }
                for a in ORDER
            },
            "execute": False,
            "service": False,
            "screen_only": True,
        },
    )
