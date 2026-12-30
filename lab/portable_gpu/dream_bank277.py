"""Factor repeated half conversions by equivalence of their warp input maps."""

from ironmule._experience_store import encode, sha

from . import dream_bank275 as generated
from . import dream_tail262 as inspect
from .dream_match import need

ARM = "permuted"
CONTROL = "a6f681cb97d270a375a76418a1a87cae0ef6732ce1df501da1a5fb28063ee804"
PARENT = "17c19ba53f50eb23a176ebaeeec42c4ed8b3b87cf2bcc5f0c2351f092bf39aa5"


def dependence(side, lane, output):
    need(side in ("row", "column") and 0 <= lane < 32 and 0 <= output < 4, "lane")
    if side == "row":
        return lane // 4 + 8 * (output // 2)
    return 2 * (lane % 4) + output % 2


def factors(side):
    access = [tuple(dependence(side, lane, l) for lane in range(32)) for l in range(4)]
    representatives = [access.index(v) for v in dict.fromkeys(access)]
    uses = [representatives.index(access.index(v)) for v in access]
    # Prove the coalescing for every lane, including the second fused row.
    need(
        all(access[i] == access[representatives[u]] for i, u in enumerate(uses)),
        "bad factor",
    )
    return {"read": representatives, "use": uses}


def propose(expanded, permuted):
    counts = []
    for f, tag in ((expanded, CONTROL), (permuted, PARENT)):
        raw = inspect.expand(f)
        need(sha(raw) == tag, "unverified device observation")
        _, body, _ = raw.split(b"bar.sync")
        counts.append(body.count(b"cvt.f32.f16"))
    x, y = factors("row"), factors("column")
    prediction = 8 * 2 * (len(x["read"]) + len(y["read"]))
    need(counts[0] == prediction < counts[1], "no conversion opportunity")
    return {
        "parent": PARENT,
        "control": CONTROL,
        "casts": counts,
        "forecast": prediction,
        "row": x,
        "column": y,
        "clock_prediction": None,
        "permit": False,
    }


def factor(body, proposal):
    start = body.index(
        "#pragma unroll\n                for (int l=0; l<4; ++l) {\n                    const int r"
    )
    end = body.index("\n                }", start) + len("\n                }")
    out = []
    for i, l in enumerate(proposal["row"]["read"]):
        out.append(
            f"                const int r{i}=threadIdx.y*16+tile<16,8,int>::get_i({l});"
        )
        out.append(
            f"                const float2 dm{i}=__half22float2(((const half2 *)tile_x)[im275_dm(r{i},g)]);"
        )
    for i, l in enumerate(proposal["column"]["read"]):
        out.append(f"                const int j{i}=tile<16,8,int>::get_j({l});")
        out.append(
            f"                const float2 ds{i}=__half22float2(((const half2 *)slab)[36*j{i}+g%4]);"
        )
    for l, (i, j) in enumerate(
        zip(proposal["row"]["use"], proposal["column"]["use"], strict=True)
    ):
        out.append(f"                sum[{l}] += dm{i}.x*ds{j}.x*C.x[{l}];")
        out.append(f"                sum[{l}] += dm{i}.y*ds{j}.y;")
    return body[:start] + "\n".join(out) + body[end:]


def generate(stock, policy, inventory, contrast, observations, proposal):
    need(encode(proposal) == encode(propose(*observations)), "different contraction")
    original = generated.generate(stock, policy, ARM, inventory, contrast).decode()
    before = generated._BODY
    after = factor(before, proposal)
    changed = generated.once(original, before, after)
    need(generated.once(changed, after, before) == original, "unscoped change")
    return changed.encode()
