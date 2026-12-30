"""Independent, replayable structural checks on V446, without executing code."""

from ironmule._experience_store import encode, sha

from . import dream_pipeline446_audit as earlier
from . import dream_pipeline447_probes as checks
from .dream_match import need

finish = checks.finish
si = finish.si
link = earlier.link
get = earlier.get
ARMS = earlier.ARMS
PINS = {
    "attest446.json": "c83b7f74d510f4ac0246c2d2083711aa073a18d9694f7e008a07916eb464f11f",
    "private446.json": "901f95c679f3b3f478dc8faf8983cbf4eb0c83210840d9eab1d2c348e314177a",
    "check446.z": "4d7bf3b3f0115483116004530e08240d9305531984339c78d648aba44b67fddb",
}


def integrity(raw):
    need(all(sha(raw[f]) == pin for f, pin in PINS.items()), "changed V446")
    docs = earlier.expand(raw)
    earlier.same(earlier.validate(raw, docs, True), get(raw, "attest446"))
    plan = get(docs, "launch")
    pre = get(earlier.ptx.expand(raw), "launch")
    return docs, plan, pre


def bundle(raw, docs, plan, pre, arm):
    path = si.ir.gen.path(arm)
    info = get(raw, "asm-" + arm)["image"]
    text = link.disassembly(raw, arm)
    p = si.decode(text, info, arm)
    body = si.listing.parse(text, info, arm)
    need(p.report() == plan["arms"][arm]["program"], "wrong machine program")
    cols = pre["oracle"][str(path.local.width)]["columns"]
    tr = [finish.rows(p, docs[f"trace-m{arm}a{i}.z"]) for i in range(5)]
    return p, body, tr, cols, info


def replay(raw):
    inputs = integrity(raw)
    observations = {}
    operands = masks = stores = 0
    for k in ARMS:
        p, body, tr, cols, info = bundle(raw, *inputs, k)
        ok, _ = finish.prove(k, p, body, tr, cols)
        tests = checks.path(k, p, body, info["registers"], tr, ok)
        extra = checks.coverage(p, tr, cols, k)
        stores += len(ok["outputs"])
        operands += len(tests)
        masks += len(extra)
        observations[k] = {
            "bindings": ok,
            "operand_faults": tests,
            "trace_faults": extra,
            "section": info["code"],
        }
    need((operands, masks, stores) == (298, 70, 36), "challenge counts")
    return {
        "protocol": "ordered_operand_provenance/v1",
        "programs": observations,
        "challenge_sha256": sha(encode(observations)),
        "operand_rejections": operands,
        "mask_rejections": masks,
        "store_routes": stores,
        "device_execution": False,
        "mufu_numerics_checked": False,
        "timing": None,
        "improves": [],
        "g2": False,
        "adopt": False,
    }
