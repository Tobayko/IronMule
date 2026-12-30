"""Independent reconstruction across periods, including unchanged predecessor controls."""

from ironmule._experience_store import encode, sha

from . import dream_pipeline447_audit as controls
from . import dream_slots464_seal as numerical
from . import dream_slots465_probes as checks
from .dream_match import need

study = numerical.study
tr = study.tr
gen = tr.gen
flow = checks.flow
get = study.get
same = study.same
PROTOCOL = "1afc4fbc0886a5ebe419e48dfb44c51aa2a176c09518b8c79590f32cc5dc618f"
PARENTS = (
    "check446.z",
    "attest447.json",
    *(
        f
        for arm in gen.ANCESTORS
        for f in ("asm-" + arm + ".json", "sass-" + arm + ".z")
    ),
)


def prove(k, p, body, ts, cols, info, period):
    path = gen.base.path(k)
    output = flow.prove(path, p, body, ts, cols, period)
    negative = checks.check_stream(p, body, info["registers"], path, period, ts, output)
    masks = checks.adversary.coverage(p, ts, cols, k)
    exchange = checks.generations(p, body, path, period)
    need(
        len(negative) == 18 + 4 * period and len(masks) == 5 and len(exchange) == 9,
        "changed challenge",
    )
    return {
        "proof": output,
        "section": info["code"],
        "changed_operands": negative,
        "changed_masks": masks,
        "crossed_generations": exchange,
    }


def control(raw):
    pins = study.proof.build.root.PINS
    need(
        all(sha(raw[f]) == pins[f] for f in (*PARENTS, "check445.z", "attest448.json")),
        "untrusted archive",
    )
    rows = controls.earlier.expand(raw)
    plan = get(rows, "launch")
    pre = get(controls.earlier.ptx.expand(raw), "launch")
    result = {}
    for k in gen.ANCESTORS:
        p, body, ts, cols, info = controls.bundle(raw, rows, plan, pre, k)
        tested = prove(k, p, body, ts, cols, info, 1)
        here = tested["proof"]
        old = get(raw, "attest447")["programs"][k]
        original = old["bindings"]
        earlier = get(raw, "attest448")["images"][k]
        banks = earlier["bank_model"]
        same(tested["section"], old["section"])
        same(here["roots"]["registers"], original["operands"]["registers"])
        same(here["exits"], original["outputs"])
        same(here["output_dependencies"], original["store_dependencies"])
        same(here["exit_path"], original["exit_path"])
        same(here["windows"], earlier["window_map"])
        same(here["traffic"]["signatures"], banks["signatures"])
        same(here["traffic"]["by_slot"][0], banks["per_k"])
        same(here["traffic"]["wave_counts"], [banks["waves"]] * 8)
        same(here["traffic"]["extra_rounds"], [banks["extra_rounds"]] * 8)
        need(here["extra_words"] == 4096 * int(k.endswith("2")), "wrong repeat count")
        result[k] = tested
    return result


def traces(program, docs, k):
    values = [
        row
        for row in docs["steps"]
        if row["arm"] == k and row["mode"] in ("stress", None)
    ]
    need([v["index"] for v in values] == [4, 0, 1, 2, 3], "missing panels")
    rows = []
    for record in [*values[1:], values[0]]:
        raw = study.unpack(record["trace"], program)
        rows.append(list(tr.contract.TRACE.iter_unpack(raw[tr.ptx.REPORT.size + 4 :])))
    return rows


def bundle(raw, docs, k):
    p = tr.machine(raw, k)
    info = get(raw, "asm-" + k)["image"]
    text = study.proof.text(raw["sass-" + k + ".z"], 512 << 10)
    body = study.proof.listing.parse(text, info, k)
    cols = docs["freeze"]["design"]["spec"]["main"]["columns"]
    return p, body, traces(p, docs, k), cols, info


def replay(raw):
    need(sha(raw["protocol465.md"]) == PROTOCOL, "unknown semantic plan")
    same(numerical.replay(raw), get(raw, "result464"))
    parent = control(raw)
    docs = numerical.docs(raw)
    reported = get(raw, "result464")["programs"]
    result = {}
    for k in gen.ARMS:
        base = gen.ancestor(k)
        period = tr.period(k)
        verified = prove(base, *bundle(raw, docs, k), period)
        here = verified["proof"]
        same(here["roots"]["trace"], parent[base]["proof"]["roots"]["trace"])
        same(here["extra_words"], reported[k]["extra_words_per_cta"])
        same(
            [v["header_minus_wait"] > 0 for v in here["windows"]],
            reported[k]["header_late"] * (8 // period),
        )
        result[k] = verified
    challenges = {}
    for key in ("changed_operands", "changed_masks", "crossed_generations"):
        challenges[key] = [
            sum(len(v[key]) for v in rows.values()) for rows in (parent, result)
        ]
    return {
        "schema": "ordered_terms_across_stages/v1",
        "parent": parent,
        "treatments": result,
        "corruptions": challenges,
        "digest": sha(encode(result)),
        "adopt": False,
        "g2": False,
        "activation_checked": False,
        "device_execution": False,
        "timing": None,
    }
