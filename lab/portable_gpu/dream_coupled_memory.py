"""One fixed diagnosis with controls, learned prediction and a separate trace."""

from ironmule._experience_store import encode, sha

from . import dream_coupled_gpu as gpu
from . import dream_coupled_learning as learned
from . import dream_utility_screen as prior

p, need = prior.p, learned.need
PARENT = "982367375077547318314abf55c1829606ee7b9530356788730795ae535037e1"
PINS = {
    "forecast.md": "eaeee1f52d3fdccc5bd13cb973ef67ae92d8fb33360dba95f78edb946f4129a4",
    "check.py": "38a8854c5bd805dfdc99ccbc68b2c0c3dbc955d20a200a1fae24cd53562b5ad6",
}


def parent(db):
    prior.memory.parent(db)
    screen, bounds, branch = [
        p.plan.record(db, "utility_" + k) for k in ("screen", "bounds", "branch")
    ]
    need(
        screen
        and bounds
        and branch
        and sha(encode(screen["payload"])) == PARENT
        and screen["dependencies"] == [bounds["id"], branch["id"]]
        and sha(encode(bounds["payload"])) == prior.PARENT
        and sha(encode(branch["payload"])) == prior.bounds.PARENT
        and sha(db.read_artifact(bounds["id"], "bounds.json"))
        == bounds["payload"]["result"]
        and screen["payload"]["reject_duplicate_ablation"]
        and screen["payload"]["selection_prior"] is None,
        "unexpected parent filter",
    )
    return [screen["id"], bounds["id"], branch["id"]]


def plan():
    scope = p.scope(
        "coupled_clocks",
        "coupled_learning",
        "coupled_gpu",
        "coupled_memory",
        "utility_screen",
        "noise_http",
        "noise_margin",
        "noise_bound",
        "noise_veto",
        "delta_gpu",
    )
    for filename in ("profile_dream.py", "paired_watch.py"):
        scope["lab/portable_gpu/" + filename] = sha((p.ROOT / filename).read_bytes())
    return {
        "scope": scope,
        "parent": PARENT,
        "files": dict(PINS),
        "training": list(learned.TRAIN),
        "held": list(learned.HELD),
        "permutation_search": False,
        "choices": 15,
        "diagnostic_slots": 2,
        "http": learned.http.HISTORY,
        "profile": gpu.capture.CAPTURE,
        **p.plan.DENY,
    }


def files(folder):
    return {k: prior.bounds.inputs._pinned(folder / k, pin) for k, pin in PINS.items()}


def claim(store, folder):
    with p.locked(store) as db:
        deps = parent(db)
        files(folder)
        fixed = plan()
        return p.claim(db, "coupled_claim", fixed["scope"], fixed, deps)


def analyze(path):
    report = learned.replay()
    device = gpu.extract(path)
    return {"report": report, "profile": device, "causal_proof": False, **p.plan.DENY}


def summarize(result):
    study = result["report"]
    counts = study["diagnostic"]["primary"]
    need(
        study["retire"] is (not all(study["checks"].values())),
        "inconsistent conclusion",
    )
    return {
        "evidence": sha(encode(result)),
        "retire": study["retire"],
        "checks": study["checks"],
        "tail_only_insufficient": counts["impossible"]["tail_only"],
        "duration_binds": counts["duration_binds"],
        "observed_controls": counts["all_above_larger_placebo"],
        "retain_grouped_endpoints": True,
        "observed_gpu_causality": False,
        "keep_dispatch_checks": list(prior.memory.prior.trace.CHANNELS),
        "selection_prior": None,
        "do_not_refit": True,
        **p.plan.DENY,
    }


def remember(store, folder, path, result, verification, *, restore=False):
    with p.locked(store) as db:
        deps = parent(db)
        blobs = files(folder)
        fixed = plan()
        need(
            restore is True or p.plan.record(db, "coupled_claim"),
            "missing committed question",
        )
        scope = fixed["scope"]
        cid = p.plan.save(db, "coupled_claim", scope, fixed, deps)
        need(encode(result) == encode(analyze(path)), "changed diagnostic")
        need(
            verification["evidence"] == sha(encode(result))
            and verification["periods"] == 112
            and verification["numbers"] == 3472
            and verification["trace"] == gpu.capture.CAPTURE,
            "missing independent review",
        )
        receipt = {"review": verification, "parent": PARENT, **p.plan.DENY}
        proof = p.plan.save(
            db,
            "coupled_evidence",
            scope,
            receipt,
            [cid, *deps],
            {**blobs, "outcomes.json": encode(result) + b"\n"},
        )
        summary = summarize(result)
        p.plan.save(db, "coupled_lesson", scope, summary, [proof, cid, *deps])
        return summary
