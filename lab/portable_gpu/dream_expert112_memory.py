"""Connect a forecast to both positive and negative CPU observations. No transfer."""

from ironmule._experience_store import encode, sha

from . import dream_expert110_cuda as cuda
from . import dream_expert111_memory as prior
from . import dream_expert112_check as pair
from . import dream_expert112_loss as loss
from . import dream_order104_study as source
from .dream_match import need

p = prior.p
PARENT = "5a85c88054feb4cbb2c4a9bbc77d514cac609effef5b65f7daa50ad910aec4e4"
PINS = {
    **prior.PINS,
    "lesson111.json": "dcc7bf78f87a7371563b289e7892071f7c262c3bddf83d5db5d55b585be65357",
    "expert112_claim.json": "8be46e8e47dbe61f8ae6a6c62d610e8a43095ba97fe7c91c4ad73758cd47a674",
    "pair.md": "389fae36082adb942caa03b96b90e240d4f815658aefd28ad651f2440d5e4cde",
    "independent112.py": "6a48852acbab5ac6af36ce2a0cc9a516ad0f5a6bbd2853a3efb129f1bccfa4fa",
    "stock112.json": "d4af8741a28c36fa8a7c80cfe742bddc6aaf2bb1e036a0f40d60f3632a8b3434",
    "checked112.json": "def5f492c1dfbb8326d5c72dc1cfd7fc2672dfcc0b0a812995aa68f6ccb5ac5e",
    "timed112.json": "f08345b6912fc942aecd0256a040e6ad3fac4b26da4bacb6a8c64d842c7bdbe1",
    "comparison112.json": "8ef26f7671b70a690b0086be1e3b0f4fff740bb5024a62fdd7fc0e66f5f5800c",
    "loss112.json": "5ce36d2c9c54c2e75a92b0a7298b5a9bae94b71a6c9c332aa5746e1a6282272f",
    "device109.json": "872baa421463417787fa2126dcaa1ee3e8adb08aabebf39631463e1973a0a545",
    "cuda.json": "7656a74ab964c76e886757ebd9fed36d0e8697475e3293a03295aecfa6d34f5b",
    "nvcc.profile": "4d57975a6700482525f92ba26d1d355d26f67379cb0470cce79b80765fd1ad35",
    "rebuild_cuda.py": "24d0f595c52a816c4d39eac0e24f02ffa38a80d6f820cdd62d845da47535240b",
    "masked.diff": "67ddea06e385e6f596bbe28ba4025cde396deab1cddbd855d0e7a312e8a3405a",
    "async.diff": "8baff182190d189748adbe38ae41fbdfe5b634fa5f05524d6d99080d2e9c1885",
}


def read(folder):
    return {k: source.pinned(folder / k, digest) for k, digest in PINS.items()}


def reconcile(files):
    need({k: sha(v) for k, v in files.items()} == PINS, "unbound study")
    d = prior.reconcile({k: files[k] for k in prior.PINS})
    d.update(
        {
            k[:-5]: source.PARSE(v)
            for k, v in files.items()
            if k not in prior.PINS and k.endswith(".json")
        }
    )
    claim = d["expert112_claim"]
    prior.prior.validate_scope(claim)
    plan = pair.forecast(d["lesson111"], d["assessment"], d["comparison111"])
    need(
        encode(prior.diagnose(d)) == encode(d["lesson111"])
        and sha(encode(d["lesson111"])) == claim["prior"] == PARENT
        and claim["max_trials"] == 1
        and encode(claim["request"]) == encode(plan)
        and all(PINS[k] == v for k, v in claim["files"].items()),
        "unsupported plan",
    )
    ident = d["routed"]["identity"]
    stock = d["stock112"]
    pair.validate(stock, "stock", ident)
    pair.validate(d["checked112"], "checked", ident, stock)
    old = {
        x["prompt"]
        for key in ("stock", "reference", "stock111")
        for row in d[key]["records"]
        for x in row["inputs"]
    }
    need(
        not old.intersection(
            x["prompt"] for row in stock["records"] for x in row["inputs"]
        ),
        "repeated inputs",
    )
    results = pair.assess(d["timed112"], ident, stock, plan)
    need(
        encode(results) == encode(d["comparison112"])
        and encode(loss.explain(d["timed112"], results)) == encode(d["loss112"]),
        "changed diagnosis",
    )
    build = d["cuda"]
    design = cuda.design(files["device109.json"])
    need(
        all(build[k] == v for k, v in design.items())
        and build["compiled_only"]
        and not build["device_executed"]
        and build["controls"] == 128
        and len({build["builds"][k]["target"] for k in ("stock", *cuda.ARMS)}) == 3,
        "wrong compilation",
    )
    return d


def diagnose(d):
    summary = d["comparison112"]
    gaps = d["loss112"]
    return {
        "prior": PARENT,
        "identity": sha(encode(d["timed112"]["identity"])),
        "trial": PINS["timed112.json"],
        "program": PINS["simd.cpp"],
        "forecast": d["expert112_claim"]["request"]["expect_saving_55"],
        "mae_55": summary["mae_55"],
        "hits_55": sum(
            not c["misses"] for c in summary["contrasts"] if c["case"][2] == 55
        ),
        "summary": summary["summary"],
        "misses": [
            [c["case"], c["direction"], c["misses"]]
            for c in summary["contrasts"]
            if c["misses"]
        ],
        "comparison": PINS["comparison112.json"],
        "diagnosis": PINS["loss112.json"],
        "peak_kib": max(d[k + "112"]["rss_kib"] for k in pair.SCHEDULE),
        "scope": summary["measured_scope"],
        "all_positive": summary["all_positive"],
        "offsets": gaps["offsets"],
        "next": gaps["next"],
        "interval": gaps["interval"],
        "level": "observation",
        "cause_confirmed": False,
        "service_transfer": None,
        "cuda_compiled_only": PINS["cuda.json"],
        "usd": 0,
        "advisory_only": True,
        "measurement_qualified": False,
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    data = reconcile(raw)
    summary = diagnose(data)
    scope = p.scope(
        "expert112_memory",
        "expert112_worker",
        "expert112_check",
        "expert112_loss",
        "expert111_memory",
        "expert110_cuda",
    )
    with p.locked(store) as db:
        parent = p.plan.record(db, "expert111_lesson")
        claim = p.plan.record(db, "expert112_claim")
        need(
            parent
            and sha(encode(parent["payload"])) == PARENT
            and claim
            and claim["dependencies"] == [parent["id"]]
            and claim["scope"] == data["expert112_claim"]["scope"]
            and encode(claim["payload"]) == encode(data["expert112_claim"]),
            "missing registration",
        )
        links = [claim["id"], parent["id"]]
        tip = claim
        for key in ("expert112_evidence", "expert112_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        evidence = p.plan.save(
            db,
            "expert112_evidence",
            scope,
            {"pins": PINS, **p.plan.DENY},
            links,
            {k: v for k, v in raw.items() if k not in prior.PINS},
        )
        p.plan.save(db, "expert112_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["timed112.json"]
        and encode(identity)
        == encode(source.PARSE(read(folder)["timed112.json"])["identity"]),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "interval": tip["interval"],
        "avoid": digest,
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": int(tip["next"] != "pause"),
        **p.plan.DENY,
    }
