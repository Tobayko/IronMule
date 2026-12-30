"""Authenticated split-path diagnosis, including the preceding technical stop."""

from ironmule._experience_store import encode, sha

from . import dream_carry109_memory as prior
from . import dream_expert110_check as check
from . import dream_order104_study as source
from .dream_match import need

p = prior.p
PARENT = "3304073ada4232432c5b8c926d2f130d0ce6ab514b8de64544605bdf8ae6a879"
PINS = {
    "stock.json": "7f5e7be4487baa48d9a3000858f0c9ee84b354590e5a4bf3af82eb263e09b3b6",
    "routed.json": "69d20051ac17a1ee94fe6cd8e6bdedc32ac1baef3e984e527229e0653348a15c",
    "reference.json": "796130257fd7701bfb9094dbf61b563719320b9894b56f35e65aa5e55c321f7a",
    "expert110_claim.json": "39ba59e10df607f8f0a7b972eea1a3df7b71c27b1fea153897553b858829e9fa",
    "failure.json": "51478db9ae49aa7efdb6b94085c600441004e8b1398fb3b9367714d544176059",
    "split_claim.json": "8f8e0cc5c285a8aebc5dd52b50cba949d4aa90156ad52c2d144856c166f51724",
    "split.json": "81c760de74cb352f51a6082da231f7330ee4a957a962b4fe163a1ed46fc908ff",
    "probe.json": "3fbd512cfe9e9912e05e417742dacaf6540723c4f552eb053e4838c19e9f229c",
    "shape.json": "03eb2000947ceea41777a1f82ca069d677248f4a822f1a0e286bbfa5bb36a7f5",
    "scope.md": "b870370a651ec535ab0302d1e6171d845d03843e6363974901ef8cec8efbe567",
    "fixed.md": "698749785d20209f077cbbe4c3adf1104dc40ddd3273a3c8c46107e9aaac8a72",
    "origin.json": "8848819a397f9112b72826eaa6c52dfb97dd41947f67916ddd2f754917b05e27",
    "layout.log": "efb8cd7f6650b27cbc516b08b356a2908daafa74557bbb07a55f0c14cf910e67",
    "independent110.py": "e5d97d58eeddca158d6a4f76d31b3f5188d3b19ad4a21a2b6a2638b5e19464f3",
    "assessment.json": "73282bd6d9e727227597faeaff5949505dba748c67afaba1e73da29354855df6",
}


def read(folder):
    return {k: source.pinned(folder / k, digest) for k, digest in PINS.items()}


def validate_scope(claim):
    for path, digest in claim["scope"].items():
        need(sha((p.ROOT.parent.parent / path).read_bytes()) == digest, "changed trial")


def reconcile(files):
    need({k: sha(v) for k, v in files.items()} == PINS, "unbound profile")
    data = {k[:-5]: source.PARSE(v) for k, v in files.items() if k.endswith(".json")}
    parent = data["origin"]["lesson"]
    first = data["expert110_claim"]
    failed = data["failure"]
    claim = data["split_claim"]
    ident = data["stock"]["identity"]
    native = {
        **ident["native"],
        "libggml-cpu": "8848f67667de8457305979881143dc00ac4e30e256d69493f81cf2ab83ecfad6",
    }
    need(
        sha(encode(parent)) == first["prior"] == PARENT
        and parent["exposure"]["next_family"] == "MUL_MAT_ID/q4_K"
        and ident["native"]["libggml-cpu"] == check.STOCK
        and sha(encode({**ident, "native": native})) == parent["identity"],
        "foreign diagnosis",
    )
    for x in (first, claim):
        validate_scope(x)
        need(x["max_trials"] == 1, "repeat")
    for x in (first, failed):
        need(all(PINS[k] == v for k, v in x["files"].items()), "incomplete record")
    need(
        failed["failure"] == "no_valid_trace"
        and sha(encode(failed)) == claim["failure"]
        and failed["archive"]
        == "e8615b3b9216ccbbe8df51702b8cc6647d241dc9b2ae86b63d34a02b6c0335b5"
        and failed["histograms"]
        == [
            [
                ["MUL_MAT_ID", "q4_K", 2048, 512, 8, n, 0, c]
                for n, c in ((2, 2), (110, 6))
            ]
        ]
        * 3
        and claim["new_binary"] == data["split"]
        and claim["cases"] == check.CASES,
        "technical failure",
    )
    observed = check.assess(data)
    need(encode(observed) == encode(data["assessment"]), "wrong decomposition")
    old = {x["prompt"] for r in data["stock"]["records"] for x in r["inputs"]}
    need(
        not old.intersection(
            x["prompt"] for r in data["reference"]["records"] for x in r["inputs"]
        ),
        "reused job",
    )
    return data


def diagnose(data):
    return {
        "prior": PARENT,
        "profile": PINS["routed.json"],
        "identity": sha(encode(data["routed"]["identity"])),
        "assessment": sha(encode(data["assessment"])),
        "scope": "CPU_four_blocks_two_workers",
        "next": data["assessment"]["next"],
        "technical_failures": 1,
        "cause_confirmed": False,
        "measured_gain": None,
        "transfer": None,
        "usd": 0,
        "advisory_only": True,
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    data = reconcile(raw)
    lesson = diagnose(data)
    scope = p.scope(
        "expert110_memory",
        "expert110_check",
        "expert110_split",
        "expert110_profile",
        "expert110_worker",
    )
    with p.locked(store) as db:
        tip = p.plan.record(db, "carry109_lesson")
        need(tip and sha(encode(tip["payload"])) == PARENT, "missing parent")
        links = [tip["id"]]
        for kind, name in (
            ("expert110_claim", "expert110_claim"),
            ("expert110_failure", "failure"),
            ("expert110_split_claim", "split_claim"),
        ):
            item = p.plan.record(db, kind)
            need(
                item
                and encode(item["payload"]) == encode(data[name])
                and item["dependencies"] == [links[-1]],
                "changed trial",
            )
            if name == "failure":
                need(
                    set(item["artifacts"]) == set(data[name]["files"])
                    and all(
                        db.read_artifact(item["id"], k) == raw[k]
                        for k in item["artifacts"]
                    ),
                    "wrong error",
                )
            else:
                need(item["scope"] == data[name]["scope"], "missing binding")
            links.append(item["id"])
        tip = item
        for key in ("expert110_evidence", "expert110_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        evidence = p.plan.save(
            db, "expert110_evidence", scope, {"pins": PINS, **p.plan.DENY}, links, raw
        )
        p.plan.save(db, "expert110_lesson", scope, lesson, [evidence, *links])
    return lesson


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["routed.json"]
        and encode(identity)
        == encode(source.PARSE(read(folder)["routed.json"])["identity"]),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "avoid": digest,
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": int(tip["next"] != "pause"),
        **p.plan.DENY,
    }
