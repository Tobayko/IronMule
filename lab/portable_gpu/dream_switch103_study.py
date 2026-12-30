"""One-way retrospective stress test. Predictions freeze before held scoring."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_regret102_memory as parent
from . import dream_switch103_contrast as contrast
from . import dream_switch103_inputs as inputs
from . import dream_switch103_replay as replay
from .dream_match import need

p = parent.p
PARENT = "3e5f0eb96b59dd363dfa097aea9b35838cb6c71fcc8d281299e0914edc64fe46"
PINS = {
    "protocol.md": "093ae4233c2bd39fa94b18f035716086c1751f9355b3222c73d2a2af3d0c642b",
    "independent.py": "6768fe1e5c8196499b115db146109524c11e8739c4fe51e2f16b8903f33af404",
    "previous.json": inputs.PREVIOUS,
    "waves.json": "3df69ddee8e1b569b9f959204c6556a08a1259bd24849036bfca914f9fbbcad8",
}
PARSE = inputs.u.history._json


def deps(db):
    last = p.plan.record(db, "regret102_lesson")
    utility = p.plan.record(db, "utility_evidence")
    need(
        last
        and utility
        and sha(encode(last["payload"])) == PARENT
        and last["payload"]["regret_audit"]["next"]
        == "require_context_switch_against_frozen_action"
        and last["payload"]["retire"] is True
        and not any(last["payload"][k] for k in p.plan.DENY)
        and sha(db.read_artifact(utility["id"], "data.json")) == inputs.PREVIOUS,
        "missing fixed action lesson or control",
    )
    return [last["id"], utility["id"]]


def load(blobs):
    need({k: sha(blobs[k]) for k in PINS} == PINS, "unbound study")
    data = PARSE(blobs["waves.json"])
    need(
        data["source"] == PINS["previous.json"]
        and len(data["cards"]) == 8
        and data["actions"] == [list(a) for a in inputs.ACTIONS]
        and data["families"] == list(inputs.u.ORDER),
        "wrong study",
    )
    used = set()
    for c in data["cards"]:
        need(len(c) == 3, "missing context block")
        for b in c:
            need(sorted(b["order"]) == list(range(6)), "incomplete actions")
            for w in [b["open"], *b["first"], *b["reverse"], b["close"]]:
                need(
                    len(w) == 13
                    and all(
                        type(x) in (float, int)
                        and type(y) in (float, int)
                        and 0 < x <= y < 120000
                        for x, y in w
                    ),
                    "bad wave",
                )
                digest = sha(encode(w))
                need(digest not in used, "repeated probe")
                used.add(digest)
    need(len(used) == 336, "incomplete study")
    return data


def plan(folder):
    blobs = {k: inputs.u._pinned(folder / k, digest) for k, digest in PINS.items()}
    data = load(blobs)
    scope = p.scope(
        "switch103_study",
        "switch103_contrast",
        "switch103_inputs",
        "switch103_replay",
        "regret102_memory",
        "utility_inputs",
        "utility_memory",
        "clock",
        "noise_http",
    )
    for module in (replay.learn, inputs.u.history, inputs.u.mirror):
        path = Path(module.__file__)
        scope[str(path.relative_to(p.ROOT.parent.parent))] = sha(path.read_bytes())
    models = {cap: replay.train(data["cards"][:4], cap) for cap in replay.CAPS}
    fixed = {
        "scope": scope,
        "prior": PARENT,
        "reader": {
            "source": PINS["waves.json"],
            "platform": "archived-a6000",
            "split": [4, 3, 1],
        },
        "models": models,
        "inputs": PINS,
        "forward_arms": 6,
        "caps": list(replay.CAPS),
        "groups": list(contrast.NAMES),
        "archive_only": True,
        "fresh_device": False,
        "held_refit": False,
        **p.plan.DENY,
    }
    return fixed, blobs


def claim(store, folder):
    fixed, _ = plan(folder)
    with p.locked(store) as db:
        links = deps(db)
        need(list(db.entries())[-1]["id"] == links[0], "parent no longer current")
        p.claim(db, "switch103_claim", fixed["scope"], fixed, links)
    with (folder / "plan.json").open("xb") as file:
        file.write(encode(fixed) + b"\n")
    return fixed


def assess(fixed, blobs):
    data = load(blobs)
    need(
        encode(fixed["models"])
        == encode({k: replay.train(data["cards"][:4], k) for k in replay.CAPS})
        and fixed["prior"] == PARENT
        and fixed["archive_only"] is True
        and not fixed["held_refit"]
        and all(fixed[k] is False for k in p.plan.DENY),
        "changed training configuration",
    )
    evaluations = {
        cap: replay.evaluate(data["cards"][4:], fixed["models"][cap], cap)
        for cap in replay.CAPS
    }
    raw = contrast.compare(data["cards"])
    return {
        "results": evaluations,
        "events": raw,
        "diagnosis": contrast.summary(data["cards"], raw),
        **p.plan.DENY,
    }
