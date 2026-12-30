"""Prevent speculative access to the expert in the offline legacy path.

Do not change any field, dispatch condition, tag, branch, kernel signature
or coefficient. Volatile is used only to test load placement, not for
inter-thread synchronization.
"""

from ironmule._experience_store import encode, sha

from . import dream_pairs487_cuda as code
from . import dream_pairs487_image as audit
from .dream_match import need

PLAN = "7278f30e8686941406a0308ff1564f0b2c632c66ff024220fe9f396886681ff3"
ORIGINAL = "19e667f86e7b834ab823e0e08bb8b7ebd4c1d82baf614479e7767612b74b8812"
CLOSED = "4bf802690e472edad5b849350a5d22fa88ca4d1b3bd533d07b79b7dfeb129d97"
LOAD = "expert487=tile.expert;"
DEFERRED = "expert487=static_cast<const volatile ggml_cuda_mm_id_tile_spec *>(specs)[blockIdx.x].expert;"


def intervene(body, n):
    need(type(body) is bytes and type(n) is int and n in (1, 14), "unknown experiment")
    text = body.decode("utf8")
    need(
        text.count("if (word==0u) {\n        " + LOAD) == n and DEFERRED not in text,
        "unexpected access",
    )
    result = code.gen._change(text, LOAD, DEFERRED, n)
    need(
        result.replace(DEFERRED, LOAD) == text and result.count("__trap();") == 2 * n,
        "unmatched intervention",
    )
    return result.encode("utf8")


def complete(header, producer, key):
    body, writer = code.complete(header, producer, key)
    return intervene(body, 1), writer


def study(previous, original, proof, protocol):
    need(
        sha(encode(original)) == ORIGINAL
        and sha(encode(proof) + b"\n") == CLOSED
        and sha(protocol) == PLAN
        and not proof["approval"],
        "unregistered study",
    )
    units, proposals = {}, {}
    for a in code.UNITS[:2]:
        inputs, steps = previous[a]
        p = code.base.INSTANTIATION
        spec = original["units"][a]
        need(
            sha(inputs[p]) == spec["source"]
            and sha(encode({k: sha(v) for k, v in inputs.items()})) == spec["files"]
            and sha(encode(steps)) == spec["recipe"],
            "changed base",
        )
        current = inputs | {p: intervene(inputs[p], 14)}
        proposals[a] = current, steps
        entries = {}
        for arm, item in spec["entries"].items():
            if arm in code.CONTROLS:
                entries[arm] = item
            else:
                target = "void inspect487_" + arm
                line = inputs[p].index(target.encode("ascii"))
                chunk = inputs[p][:line].rsplit(b"void inspect", 1)[-1]
                need(chunk.count(LOAD.encode()) == 1, "wrong scope")
                entries[arm] = {
                    "name": item["name"],
                    "prior": item["hash"],
                    "edit": sha(DEFERRED.encode()),
                }
        units[a] = spec | {
            "files": sha(encode({k: sha(v) for k, v in current.items()})),
            "source": sha(current[p]),
            "entries": entries,
        }
    return proposals, {
        "units": units,
        "toolchain": original["toolchain"],
        "pairs": original["pairs"],
        "plan": PLAN,
        "original": ORIGINAL,
        "previous": CLOSED,
        "execute": False,
        "service": False,
    }


def inspect(stream, meta, body, receipt, pin):
    need(
        type(stream) is bytes
        and type(body) is bytes
        and type(receipt) is dict
        and type(pin) is str
        and sha(encode(receipt)) == pin
        and sha(stream) == receipt["stdout"]
        and type(receipt["status"]) is int
        and receipt["status"] == 0
        and receipt["children"] == []
        and receipt["stderr"] == sha(b"")
        and receipt["tag"] == "sass482c489" + meta["unit"],
        "different diagnostic",
    )
    need(meta["bytes"] == len(body) and meta["code"] == sha(body), "different binary")
    return audit.instructions(stream, meta)
