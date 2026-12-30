"""Fixed compatibility bindings for an isolated header-access experiment.

Keep the reference protocol's input seed, scalar witnesses, driver, process
filter, checks, scoring and loss. Point the three intervention slots at the
new, independently verified ELF entries. Only the operator can stage these
files in its private directory. No source from a proposal is evaluated here.
"""

import ast
import json
from pathlib import Path

from ironmule._experience_store import sha

from .dream_match import need

BASE = {
    "284": "84e51e6b0a12a7f4a05d7ea54a11fbff2cb8442e8d640716179a13910df95faf",
    "284_vectors": "d8ccd64331c01d061a50c63a75a18ab691175f976f49837c6219f831db92b092",
    "285": "df365642c63cac70361f289f834c7b9dfc17e6b65de7337c24fbbd33d64257ad",
    "285_isolate": "9ab2b7d558fd280579e440b336d1f1e131ec7fbc24b6a20402a0409cbb9faad4",
    "285_work": "fc66283f94392f86386271f2d2e597c7d901484a8894bae21e71f4d6d7312acb",
    "286": "9d115a35fcc643d82d32947db872e06ccab4b25e8139e562489c38ff8005e6b2",
    "289": "32adb68d55b78843cad82179316278ff96ca6d0f13fd179cf29f2d4f1a8b18b5",
    "289_review": "ef13dab4078acd5f25487da04c1b556fc4675425064130f96fe20e614c0b28c3",
}
PLAN = "176421c62f1f841a4a36ab96771c0de2d41df1203bde93ee29d7450f948b9fd1"
JOBS = ("routed", "expanded", "packed", "scalar", "wide", "peer")
CORE = ("284", "284_vectors", "285", "285_isolate", "285_work")
REGISTERS = (140, 130, 96, 88, 90, 91)
SHARED = (40992, 41248, 24864, 24864, 24864, 24864)


def original(tag):
    name = f"dream_device{tag}.py"
    raw = Path(__file__).with_name(name).read_bytes()
    need(sha(raw) == BASE[tag], "different reference source")
    return name, raw.decode()


def _edit(text, before, after):
    need(text.count(before) == 1 and after not in text, "unexpected reference")
    return text.replace(before, after)


def _assign(text, key, value):
    (line,) = [s for s in text.splitlines() if s.startswith(key + " = ")]
    return _edit(text, line, key + " = " + value)


def _logic(text):
    """The independent numerical verifier may change only its inventory pin."""
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, ast.Assign) and [ast.unparse(t) for t in node.targets] == [
            "MODULES"
        ]:
            need(isinstance(node.value, ast.Constant), "dynamic code identity")
            node.value = ast.Constant("inventory")
    return ast.dump(tree)


def binding(inventory):
    need(type(inventory) is bytes and sha(inventory) == PLAN, "unbound plan")
    plan = json.loads(inventory)
    need(tuple(plan["arms"]) == JOBS, "unexpected arms")
    files = {}
    for tag in BASE:
        name, raw = original(tag)
        s = raw
        if tag == "284":
            # Never reseed or replace the input protocol to suit a new arm.
            s = _assign(s, "ARMS", repr(JOBS))
            s = _assign(s, "SMEM", f"dict(zip(ARMS, {SHARED!r}))")
            s = _assign(s, "REGS", f"dict(zip(ARMS, {REGISTERS!r}))")
            s = _edit(s, "digest(raw) == V280", f'digest(raw) == "{plan["images"]}"')
        if tag == "285_work":
            s = _assign(s, "XZ", repr(plan["xz"]))
            s = _assign(s, "SIZES", repr(tuple(plan["size"])))
            s = _edit(
                s,
                'read("images280.json", d.V280)',
                f'read("images317.json", "{plan["images"]}")',
            )
        if tag == "286":
            s = _assign(s, "MODULES", repr(plan["modules"]))
            need(_logic(s) == _logic(raw), "changed verifier")
        if tag in ("289", "289_review"):
            for old, new in (("separate", "scalar"), ("permuted", "wide")):
                need(
                    1 <= s.count(f'"{old}"') <= 2 and f'"{new}"' not in s,
                    "changed coordinate rule",
                )
                s = s.replace(f'"{old}"', f'"{new}"')
            if tag == "289":
                s = _assign(s, "PROTOCOL", repr(plan["policy"]))
        files[name] = s.encode()
    return files
