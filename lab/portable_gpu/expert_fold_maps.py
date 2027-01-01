"""Recover separate first calls, without splitting any batched observation.

Only anonymous expert counts survive this projection. An excerpt contains
three complete router layers. Repeated inputs are not independent samples.
"""

from __future__ import annotations

import json

from ironmule import expert_tiles
from ironmule._experience_store import encode, sha

from . import dream_holdout661_routes as transfer
from . import dream_router_memory as memory
from . import expert_order_study as study
from .dream_match import need

V661 = "151a4f02f67917ab5868357b89bca628093ca0d043d4ea981ac512c0ec46b17a"
SHAPES = {"copy": (149, 149), "mixed": (55, 26), "equal": (55, 55)}


def collect(folder):
    """Check all three repetitions including the reversed pass, once per prompt."""
    def read(name, pin):
        path = folder / name
        need(path.is_file() and not path.is_symlink() and path.stat().st_size <= 5 << 20, "map file")
        data = path.read_bytes()
        need(sha(data) == pin, "changed router capture")
        return data

    files = {k: read(k, pin) for k, pin in memory.PINS.items()}
    audit = memory.audit
    need(audit.panel.SIZES == SHAPES, "unexpected lengths")
    records = json.loads(files["inputs.json"])
    names = {tuple(r["case"]): r["prompt"] for r in records}
    need(len(records) == len(set(names.values())) == 12 and set(names) == set(audit.panel.KEYS), "prompts")
    pairs = audit.reconcile(json.loads(files["reader.json"]), json.loads(files["stock.json"]))
    prompts = {}
    seen = 0
    for (mode, left, right, arm, _), streams in pairs.items():
        if arm != "serial":
            continue
        for slot, stream in enumerate(streams):
            key = mode, slot, (left, right)[slot]
            n = SHAPES[mode][slot]
            call, = stream["calls"]
            need(call["span"] == [0, n] and call["selected"] == [n - 1], "not one full serial call")
            layers = call["trace"]["layers"]
            need(len(layers) == 3, "missing layer")
            full = tuple(audit.prev.prev.layer_ids(layer, n).tobytes() for layer in layers)
            need(prompts.setdefault(key, full) == full, "unstable serial route")
            seen += 1
    need(seen == 72 and prompts.keys() == names.keys(), "serial coverage")
    serial = {str(n): [] for n in (26, 55, 149)}
    for (mode, slot, _), layers in sorted(prompts.items()):
        serial[str(SHAPES[mode][slot])].append([list(expert_tiles.from_ranks(r)) for r in layers])

    extra = json.loads(read("maps661.json", V661))
    transfer._validate(extra)
    return {
        "schema": "expert-fold-maps/1", "serial": serial, "prior": memory.PINS,
        "transfer": extra, "transfer_digest": V661, **study.DENY,
    }


def rows(groups, projection):
    """Do not supply reconstructed counts from anonymized label-only tables."""
    need(encode({k: v for k, v in projection.items() if k not in ("serial", "transfer")}) == encode({
        "schema": "expert-fold-maps/1", "prior": memory.PINS, "transfer_digest": V661,
        **study.DENY}), "map provenance")
    need(set(projection["serial"]) == {"26", "55", "149"}, "serial groups")
    for n, count in ((26, 2), (55, 6), (149, 4)):
        prompts = projection["serial"][str(n)]
        need(len(prompts) == count, "serial prompt count")
        for layers in prompts:
            need(len(layers) == 3, "serial layer count")
            for row in layers:
                need(expert_tiles.size(tuple(row)) == n, "serial rows")
                yield f"serial_{n}", tuple(row)
    for name in ("old_pairs", "old_short", "old_long", "ordinary", "identical"):
        need(len(groups[name]) == study.COUNTS[name], "group size")
        for row in groups[name]:
            yield name, tuple(row)
    transfer._validate(projection["transfer"])
    for case in projection["transfer"]:
        for block in case["blocks"]:
            for row in block:
                yield "transfer661", tuple(row)
