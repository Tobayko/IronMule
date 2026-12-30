"""Find phase-specific hypotheses in rejected SM86 scale experiments.

Re-evaluate the disassembly, including the earlier study's complete verdict.
A renamed copy supplies no new training example. A branch describes a
possible source transformation, never a kernel that may be launched.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_scale666_rank as grade
from . import dream_tensor611_screen as screen
from .dream_match import need

PIN = "8f149aa938d54629f3fa70ff1667b25c1f296f6f4d316ea0d8a496b4dac711d1"
PRIOR = "c3dbd8af169d478921209ff45284d92642b950ee4443f5a64162730a16ad826c"
DATA = Path(__file__).parent / "results/q4k-scale-sm86-20261230.json"
MODES = grade.prior.MODES
KEYS = grade.prior.KEYS


def disassembly(record, control):
    """Replay the instruction portion of a sealed, flat, spill-free build."""
    rows = [tuple(row) for row in record["words"]]
    need(sha(encode(rows)) == record["view"], "instruction stream changed")
    loops = {}
    veto = []
    for bounds in screen.control.regions(rows):
        name, part = screen._block(rows, bounds, control)
        need(name not in loops, "repeated loop")
        loops[name] = part
        veto.extend(name + "_" + reason for reason in part["refusals"])
    need(tuple(loops) == MODES, "unidentified branch")
    counts = Counter(op for _, op, _ in rows)
    need(
        not set(counts).difference(control["opcodes"])
        and not any(op.startswith(("STL", "LDL")) for op in counts)
        and (counts[screen.test.HIGH], counts[screen.test.LOW]) == (24, 24)
        and counts[screen.demo.SHUFFLE] == 144,
        "unknown instruction or spill",
    )
    registers = record["registers"]
    if registers > screen.control.REGISTER_LIMIT:
        veto.append("registers")
    return rows, {
        "inherited": loops,
        "code": record["code"],
        "physical_words": record["view"],
        "registers": registers,
        "preflight": not veto,
        "resource_vetoes": sorted(veto),
        "fully_checked": False,
        "eligible": False,
        "service": False,
    }


def _footprint(loop, split, threshold):
    # Explicit register IDs are only a compiler diagnostic. Vector operands
    # can also use adjacent registers not written in the operand string.
    refs = [
        (i, int(index))
        for i, (_, _, args) in enumerate(loop)
        for arg in args
        for index in re.findall(r"\bR(\d+)\b", arg)
    ]
    return (
        max(index for _, index in refs),
        sum(index > threshold and i < split for i, index in refs),
        sum(index > threshold and i >= split for i, index in refs),
    )


def choose(panel, stream, verdict):
    """Use only the original interventions as ingredients, never their weights."""
    selected = {}
    for mode in MODES:
        ceiling, distance, _ = grade.prior.LIMITS[mode]
        options = []
        for k in KEYS:
            result = verdict["results"][k]
            meta = panel[k]["inherited"][mode]
            item = result["paths"]
            wire = result["wiring"].get(mode)
            if (
                item["shape"] is None
                or not wire
                or meta["refusals"]
                or not meta["timing"]
                or meta["timing"]["lead"] < distance
                or (k != "0" and item["delta"][mode] >= 0)
            ):
                continue
            loops = stream[k][meta["start"] : meta["end"] + 1]
            split = wire["codes"][8]["conversion"]
            peak, early, late = _footprint(loops, split, 115)
            saved = ceiling - meta["sites"]
            if k != "0" and saved > 0:
                options.append((peak, -saved, early + late, int(k), early, late))
        need(options, "no local hypothesis")
        peak, loss, _, mask, early, late = min(options)
        selected[mode] = {
            "mask": mask,
            "peak": peak,
            "saving": -loss,
            "early": early,
            "late": late,
        }
    need(
        selected["pair"]["early"] > 0 and not selected["pair"]["late"],
        "no basis for a phase split",
    )
    return selected


def learn(raw):
    need(type(raw) is bytes and sha(raw) == PIN, "different scale archive")
    data = json.loads(raw)
    need(tuple(data["panels"]) == KEYS, "incomplete panel")
    panel, stream = {}, {}
    for k, item in data["panels"].items():
        stream[k], panel[k] = disassembly(item, data["control"])
    verdict = grade.summary(
        panel, stream, data["paths"], data["population"], tuple("73561240")
    )
    # This control includes each refusal and all byte-level dependencies.
    # A renamed recompile cannot be treated as an independent confirmation.
    need(sha(encode(verdict)) == PRIOR and not verdict["pool"], "different verdict")
    for k, row in verdict["results"].items():
        item = data["panels"][k]
        need(
            item["issues"] == row["paths"]["reasons"]
            and item["delta"] == row["paths"]["delta"]
            and item["wiring"]
            == {name: sha(encode(wire)) for name, wire in row["wiring"].items()},
            "changed forecast observation",
        )
    return {
        "matched": verdict["matched"],
        "masks": choose(panel, stream, verdict),
        "replay": PRIOR,
        "new_training_examples": 0,
        "refusals": {k: v["refusals"] for k, v in verdict["results"].items()},
        **grade.SHADOW,
    }


if __name__ == "__main__":
    print(json.dumps(learn(DATA.read_bytes()), indent=2))
