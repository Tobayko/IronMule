"""Audit the sealed SM86 lane-trade panel and remember its exact rejections.

Replay addresses and the earliest sufficient compiler veto from aggregate
observations. The per-site inventory came from the isolated assembler and
disassembler. No model parameters, device code, clocks or launch paths here.
"""

from __future__ import annotations

import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_period703_panel as previous
from . import dream_period_payback as pay
from .dream_lane729_routes import audit, writer
from .dream_match import need
from .dream_pairs494_counters import same

DATA = Path(__file__).parent / "results" / "q4k-lane-gate-20261230.json"
DIGEST = "e4c9e1e6535a58cf10e616b963afd82bdb66c4a066ec11cdea6964ba97a1b8c5"
COUNTS = ((59, 172, 409), (2535, 2615, 9399))  # paired, single, folded


def exposure(geometry):
    """Optionally link to the full occupancy evidence. No identities required."""
    need(sha(encode(geometry)) == pay.GEOMETRY, "unknown operand distribution")
    full = geometry["layers"]
    groups = tuple(
        tuple(
            sum(sum(widths[i:j]) for *_, widths in rows)
            for i, j in ((9, 17), (5, 9), (1, 5))
        )
        for rows in (full[:3], full)
    )
    same(groups, COUNTS)
    return groups


def _prediction(arm, pred):
    same(pred["parent"], writer.BASE)
    need(pred["performance"] is None, "invented latency")
    for key, value in writer.DENY.items():
        same(pred[key], value)
    work = {k: audit(arm, k) for k in writer.KINDS}
    same(pred["work"], work)
    expected = []
    for groups in COUNTS:
        old = sum(x * y for x, y in zip(groups, (53248, 45056, 45056), strict=True))
        new = sum(
            x * work[k]["sectors_segments"][0]
            for x, k in zip(groups, writer.KINDS, strict=True)
        )
        expected.append([old, new])
    same(pred["projected"], expected)
    return [old - new for old, new in expected]


def _gate(r):
    # Rebuild a sufficient veto. Keep the independent disassembler's
    # more detailed refusals, including unproved timing and address paths.
    d = r["image"]
    ops = r["sites"]
    need(all(type(v) is int and v > 0 for v in ops.values()), "invalid inventory")
    same(16 * sum(ops.values()), d["bytes"])
    same([d["frame"], d["stack"]], [0, 0])
    flags = set()
    if d["bytes"] > 44160:
        flags.add("text")
    if d["registers"] > 118:
        flags.add("registers")
    for name, end, lead in zip(
        writer.KINDS, (673, 673, 512), (24, 25, 28), strict=True
    ):
        window = r["windows"][name]
        if window["sites"] > end:
            flags.add("longer_" + name)
        if window["lead"] is None or window["lead"] < lead:
            flags.add("short_lead_" + name)
    need(flags <= set(r["vetoes"]), "missing compiler veto")
    return sorted(flags)


def recount(doc):
    same(
        [
            doc["schema"],
            doc["arch"],
            doc["control"],
            doc["geometry"],
            doc["compiler_stages"],
        ],
        ["ironmule.lane-exchange/1", "sm_86", previous.ORIGINAL, pay.GEOMETRY, 8],
    )
    for key, value in writer.DENY.items():
        same(doc[key], value)
    result = []
    codes = set()
    for arm, row in zip(writer.arms(), doc["images"], strict=True):
        same(arm.wire(), row["design"])
        saved = _prediction(arm, row["prediction"])
        flags = _gate(row)
        image = row["image"]
        if arm.index == 0:
            same(image["code"], previous.ORIGINAL)
            same([flags, row["vetoes"]], [[], []])
        else:
            need("text" in flags, "unexpected compiler survivor")
        need(image["code"] not in codes, "duplicate code")
        codes.add(image["code"])
        expected = 0 if not arm.route else 4 if arm.route.folded_only else 12
        same(row["sites"]["SHFL.IDX"] - 144, expected)
        same(row["sites"].get("STS.128", 0), 0 if arm.index < 2 else expected // 4)
        same(row["sites"]["LDGSTS.E.BYPASS.128"], 28)
        result.append(
            {
                "index": arm.index,
                "saved_sectors_model": saved,
                "extra_bytes": image["bytes"] - 44160,
                "extra_registers": image["registers"] - 118,
                "extra_shuffles": expected,
                "vetoes": flags,
            }
        )
    return {
        "panel": result,
        "blocked": len(codes) - 1,
        "compile_ns": doc["compile_ns"],
        "inspect_ns": sum(x["inspection_ns"] for x in doc["images"]),
        "device_time_ns": None,
        "hardware_limit": False,
        **writer.DENY,
    }


def replay(raw):
    need(sha(raw) == DIGEST, "changed compiler evidence")
    d = json.loads(raw)
    same_bytes = encode(d) + b"\n"
    need(same_bytes == raw, "noncanonical compiler evidence")
    return recount(d)


def vetoed(raw, *, toolchain, arch, parent, source):
    """Skip a known failed source only under its exact compiler and parent.

    An unknown design has no decision. Neither outcome grants permission.
    """
    need(sha(raw) == DIGEST, "changed compiler evidence")
    doc = json.loads(raw)
    if toolchain != doc["toolchain"] or arch != doc["arch"] or parent != writer.BASE:
        return None
    for row in doc["images"][1:]:
        if source == row["prediction"]["source"]:
            return {
                "trial": row["design"]["index"],
                "reason": "compiler_veto",
                "evidence": DIGEST,
                "permission": False,
                "vetoes": _gate(row),
            }
    return None


if __name__ == "__main__":
    print(json.dumps(replay(DATA.read_bytes()), indent=2))
