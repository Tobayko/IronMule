"""Dream's offline investigation queue for a failed paired-prefix J8 panel.

The fixed grid, both controls and the independent nomination stay unchanged.
A recommendation orders follow-up diagnostics only. No timing is discarded.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

from ironmule import experience
from ironmule._experience_store import DIGEST, encode, sha

from . import profile_repeat, profile_trial

KIND = "dream.j8-veto.v1"
ROWS = profile_trial.HISTORICAL_ROWS + (29,)
ORDERS = (("A", "B", "AA"), ("B", "A", "AA"))


def _need(condition, reason):
    if not condition:
        raise ValueError(f"invalid J8 feedback ({reason})")


def _diagnose(comparisons):
    """Match failures to the same block, launch case and opposite arm order."""
    _need(set(comparisons) == set(ROWS), "grid")
    by_key = {}
    for n in ROWS:
        group = comparisons[n]
        _need(set(group) == {profile_repeat.MODE}, "kernel")
        cells = group[profile_repeat.MODE]
        _need(len(cells) == 18, "cell count")
        for position, cell in enumerate(cells):
            block, offset = divmod(position, 6)
            order, case = divmod(offset, 3)
            _need(
                encode([cell["rows"], cell["block"], cell["order"], cell["case"]])
                == encode([n, block, ORDERS[order], case]),
                "schedule",
            )
            a, b, aa = (cell[label] for label in ("A", "B", "AA"))
            _need(
                all(type(t) in (int, float) and 0 < t < 1e9 for t in (a, b, aa)), "time"
            )
            gain = 1 - b / min(a, aa)
            _need(
                math.isfinite(gain) and encode(cell["gain"]) == encode(gain), "control"
            )
            by_key[n, block, order, case] = gain
    failed = [key for key, gain in by_key.items() if gain <= 0]
    _need(failed, "no veto")
    count = Counter((n, case) for n, _, _, case in failed)
    orders = {o for _, _, o, _ in failed}
    targets = []
    for n in {key[0] for key in failed}:
        matches = []
        for key in failed:
            rows, block, order, case = key
            if rows == n:
                matches.append(
                    {
                        "block": block,
                        "order": list(ORDERS[order]),
                        "case": case,
                        "gain": by_key[key],
                        "reversed_order_gain": by_key[n, block, 1 - order, case],
                    }
                )
        targets.append(
            {
                "rows": n,
                "failures": matches,
                "blocks": len({m["block"] for m in matches}),
                "worst": min(m["gain"] for m in matches),
            }
        )
    # Cover recurring shapes first. Keep both controls even for order-specific losses.
    targets.sort(
        key=lambda t: (-t["blocks"], -len(t["failures"]), t["worst"], t["rows"])
    )
    if any(v > 1 for v in count.values()):
        probe = "repeat-same-case"
    elif len(failed) > 1 and len(orders) == 1:
        probe = "compare-launch-orders"
    else:
        probe = "isolate-failed-cells"
    return {
        "next_investigation": probe,
        "targets": targets,
        "cells": len(by_key),
        "losses": sum(v < 0 for v in by_key.values()),
        "ties": sum(v == 0 for v in by_key.values()),
    }


def _remember(store, proof, *, restart):
    _need(
        proof["serving_authorized"] is proof["g2"] is False
        and proof["isolated_pick"] is None,
        "authority",
    )
    scope = {
        "build": proof["build"],
        "receipt": proof["receipt"],
        "hardware": sha(encode(proof["hardware"])),
        "protocol": profile_trial.PREFIX_VERSION,
    }
    advice = _diagnose(proof["comparisons"])
    cells = encode([proof["comparisons"][n][profile_repeat.MODE] for n in ROWS])
    report = dict(
        kind=KIND,
        scope=scope,
        cells_sha256=sha(cells),
        serving_authorized=False,
        g2=False,
        qualification_required=True,
        **advice,
    )
    payload = {"report_sha256": sha(encode(report)), "serving_authorized": False}
    artifacts = {"report.json": encode(report), "comparisons.json": cells}
    memory = experience.Memory(Path(store) / "offline-j8-feedback")
    if restart:
        _need(memory.root.is_dir(), "missing journal")
    memory.verify()
    if not restart and not list(memory.entries(kind=KIND, scope=scope)):
        memory.append(KIND, scope, payload, artifacts=artifacts)
    memory.verify()
    records = list(memory.entries(kind=KIND, scope=scope))
    _need(
        len(records) == 1 and not records[0]["imported"],
        "missing or foreign checkpoint",
    )
    record = records[0]
    _need(
        encode(record["payload"]) == encode(payload)
        and all(
            memory.read_artifact(record["id"], name) == raw
            for name, raw in artifacts.items()
        ),
        "checkpoint drift",
    )
    return report


def replay(archive, digest, store, build, *, restart=False):
    """Revalidate the pinned raw device output on every visit, including restart."""
    _need(type(digest) is str and DIGEST.fullmatch(digest), "receipt digest")
    profile_trial.prefix_sources()
    proof = profile_repeat.verify(
        Path(archive), digest, Path(build), spec_digest=profile_trial.PREFIX_BUILD
    )
    _need(
        proof["receipt"] == digest
        and proof["build"] == profile_trial.PREFIX_BUILD
        and profile_trial.nominate(proof, prefix=True) is None,
        "not a verified prefix veto",
    )
    return _remember(store, proof, restart=restart)
