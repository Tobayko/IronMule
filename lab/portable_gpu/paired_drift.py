"""Audit the A40 comparison rejected for changing W4 tables at restart.

The diagnostic replays the original gate and the capacity calculation.
It never aggregates the mixed measurements or emits forecasts or scores.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ironmule import w4_memory
from ironmule_product import compare

from . import paired_audit as audit
from . import paired_memory
from .paired_audit import require

FILE = Path(__file__).parent / "results/qwen3-32b-a40-drift-20261230.json"
SHA = "ac1aa28d47d7a18e9501ac4724c92b2e8e7861860db47ed0d8f924f9d25dd5ae"


def read():
    require(
        hashlib.sha256(FILE.read_bytes()).hexdigest() == SHA,
        "rejected evidence changed",
    )
    return audit.read(FILE)


def planned(model, raw, proposal):
    """What would the new ceiling have selected? This is a calculation only."""
    total = proposal["total"]
    budget = w4_memory.repeatable_capacity(proposal["free_bucket"], total)
    return w4_memory.plan(
        model,
        raw,
        free=budget,
        total=total,
        context=2048,
        width=8,
        physical=8192,
    )


def _rejected(t, native):
    arms, rows, key, actors = (
        (t["deployments"], t["measurements"], "deployment", audit.DEPLOYMENTS)
        if native
        else (t["arms"], t["runs"], "engine", audit.ENGINES)
    )
    order = [[k, i] for i in range(3) for k in actors[:: 1 if i % 2 == 0 else -1]]
    audit._check_protocol(t, native)
    require(
        audit._same([[row[key], row["repeat"]] for row in arms], order),
        "missing or reordered launch",
    )
    require(
        audit._same(
            [[r[key], r["repeat"], r["concurrency"]] for r in rows],
            [[*a, w] for a in order for w in audit.WIDTHS],
        ),
        "missing or reordered timing",
    )
    for row in rows:
        audit._row(row, native, row["repeat"], row["concurrency"])
    audit._check_inputs(rows, actors, key, native)
    require(sum(row["wall_s"] for row in rows) <= t["elapsed_seconds"], "bad clock")
    for arm in arms:
        digest = arm["prompt_token_digest"] if native else arm["tokenization"]["digest"]
        require(digest == audit.PROMPTS[arm["repeat"]][0], "unexpected prompts")
    try:
        audit.audit(t)
    except ValueError as exc:
        require(
            str(exc) == "mixed runtime or unexpected prompt IDs", "unexpected rejection"
        )
    else:
        raise ValueError("the independent gate accepted mixed runtime data")
    try:
        compare.check_restarts(arms)
    except compare.Unverified:
        pass
    else:
        raise ValueError("changing implementations could reach timed traffic")
    return [a["identity"] for a in arms if a["identity"]["engine"] == "ironmule"]


def verify(record):
    require(
        record["schema"] == "ironmule.paired-drift/1"
        and record["status"] == "rejected"
        and record["reason"] == "w4_table_changed_across_restarts"
        and record["admission"] is record["g2"] is record["allow_comparison"] is False,
        "invalid rejection record",
    )
    reports = record["observations"]
    require(
        set(reports) == {"gguf", "awq"}
        and reports["gguf"]["device"] == reports["awq"]["device"],
        "missing study or device mismatch",
    )
    c = record["calibration"]
    model, raw = paired_memory.table(c)
    outcomes = {}
    alternatives = set()
    for name in ("gguf", "awq"):
        arms = _rejected(reports[name], name == "awq")
        observed = []
        for identity in arms:
            replay = paired_memory._arm(c, model, raw, identity)
            require(
                replay["copies_at_start"] == replay["forecast"], "resident size changed"
            )
            p = identity["w4_memory"]["proposed"]
            observed.append(
                {
                    "observed_bucket": p["free_bucket"],
                    "copies": replay["copies_at_start"],
                    "shapes": replay["retained_shapes"],
                    "table": replay["selection"],
                }
            )
            candidate = planned(model, raw, p)
            alternatives.add(
                (
                    candidate.record["selection_sha256"],
                    candidate.record["free_bucket"],
                    candidate.repack,
                )
            )
        require(
            len(observed) == 3
            and observed[0]["table"] != observed[1]["table"]
            and observed[1] == observed[2],
            "expected two distinct dispatch tables",
        )
        outcomes[name] = observed
    require(
        outcomes["gguf"] == outcomes["awq"] and len(alternatives) == 1,
        "inconsistent capacity replay",
    )
    table, cap, repack = alternatives.pop()
    return {
        "observed": outcomes,
        "proposed_only": {"table": table, "ceiling": cap, "copies": repack},
        "admission": False,
        "g2": False,
        "allow_comparison": False,
    }


if __name__ == "__main__":
    print(json.dumps(verify(read()), sort_keys=True, allow_nan=False))
