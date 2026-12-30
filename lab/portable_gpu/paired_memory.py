"""Cross-check startup capacity decisions against a paired Qwen3-32B report.

Measured calibration, estimated residence, observed allocation and the
per-width dispatch policy are separate quantities. None identifies which
kernel produced a particular output token.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from ironmule import w4_kernels, w4_memory

from . import paired_attempt, paired_audit
from .paired_audit import require

COUNTS = [*range(1, 9), 16, 24, 32]
EXPOSED = (
    "mode",
    "initial_shapes",
    "retained_shapes",
    "initial_repack",
    "repack",
    "initial_physical",
    "physical",
    "workspace",
    "reserve",
    "kv",
    "width_limit",
    "initial_workspace",
    "free_bucket",
    "total",
    "model",
    "context",
    "gate_width",
    "other",
)


def table(c):
    """Check all three winning rounds, preserve all explicitly rejected widths."""
    require(
        c["isolated"] is True
        and c["cc"] == "86"
        and c["device"] in ("NVIDIA A40", "NVIDIA RTX A6000")
        and c["gguf"] == paired_audit.GGUF[4]
        and c["version"] == w4_kernels.VERSION
        and c["source"] == w4_kernels.source_digest()
        and c["limit"] == w4_kernels.ERROR_BOUND
        and paired_audit.compare._sha256(c["kernel"])
        and paired_audit.compare._sha256(c["table"])
        and c["geometry"] == paired_attempt.read("memory")["geometry"]
        and c["measurements"]
        >= len(c["rounds"])
        == 3 * c["calibrated"]
        == 3 * len(c["entries"])
        > 0,
        "different calibration or geometry",
    )
    w4_memory.confirm_measurements(
        {"entries": c["entries"], "error_bound": c["limit"], "measured": c["rounds"]},
        limit=w4_kernels.ERROR_BOUND,
    )
    cols = ("type", "N", "K", "B")
    rejected = [dict(zip(cols, values, strict=True)) for values in c["rejected"]]
    all_keys = {tuple(row[k] for k in cols) for row in c["entries"] + rejected}
    model = paired_attempt.geometry(c["geometry"])
    # This study calibrates each production matrix at every native width.
    # The only lookup is the Q4 embedding. A missing measurement must not be
    # turned into an untested width that may inherit a neighbour's result.
    expected = {
        (*shape, width)
        for shape in model.budgets()
        if not (shape[0] == 12 and shape[1] > 100_000)
        for width in w4_kernels.TOKENS
    }
    require(
        len(all_keys) == len(c["entries"]) + len(rejected)
        and all_keys == expected
        and all(type(i) is int for key in all_keys for i in key),
        "missing, unmatched or duplicate shape",
    )
    for e in c["entries"]:
        code, n, k = e["type"], e["N"], e["K"]
        weight = n * (k // 256) * {12: 144, 14: 210}[code]
        packed = ((n + 15) // 16) * (k // 256) * w4_memory.TILES[code]
        require(
            type(e["copies"]) is int
            and 1 <= e["copies"] <= 32
            and type(e["half_only"]) is bool
            and e["variant"] >= 0
            and e["ksplit"] in w4_kernels.KSPLITS
            and (e["ksplit"] == 1 or k // 256 >= 2 * e["ksplit"])
            and type(e["packed_bytes"]) is int
            and e["packed_bytes"] == packed
            and e["gb_s"] == round(weight / e["us"] / 1e3, 1),
            "inconsistent calibration costs",
        )
    costs = {
        tuple(r[col] for col in cols): (r["packed_bytes"], r["copies"])
        for r in c["entries"]
    }
    require(
        all(
            type(r["packed_bytes"]) is type(r["copies"]) is int
            and costs[tuple(r[col] for col in cols)] == (r["packed_bytes"], r["copies"])
            for r in c["rounds"]
        ),
        "calibration inputs changed between rounds",
    )
    raw = w4_kernels.table_lines(
        {"entries": c["entries"], "measured": rejected}
    ).encode()
    require(hashlib.sha256(raw).hexdigest() == c["table"], "altered source table")
    return model, raw


def _check_envelope(status, binding, plan):
    """Reconstruct the extra headroom without trusting the planner or CLI."""
    capacity = status["capacity"]
    total = status["proposed"]["total"]
    unit = 1 << 30
    cap = (total // unit - 2) * unit
    observed = capacity["observed_bucket"]
    require(
        _envelope_size(capacity["ceiling"])
        and _envelope_size(observed)
        and cap == capacity["ceiling"] == status["proposed"]["free_bucket"]
        and cap <= observed <= total
        and set(capacity) == {"policy", "ceiling", "observed_bucket"}
        and capacity["policy"] == "repeatable"
        and plan is not None
        and plan.dispatch
        and status["mode"] == plan.record["mode"] != "stock"
        and binding["w4_table_sha256"] == plan.record["selection_sha256"]
        and type(status["repacked_bytes_at_start"]) is int
        and status["repacked_bytes_at_start"] == plan.repack > 0,
        "unproven repeatable allocation",
    )


def _envelope_size(value):
    return type(value) is int and value > 0 and value % (1 << 30) == 0


def _arm(c, model, raw, identity):
    require(
        identity["engine"] == "ironmule"
        and identity["device_name"] == c["device"]
        and identity["autonomous"] is True
        and identity["serving_device"] == "gpu"
        and identity["gguf_sha256"] == c["gguf"],
        "wrong server",
    )
    status = identity["w4_memory"]
    binding = identity["ggml"]
    proposal = status["proposed"]
    require(
        binding["seq_ctx"] == 2048
        and type(binding["seqs"]) is int
        and binding["seqs"] > 0,
        "changed context",
    )
    stock = status["mode"] == "stock"
    plan = None
    if not stock or proposal != {"mode": "stock"}:
        plan = w4_memory.plan(
            model,
            raw,
            free=proposal["free_bucket"],
            total=proposal["total"],
            context=2048,
            width=8,
            physical=8192,
        )
        require(
            paired_audit._same(proposal, {k: plan.record[k] for k in EXPOSED}),
            "unreproducible capacity plan",
        )
    if "capacity" in status:
        _check_envelope(status, binding, plan)
    measured = status["repacked_bytes_at_start"]
    mask = binding["kernel_mask"]
    require(
        set(mask) == {"tokens_served", "q6k_tokens_served"}
        and type(binding["pack"]) is bool
        and type(binding["ubatch"]) is int
        and binding["ubatch"]
        == (plan.physical if not stock and binding["pack"] else 512),
        "inconsistent dispatch or physical batch",
    )
    if stock:
        require(
            binding["kg_sha256"] is binding["w4_table_sha256"] is measured is None
            and binding["pack"] is False
            and all(v is None for v in mask.values()),
            "stock still attached",
        )
    else:
        require(
            status["mode"] == proposal["mode"]
            and plan.dispatch
            and c["kernel"] == binding["kg_sha256"]
            and binding["w4_table_sha256"] == plan.record["selection_sha256"]
            and binding["seqs"] <= plan.max_width
            and (
                measured is None
                or type(measured) is int
                and 0 <= measured <= plan.repack
            ),
            "different served table, width or allocation",
        )
        require(
            all(
                isinstance(v, list)
                and all(type(b) is int and b in COUNTS for b in v)
                and v == sorted(set(v))
                for v in mask.values()
            ),
            "invalid dispatch mask",
        )
    return {
        "mode": status["mode"],
        "chosen_width": binding["seqs"],
        "copies_at_start": measured,
        "forecast": proposal.get("repack"),
        "retained_shapes": proposal.get("retained_shapes"),
        "mask": mask,
        "selection": binding["w4_table_sha256"],
    }


def verify(calibration, gguf, awq=None, *, require_repeatable=False):
    if awq is None:
        require(
            paired_audit.audit(gguf)["scope"] == "same-gguf",
            "not a same-GGUF comparison",
        )
    else:
        paired_audit.together(gguf, awq)
    model, raw = table(calibration)
    reports = {"gguf": gguf["arms"]}
    if awq is not None:
        reports["awq"] = awq["deployments"]
    frozen = (
        require_repeatable
        or any(
            report.get("export", {}).get("memory_profile") == "repeatable"
            for report in (gguf, awq)
            if report is not None
        )
        or any(
            "capacity" in a["identity"].get("w4_memory", {})
            for arms in reports.values()
            for a in arms
        )
    )
    runs = {}
    pinned = None
    for tag, arms in reports.items():
        runs[tag] = [
            _arm(calibration, model, raw, a["identity"])
            for a in arms
            if a["identity"]["engine"] == "ironmule"
        ]
        require(len(runs[tag]) == 3, "missing W4 startup")
        if frozen:
            for a in arms:
                if a["identity"]["engine"] != "ironmule":
                    continue
                memory = a["identity"]["w4_memory"]
                require("capacity" in memory, "missing repeatable plan")
                if pinned is None:
                    pinned = memory["proposed"]
                require(
                    paired_audit._same(pinned, memory["proposed"]),
                    "changed repeatable plan",
                )
            require(
                len({row["chosen_width"] for row in runs[tag]}) == 1,
                "width changed within a repeatable comparison",
            )
    require(
        len({(r["mode"], r["selection"]) for rows in runs.values() for r in rows}) == 1,
        "mixed W4 and stock startups",
    )
    return {
        "runs": runs,
        "admission": False,
        "g2": False,
        "per_token_dispatch_verified": False,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("calibration", type=Path)
    cli.add_argument("gguf", type=Path)
    cli.add_argument("--awq", type=Path)
    cli.add_argument("--require-repeatable", action="store_true")
    args = cli.parse_args()
    args_ = [
        paired_audit.read(path)
        for path in (args.calibration, args.gguf, args.awq)
        if path is not None
    ]
    result = verify(*args_, require_repeatable=args.require_repeatable)
    print(json.dumps(result, allow_nan=False, sort_keys=True))
