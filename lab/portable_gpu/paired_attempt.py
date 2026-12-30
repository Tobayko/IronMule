"""Audit the A40 startup failure and replay the conditional resident-set estimate.

These files describe a vLLM-only measurement. They never enter a comparison,
a generation or a training target. No GPU or downloaded weight file is needed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ironmule import w4_kernels, w4_memory

from . import paired_audit as paired
from .paired_audit import require

ROOT = Path(__file__).with_name("results")
PINS = {
    "tuning-failure": "dbe2cceddd2da242ea0437d0e9a948373a06c5971439c09b158ec3bf4e89bc53",
    "unpaired": "df5cffc4105b99d6f1f0634c08e5aa52a831c4e5b1d3578028667ff88d9f892f",
    "memory": "69461d9013a6266c3d6fdef416103f71196b83fd6539c54b532f614e36f9ac85",
}
HEADER = "c1c0c3d90cbf4ea073d89fa4e2e1a675c2dbb9762f61a30e31fecaf237c24e32"


def read(key):
    raw = (ROOT / f"qwen3-32b-a40-{key}-20261230.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PINS[key], "archive changed")
    return json.loads(
        raw,
        object_pairs_hook=paired._unique,
        parse_constant=paired._scalar,
        parse_float=paired._scalar,
    )


def _events(record):
    require(
        record["schema"] == "ironmule.paired-attempts/1"
        and record["g2"] is False
        and record["job_status"] == 3
        and record["device_type"] == "NVIDIA A40"
        and record["gguf_sha256"] == paired.GGUF[4]
        and record["tokenizer_sha256"] == paired.TOKEN_HASH
        and set(record["reports"]) == {"gguf", "awq"},
        "different attempt",
    )
    for kind, report in record["reports"].items():
        native = kind == "awq"
        actors = paired.DEPLOYMENTS if native else paired.ENGINES
        order = [
            (name, rep)
            for rep in range(3)
            for name in actors[:: 1 if rep % 2 == 0 else -1]
        ]
        require(
            report["protocol"] == kind
            and report["data_only"] is True
            and report["admission"] is report["candidate"] is False
            and report["rows"] == (0 if native else 18)
            and report["errors"] == (1 if native else 3)
            and report["widths"] == paired.WIDTHS
            and report["seed"] == paired.PARAMETERS["seed"]
            and [(a["arm"], a["repeat"]) for a in report["events"]] == order,
            "wrong attempted arms",
        )
        for i, a in enumerate(report["events"]):
            if native and i:
                require(
                    a["started"] is a["ready"] is False
                    and a["failure"] is None
                    and a["widths_recorded"] == [],
                    "invented AWQ attempt",
                )
                continue
            played = a["arm"] == "vllm"
            require(
                a["started"] is True
                and a["ready"] is played
                and a["widths_recorded"] == (paired.WIDTHS if played else []),
                "invented or lost timing",
            )
            f = a["failure"]
            if played:
                require(
                    f is None and a["prompt_digest_verified"] is True,
                    "unverified inputs",
                )
                continue
            require(
                isinstance(f, dict)
                and f["startup_reason"] == "quality_gate_refused"
                and f["stage"] == "starting"
                and f["repeat"] == a["repeat"]
                and f["exit_code"] == 1
                and [r["kernel_mode"] for r in f["gate"]] == ["generated", "stock"]
                and all(
                    not r["passes"]
                    and r["diagnostic"]["stage"] == "tuning"
                    and r["diagnostic"]["code"] == "out_of_memory"
                    and r["diagnostic"]["exit_code"] == -6
                    for r in f["gate"]
                ),
                "changed failed startup",
            )


def _unpaired(record, solo):
    params = solo["protocol"]
    require(
        solo["schema"] == "ironmule.unpaired-gguf/1"
        and solo["evidence"] == "vllm_only"
        and solo["admission"] is solo["g2"] is False
        and solo["source"] == PINS["tuning-failure"]
        and solo["model"] == paired.GGUF[2]
        and solo["artifacts"]
        == {"gguf_sha256": paired.GGUF[4], "tokenizer_sha256": paired.TOKEN_HASH}
        and params["id"] == paired.compare.PROTOCOL
        and params["vllm_mode"] == "default"
        and params["engines"] == list(paired.ENGINES)
        and params["ttft_definition"] == paired.compare.TTFT_DEFINITION
        and all(paired._same(params[k], v) for k, v in paired.PARAMETERS.items())
        and 0
        < solo["elapsed_seconds"]
        == record["reports"]["gguf"]["elapsed_seconds"]
        <= params["budget_seconds"]
        and len(solo["arms"]) == 3
        and len(solo["runs"]) == 18,
        "unmatched unpaired data",
    )
    for rep, arm in enumerate(solo["arms"]):
        ident = arm["identity"]
        require(
            arm["engine"] == ident["engine"] == "vllm"
            and rep == arm["repeat"]
            and ident["version"] == "0.11.0"
            and ident["provider"] == "cuda"
            and ident["placement_verified"] is True
            and ident["device"] == solo["device"]
            and ident["device_name"] == record["device_type"]
            and ident["tokenizer_sha256"] == paired.TOKEN_HASH
            and ident["tokenizer_files"] == paired.FILES
            and ident["gguf_sha256"] == paired.GGUF[4]
            and arm["tokenization"]
            == {"verified": True, "digest": paired.PROMPTS[rep][0]},
            "unverified arm",
        )
        for j, width in enumerate(paired.WIDTHS):
            row = solo["runs"][rep * len(paired.WIDTHS) + j]
            require(
                (row["engine"], row["repeat"], row["concurrency"])
                == ("vllm", rep, width),
                "unexpected row",
            )
            paired._row(row, False, rep, width)
    paired._check_inputs(solo["runs"], ("vllm",), "engine", False)
    return {
        str(w): paired._metrics([r for r in solo["runs"] if r["concurrency"] == w])
        for w in paired.WIDTHS
    }


def geometry(header):
    return w4_memory.Dense(
        **{**header, "copies": tuple((tuple(k), n) for k, n in header["copies"])}
    )


def projection(record, archive):
    c = archive["calibration"]
    require(
        archive["schema"] == "ironmule.w4-projection/1"
        and archive["prefix_sha256"] == HEADER
        and archive["attempt_sha256"] == PINS["tuning-failure"]
        and archive["prefix_bytes"] == 16 << 20
        and archive["admission"]
        is archive["g2"]
        is archive["resident_measured"]
        is False
        and c["version"] == w4_kernels.VERSION
        and c["limit"] == w4_kernels.ERROR_BOUND
        and c["source"] == w4_kernels.source_digest()
        and c["calibrated"] == len(c["entries"]) == 40
        and c["gguf"] == paired.GGUF[4]
        and c["device"] == record["device_type"]
        and c["measurements"] == 7964
        and all(w4_kernels._eligible(e) for e in c["entries"]),
        "calibration mismatch",
    )
    # All five measured widths of all eight shapes qualified in this capture.
    table = w4_kernels.table_lines({"entries": c["entries"]}).encode()
    require(
        hashlib.sha256(table).hexdigest() == c["table"]
        and len(table.splitlines()) == 256,
        "incomplete dispatch",
    )
    model = geometry(archive["geometry"])
    plans = {}
    for free in (34, 37, 42, 43, 44):
        plan = w4_memory.plan(
            model,
            table,
            free=free << 30,
            total=record["memory_mib"] << 20,
            context=2048,
            width=8,
            physical=8192,
        )
        r = plan.record
        require(
            r["initial_repack"] == 19596984320
            and r["kv"] == 8589934592
            and r["total"] - r["model"] - r["kv"] - r["initial_repack"] == 356731232,
            "changed original exposure",
        )
        plans[str(free)] = r
    return plans


def replay():
    failed = read("tuning-failure")
    _events(failed)
    return {
        "scope": "unpaired",
        "vllm": _unpaired(failed, read("unpaired")),
        "conditional_memory_by_free_gib": projection(failed, read("memory")),
        "ironmule_cells": 0,
        "ratio": None,
        "admission": False,
        "g2": False,
    }


if __name__ == "__main__":
    print(json.dumps(replay(), sort_keys=True, allow_nan=False))
