"""Rebind exact tasks across A, G1 and AA. Export clocks and counts only."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_parent_replay as history
from . import paired_35b as http
from .training_history import _json

DATA = history.DATA.with_name("rtx-a6000-slack-20261226.json")
PIN = "b53b384f1ac59d1bcdfe8963073aa335e917148e92ee6be521a658f0eb143e7f"
CONTROLS = ("A", "AA")


def need(condition, reason):
    if not condition:
        raise ValueError(f"unverified G1 timing ({reason})")


def aligned(waves, sizes):
    identity = []
    end = {}
    for key in ("A", "B", "AA"):
        rows = waves[key]["requests"]
        need(
            [r["prompt_tokens"] for r in rows] == sizes
            and all(
                r["correct"] is True and r["finish_reason"] == "stop" for r in rows
            ),
            "shape or accuracy",
        )
        identity.append(
            [
                (
                    r["key"],
                    r["prompt_sha256"],
                    r["answer_sha256"],
                    r["completion_tokens"],
                )
                for r in rows
            ]
        )
        end[key] = [r["latency_ms"] for r in rows]
    need(
        identity[0] == identity[1] == identity[2]
        and identity[0][0][0] != identity[0][1][0],
        "unmatched tasks",
    )
    return end, [r[-1] for r in identity[0]]


LEGACY = "15931b25cfb38023768f9944933a720faec8fc8e899e9a8b4f3c9c25dc46f674"


def project(source, obs, *, legacy):
    arms = {arm["name"]: arm["result"] for arm in source["arms"]}
    need(
        list(arms) == obs["order"].split(",") and len(arms) == len(source["arms"]) == 3,
        "order",
    )
    for result in arms.values():
        need(result["seed"] == source["seed"] == obs["seed"], "seed")
        http.replay(result)
    sizes = []
    for j, wave in enumerate(history.parent.WAVES):
        block = {a: r["copy_waves"][wave - 1] for a, r in arms.items()}
        _, lengths = aligned(block, [149, 149])
        sizes.append(lengths)
        for a, w in block.items():
            previous = obs["pairs"][a][j]
            need(
                previous["wave"] == wave
                and all(
                    previous[k] == [v[k] for v in w["requests"]]
                    for k in ("ttft_ms", "latency_ms")
                ),
                "copy clocks",
            )
    mixed = {a: r["quality_waves"][-1] for a, r in arms.items()}
    end, lengths = aligned(mixed, [55, 26])
    for a, w in mixed.items():
        need(
            [v["ttft_ms"] for v in w["requests"]] == obs["tail_55_26_ttft_ms"][a],
            "mixed clocks",
        )
        whole = arms[a]["quality_waves"]
        metrics = http._metrics(whole)
        # One pinned legacy verdict reports only percentile metrics.
        if legacy:
            for k in ("output_tps", "per_user_tps", "requests_per_s"):
                metrics.pop(k)
        need(
            [x["width"] for x in whole] == [16, 2]
            and metrics == {**obs["mixed"][a], "accuracy": 1.0},
            "mixed p95",
        )
    return {"copy_output": sizes, "mixed_output": lengths, "mixed_end_ms": end}


def extract(transfers):
    """Only reopen exact bytes already regraded by the original Watcher."""
    rows = history.load()
    need({r["bundle"] for r in rows} == transfers.keys(), "incomplete transfer set")
    result = {}
    for row in rows:
        digest = row["bundle"]
        raw = history.generation_bundle._read(
            Path(transfers[digest]).absolute(), 4 << 20
        )
        need(sha(raw) == digest, "archive")
        with ZipFile(BytesIO(raw)) as z:
            names = [n for n in z.namelist() if n.endswith("/archive.json")]
            need(len(names) == 1, "one parent")
            arch = _json(z.read(names[0]))
        need(sha(encode(arch)) == row["observation"], "observation")
        result[row["observation"]] = [
            project(s, r, legacy=row["observation"] == LEGACY)
            for s, r in zip(arch["rounds"], row["rounds"], strict=True)
        ]
    return result


def load(path=DATA):
    raw = history.generation_bundle._read(Path(path).absolute(), 128 << 10)
    need(sha(raw) == PIN, "clock digest")
    return _json(raw)
