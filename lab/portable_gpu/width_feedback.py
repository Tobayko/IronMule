"""Reopen a rejected exact-eight study before scheduling new private probes.

The compact record is a search suggestion. It never supplies local baseline
timings, authorizes a worker or supersedes local replay and cooldown checks.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path
from statistics import mean

from ironmule import arrival_policy, ttft_policy
from ironmule._experience_store import DIGEST, encode, sha

from . import generation_bundle, paired_watch


def _check(ok):
    if not ok:
        raise ValueError("unverified width feedback")


def validate(scope):
    """Check compact experimental inputs. Provenance is checked by derive on the study host."""
    rt = scope["runtime"]
    f = rt["width_feedback"]
    counts = {"slower_two", "supporters", "missed_pairs", "early_losses", "full_pairs", "retry_at_ns"}
    _check(type(f) is dict and set(f) == counts | {"source", "task", "serving_authorized"}
           and rt.get("width_search") == ttft_policy.WIDTH_SEARCH
           and rt.get("cold_handoff") == arrival_policy.HANDOFF
           and all(type(f[k]) is int for k in counts)
           and all(type(f[k]) is str and DIGEST.fullmatch(f[k]) for k in ("source", "task"))
           and f["serving_authorized"] is False
           and 18 < f["slower_two"] <= 36 and 2 <= f["supporters"] <= 3
           and 2 <= f["missed_pairs"] <= 5 and f["full_pairs"] == 6 - f["missed_pairs"]
           and 2 <= f["early_losses"] <= f["missed_pairs"]
           and 0 < f["retry_at_ns"] < 2**63)
    _check(scope["hardware"]["cc"] == "8.6" and scope["gguf_sha256"] == paired_watch.MODEL_SHA256
           and _task(scope) == f["task"])


def _task(scope):
    return sha(encode([scope[k] for k in ("model", "gguf_sha256", "workloads")]))


def _screen(screen):
    rows = screen["rows"]
    ref = min(mean(rows[i]["sample"]["decode"][:2]) for i in (0, 13))
    uniform = rows[1:13]
    design = Counter((row["plan"]["packed"], tuple(row["plan"]["stripe_map"])) for row in uniform)
    _check(design == Counter({(p, (w,) * 3): 2 for p in (0, 1) for w in (8, 16, 32)}))
    _check(not any(r["plan"].get("stripe_map", [1])[0] == 0 for r in rows))
    return sum(mean(row["sample"]["decode"][:2]) > ref for row in uniform)


def _missed(period):
    arm, = (a for a in period["arms"] if a["name"] == "B")
    result = arm["result"]
    first = result["quality_waves"][0]
    before = result["copy_waves"][-1]["worker"]
    after = first["worker"]
    sizes = Counter(r["prompt_tokens"] for r in first["requests"])
    possible = sum(count // 2 for count in sizes.values())
    actual = after["prefill"]["calls"] - before["prefill"]["calls"]
    _check(first["width"] == 16 and max(sizes) <= 64 and 0 <= actual <= possible == 6)
    if actual == possible:
        return 0
    events = after["arrivals"]["events"]
    cold = events[-1]
    timing = cold["dispatch"]
    # Distinguish an observed deficit from direct evidence of a write
    # before the first frame. Neither proves receipt by the worker.
    if (after["arrivals"]["groups"] - before["arrivals"]["groups"] == 1
            and 2 <= timing["consumers"] < 16 and timing["consumers"] + cold["streamed"] == 16
            and cold["early"] and cold["early"]["sent"] == cold["streamed"]
            and cold["early"]["at_us"] < timing["frame_us"]):
        return 2
    return 1


def derive(bundle, digest):
    """Validate all raw orders and immutable history with the ordinary journal verifier."""
    with tempfile.TemporaryDirectory() as work:
        root = Path(work) / "study"
        result = generation_bundle.unpack(Path(bundle), root, digest)
        status = generation_bundle._json(root / "status.json")
        steps = result["trials"]
        parent = result["reported_winner"]
        progress = status["progress"]
        _check(result["answers"] == 2544 and not result["import_authorized"] and result["promotions"] == 1
               and status["active"] == parent == steps[0]["event"] and status["generation"] == 1
               and [s["status"] for s in steps] == ["passed", "veto", "veto", "veto"]
               and all(s["parent"] == parent and s["shape"] == [256, 64] for s in steps[1:])
               and progress["blocked"] is True and progress["distinct_vetoes"] == 3 and progress["state"] == "cooldown")
        slower = supporters = missed = early = full = 0
        folders = sorted(root.glob("[0-9]*"), key=lambda p: int(p.name))
        for folder, trial in zip(folders[1:], steps[1:], strict=True):
            archive = generation_bundle._json(folder / "archive.json")
            scope = archive["scope"]
            _check(scope["runtime"].get("width8") == "exact-eight-v1"
                   and "cold_handoff" not in scope["runtime"] and scope["strategy"] == trial["strategy"])
            slower += _screen(archive["screen"])
            issues = [_missed(order) for order in archive["rounds"]]
            missed += sum(bool(i) for i in issues)
            early += issues.count(2)
            supporters += int(any(issues))
            full += issues.count(0)
        receipt = {"source": digest, "task": _task(scope), "slower_two": slower, "missed_pairs": missed,
                   "early_losses": early, "full_pairs": full, "supporters": supporters, "retry_at_ns": progress["retry_at_ns"],
                   "serving_authorized": False}
        validate(dict(scope, runtime=dict(scope["runtime"], width_feedback=receipt,
                                          width_search=ttft_policy.WIDTH_SEARCH, cold_handoff=arrival_policy.HANDOFF)))
        return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("digest")
    args = parser.parse_args()
    print(json.dumps(derive(args.archive, args.digest), sort_keys=True, separators=(",", ":")))
