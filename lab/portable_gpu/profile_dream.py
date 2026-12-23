"""Replay a pinned direct GGML trace and prioritize one isolated kernel investigation.

The output cannot be used as HTTP evidence or as a candidate. Never compile
names from a trace. Source routing here is a fixed map to existing lab checks.
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from ironmule import experience
from ironmule._experience_store import DIGEST, encode, sha

from . import generation_bundle, kernel_profile, paired_35b, paired_watch

KIND = "dream.kernel-profile.v1"


def _require(ok, message):
    if not ok:
        raise ValueError(f"unverified GPU profile ({message})")


def _int(value, minimum=0, maximum=2**63 - 1):
    return type(value) is int and minimum <= value <= maximum


def _digest(value):
    return type(value) is str and DIGEST.fullmatch(value)


def _identity(scope, source):
    hw = scope["hardware"]
    objects = scope["binary"]
    _require(set(scope) == {"version", "hardware", "binary", "model", "torch", "cuda", "oracle", "source",
                            "serving_authorized", "decode_limit", "workload"}
             and scope["version"] == kernel_profile.VERSION and scope["serving_authorized"] is False
             and scope["model"] == paired_watch.MODEL_SHA256
             and scope["source"] == source
             and scope["workload"] == [paired_35b.workload_digest(s) for s in paired_35b.SEEDS]
             and _int(scope["decode_limit"], kernel_profile.DECODE_STEPS, kernel_profile.DECODE_STEPS)
             and encode(scope["oracle"]) == encode({"matched": 40, "fallback_batches": 3}), "protocol")
    _require(hw["gpu"] == "NVIDIA RTX A6000" and hw["cc"] == "8.6" and _int(hw["vram_mib"], 44000)
             and _digest(hw["device_sha256"]) and all(isinstance(s, str) and s.strip() for s in
             (hw["cpu"], hw["driver"], hw["arch"], scope["torch"], scope["cuda"]))
             and {"backend/CUDA", "llama_backend_init", "ggml_init", "ggml_backend_reg_count"} <= objects.keys()
             and all(_digest(d) for d in objects.values()), "hardware or binary")


def _phase(row):
    if not row["prompt"]:
        return "decode"
    return "joint" if row["decode"] else "prefill"


def _family(name):
    if "mul_mat_vec_q" in name:
        return "MMVQ"
    if "mul_mat_q" in name:
        return "MMQ"
    if "gemm" in name.lower():
        return "GEMM"
    if "im_compact_partial" in name or "im_compact_finish" in name or "argmax" in name.lower():
        return "argmax"
    return "other"


def _symbols(rows):
    _require(type(rows) is list and 0 < len(rows) <= 8192, "launch table")
    result = []
    for name, grid, block in rows:
        _require(type(name) is str and 0 < len(name) <= 8192 and name.isprintable()
                 and all(type(dims) is list and len(dims) == 3 and all(_int(x, 1, 2**31 - 1) for x in dims)
                         for dims in (grid, block)) and block[0] * block[1] * block[2] <= 1024, "launch shape")
        result.append((name, tuple(grid), tuple(block)))
    _require(len(set(result)) == len(result), "duplicate launch shape")
    return result


def _phase_cost(batches, symbols, used):
    # Sum durations by launch. The union is reported separately so concurrent
    # streams never masquerade as elapsed wall time.
    cost, counts, families = Counter(), Counter(), Counter()
    busy = 0
    for b in batches:
        _require(set(b) == {"span_ns", "events", "prompt", "decode", "logits"}
                 and _int(b["span_ns"], 1) and type(b["events"]) is list and b["events"], "empty phase")
        end = 0
        previous = -1
        for start, duration, index in b["events"]:
            _require(_int(start, max(0, previous)) and _int(duration, 1)
                     and start + duration <= b["span_ns"] and _int(index, 0, len(symbols) - 1), "event interval")
            used.add(index)
            symbol = symbols[index]
            cost[symbol] += duration
            counts[symbol] += 1
            previous = start
            busy += max(0, start + duration - max(end, start))
            end = max(end, start + duration)
    totals = Counter()
    for launch, elapsed in cost.items():
        totals[launch[0]] += elapsed
        families[_family(launch[0])] += elapsed
    top = sorted(totals, key=lambda x: (-totals[x], x))
    name = top[0]
    launches = [{"grid": list(k[1]), "block": list(k[2]), "count": counts[k], "ns": cost[k]}
                for k in sorted(cost, key=lambda x: (-cost[x], x)) if k[0] == name]
    return {"batches": len(batches), "kernels": sum(counts.values()), "sum_ns": sum(totals.values()),
            "union_ns": busy, "families_ns": dict(families), "leader": name, "leader_ns": totals[name],
            "unique_leader": len(top) == 1 or totals[name] > totals[top[1]],
            "leading_shapes": launches, "by_kernel_ns": dict(totals)}


def _answers(rows, tasks):
    _require(type(rows) is list and len(rows) == len(tasks), "missing answers")
    for item, task in zip(rows, tasks, strict=True):
        _require(set(item) == {"digest", "tokens", "reason", "correct"} and _digest(item["digest"])
                 and _int(item["tokens"], 1, task.limit) and item["correct"] is True
                 and (item["reason"] == "eos" or (item["reason"] == "length" and item["tokens"] == task.limit)),
                 "incorrect or incomplete answer")


def _wave(row, tasks):
    _require(set(row) == {"reference", "profiled", "full_shapes", "lengths", "prompt_sha256",
                          "batches", "symbols", "outside"}, "wave fields")
    _answers(row["reference"], tasks)
    _require(encode(row["reference"]) == encode(row["profiled"]), "profiling changed an answer")
    lengths, shapes = row["lengths"], row["full_shapes"]
    _require(_digest(row["prompt_sha256"]) and type(lengths) is list and len(lengths) == len(tasks)
             and all(_int(x, 2, 1024 - t.limit) for x, t in zip(lengths, tasks, strict=True)), "prompts")
    _require(type(shapes) is list and 1 <= len(shapes) <= 4096, "shape count")
    for s in shapes:
        _require(set(s) == {"decode", "prompt", "logits"} and _int(s["decode"], 0, 16)
                 and _int(s["prompt"], 0, 16384) and _int(s["logits"], 1, len(tasks))
                 and s["logits"] <= s["decode"] + s["prompt"], "shape")
    _require(sum(lengths) == sum(s["prompt"] for s in shapes)
             and sum(s["logits"] for s in shapes) == sum(a["tokens"] for a in row["profiled"]), "token coverage")
    outs = row["outside"]
    _require(set(outs) == {"count", "duration_ns"} and all(_int(v) for v in outs.values())
             and bool(outs["count"]) == bool(outs["duration_ns"]), "outside activities")
    batches = row["batches"]
    decodes = [i for i, s in enumerate(shapes) if not s["prompt"]]
    limit = kernel_profile.DECODE_STEPS
    _require(decodes and type(batches) is list and len(batches) == (
        decodes[limit - 1] + 1 if len(decodes) >= limit else len(shapes))
        and not any(s["prompt"] for s in shapes[len(batches):]), "truncated profile")
    groups = defaultdict(list)
    for i, b in enumerate(batches):
        _require(encode({k: b[k] for k in shapes[i]}) == encode(shapes[i]), "shape mismatch")
        groups[_phase(b)].append(b)
    symbols = _symbols(row["symbols"])
    used = set()
    phases = {name: _phase_cost(group, symbols, used) for name, group in groups.items()}
    _require(len(used) == len(symbols), "unreferenced kernel")
    return {"prompt_rows": sum(lengths), "responses": len(tasks), "outside": outs, "phases": phases}


def nominate(waves):
    """Select by conservative share within each prompt phase, equal weight per load.

    A load contributes only to its own unique leader in both seeds. A
    missing or unstable leader contributes zero. Equal scores abstain.
    """
    votes = defaultdict(list)
    for case in kernel_profile.CASES:
        left, right = (waves[f"{seed}-{case}"]["phases"].get("prefill") for seed in paired_35b.SEEDS)
        if not (left and right and left["unique_leader"] and right["unique_leader"]
                and left["leader"] == right["leader"]):
            continue
        votes[left["leader"]].append((case, min(p["leader_ns"] / p["sum_ns"] for p in (left, right))))
    scores = {name: sum(s for _, s in rows) / len(kernel_profile.CASES) for name, rows in votes.items()}
    best = [name for name, score in scores.items() if score == max(scores.values())]
    if len(best) != 1:
        return None
    symbol, = best
    family = _family(symbol)
    route = {"MMQ": "inspect-mmq-specialization", "MMVQ": "inspect-mmvq-specialization",
             "argmax": "inspect-reduction"}.get(family, "inspect-unmapped-kernel")
    return {"phase": "prefill", "symbol": symbol, "family": family, "route": route,
            "priority": scores[symbol], "support": dict(votes[symbol]), "serving_authorized": False}


def analyze(raw, digest):
    """Reconstruct decisions from the pinned capture, never from supplied summary statistics."""
    return _analyze(raw, digest, sha(Path(kernel_profile.__file__).read_bytes()))


def analyze_20261221(raw):
    """Read the exact pre-timing-extension capture for historical diagnosis only."""
    return _analyze(raw, "b5e8fa52f0e04d220d8cf865bebefadde38bbaa5d6b24286dc9781ad9ebab8ff",
                    "e3800e8c761b715e345b4277585dff5d17b603f7607f51ef556b429460e4764a")


def _analyze(raw, digest, source):
    _require(sha(raw) == digest, "archive digest")
    expected = {f"{s}-{k}": tasks for s in paired_35b.SEEDS for k, (tasks, _) in kernel_profile.panel(s).items()}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = ["scope.json", *(key + ".json" for key in expected)]
        _require(z.namelist() == names and not z.comment and sum(f.file_size for f in z.infolist()) < 128 << 20
                 and all(0 < f.file_size < 24 << 20 and not f.flag_bits and not f.extra and not f.comment
                         and f.compress_type == zipfile.ZIP_DEFLATED for f in z.infolist()), "archive inventory")

        def read(name):
            body = z.read(name + ".json")
            value = json.loads(body, object_pairs_hook=paired_watch._unique_pairs)
            _require(encode(value) == body, "noncanonical evidence")
            return value

        scope = read("scope")
        _identity(scope, source)
        waves, prompts = {}, {}
        for key, tasks in expected.items():
            row = read(key)
            waves[key] = _wave(row, tasks)
            seed, case = key.split("-", 1)
            if case in ("mixed16", "2+14", "7+9"):
                prompts.setdefault(seed, row["prompt_sha256"])
                _require(prompts[seed] == row["prompt_sha256"], "staggered prompts changed")
        _require(len(set(prompts.values())) == len(paired_35b.SEEDS), "repeated mixed workload")
    return {"kind": KIND, "scope_sha256": sha(encode(scope)), "archive_sha256": digest,
            "waves": waves, "next_investigation": nominate(waves), "serving_authorized": False,
            "performance_evidence": False}


def replay(archive, digest, store, *, restart=False):
    """Keep local CPU advice separate from qualification and reject imported checkpoints."""
    raw = generation_bundle._read(archive, 32 << 20)
    report = analyze(raw, digest)
    memory = experience.Memory(store / "offline-kernel-profile")
    if restart:
        _require(memory.root.is_dir(), "missing checkpoint")
    memory.verify()
    scope = {"scope_sha256": report["scope_sha256"], "archive_sha256": digest}
    payload = {"report_sha256": sha(encode(report)), "serving_authorized": False}
    if not restart and not list(memory.entries(kind=KIND, scope=scope)):
        memory.append(KIND, scope, payload, artifacts={"report.json": encode(report)})
    memory.verify()
    record, = memory.entries(kind=KIND, scope=scope)
    _require(not record["imported"] and encode(record["payload"]) == encode(payload)
             and memory.read_artifact(record["id"], "report.json") == encode(report), "checkpoint drift")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("digest")
    parser.add_argument("store", type=Path)
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--prefix-panel", type=Path, metavar="BUILD",
                        help="Investigate a rejected J8 panel using its verified prefix build and raw ZIP")
    args = parser.parse_args()
    if args.prefix_panel is not None:
        from . import profile_feedback

        result = profile_feedback.replay(args.archive, args.digest, args.store, args.prefix_panel,
                                         restart=args.restart)
    else:
        result = replay(args.archive, args.digest, args.store, restart=args.restart)
    print(json.dumps(result, allow_nan=False))
