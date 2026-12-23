"""Receive mixed study data in a process importing only the pinned worker."""

from __future__ import annotations

import json
import os
import runpy
import shutil
import sys
import tempfile
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace


def _need(condition, reason):
    if not condition:
        raise ValueError("unverified mixed transfer: " + reason)


def _environment(panel, pair):
    from ironmule import ttft_policy
    from ironmule._experience_store import encode, sha
    from lab.portable_gpu import cuda_dream
    from lab.portable_gpu import profile_trial as t

    env = {k: v for k, v in cuda_dream.ENV.items() if k.startswith("IRONMULE_")}
    env.update(
        IRONMULE_GGML_THREADS="6",
        IRONMULE_TRIAL_GROUP_PREFILL="1",
        IRONMULE_PROFILE_FRONT=ttft_policy.MIXED_DECODE,
        IRONMULE_PROFILE_PREFIX=t.PREFIX,
        IRONMULE_PROFILE_SHORT=t.SHORT_WAVE,
        IRONMULE_PROFILE_BEFORE=t.BEFORE,
        IRONMULE_PROFILE_PAIR=pair,
        IRONMULE_PROFILE_MMQ=panel,
    )
    return env, sha(encode(env))


def _base(hardware, receipts, sources):
    """Derive the complete protocol independently of any transferred HTTP trial."""
    from ironmule import (
        arrival_policy,
        layout_policy,
        mixed_policy,
        ttft_feedback,
        ttft_policy,
        wave_policy,
    )
    from lab.portable_gpu import (
        cuda_dream,
        generation_build,
        generation_history,
        generation_recovery,
        mmvq_check,
        paired_35b,
        paired_watch,
        profile_front,
    )

    _, environment = _environment(
        receipts["profile_mmq"]["panel"], receipts["profile_pair"]["panel"]
    )
    runtime = dict(
        **sources,
        **receipts,
        settings=cuda_dream.ENV,
        python="3.11.11",
        environment_sha256=environment,
        group_equal_prompts=True,
        prefill_pair_limit=2,
        ttft_feedback=ttft_feedback.VERSION,
        panel_feedback=ttft_feedback.PANELS,
        mixed_policy=ttft_policy.MIXED,
        mixed_lead=mixed_policy.DEEP,
        wave_policy=wave_policy.VERSION,
        arrival_policy=arrival_policy.DRAIN,
        continuation=ttft_policy.CONTINUATION,
        layout_feedback=layout_policy.FEEDBACK,
        training=generation_history.TRAINING,
        build_cache=generation_build.CACHE_VERSION,
        mmvq_oracle=mmvq_check.VERSION,
        trial_proof=generation_recovery.VERSION,
        mixed_decode=profile_front.nomination(),
    )
    return {
        "hardware": hardware,
        "runtime": runtime,
        "model": paired_watch.MODEL,
        "gguf_sha256": paired_watch.MODEL_SHA256,
        "workloads": [paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS],
    }


def _match(scope, base):
    from ironmule._experience_store import encode

    actual = {
        k: v
        for k, v in scope.items()
        if k not in ("binary", "shape", "generated_sha256", "strategy")
    }
    _need(
        encode(actual) == encode(base), "different release, panels, device or workload"
    )


def _dispatch(archive, origin, passed):
    """Keep the original external checks even when the independent Watcher passed."""
    from ironmule import moe_codegen, ttft_policy
    from ironmule._experience_store import encode
    from lab.portable_gpu import (
        paired_watch,
        profile_front,
        profile_scalar,
    )
    from lab.portable_gpu import (
        profile_trial as t,
    )
    from lab.portable_gpu import (
        profile_watch as watch,
    )

    plan = archive["scope"]["strategy"]
    screen = archive["screen"]
    _need(
        screen["protocol"] == ttft_policy.POOLED
        and screen["paired_prefix"] == t.PREFIX
        and screen["before_send"] == t.BEFORE
        and screen["short_wave"] == t.SHORT_WAVE
        and encode(archive["confirmation"]["prefix_dispatch"])
        == encode({"steps": 1, "j8": 78, "j16": 0}),
        "direct prefix confirmation",
    )
    profile_front.check_receipt(archive, origin)
    scalar = profile_scalar.audit(archive)
    _need(
        len(scalar) == (2 if moe_codegen.scalar_plan(plan) else 0), "scalar execution"
    )
    mixed, paired, inactive = watch.inspect(archive)
    short = watch.short_deltas(archive)
    _need(
        len(short) == len(mixed) == len(paired) == 2
        and all(len(row) == 2 for row in short + mixed)
        and all(len(row) == 14 for row in paired)
        and bool(watch.regroup_deltas(archive)) == ttft_policy.profile_regroup(plan),
        "mixed execution",
    )
    if passed:
        _need(
            not inactive
            and all(r[-1] == 1 for r in short)
            and all(min(row) > 0 for row in mixed)
            and all(sum(row) > 0 for row in paired),
            "inactive winner",
        )
    fields = (watch.PREFIX_FIELD, watch.SHORT_FIELD, watch.FIELD, watch.PAIR_FIELD)
    observed = []
    for period, order in zip(archive["rounds"], paired_watch.ORDERS, strict=True):
        _need(tuple(arm["name"] for arm in period["arms"]) == order, "control order")
        for arm in period["arms"]:
            first, tail = arm["result"]["quality_waves"]
            _need(
                [r["prompt_tokens"] for r in tail["requests"]] == [55, 26], "final pair"
            )
            before, after = [item["worker"]["prefill"] for item in (first, tail)]
            if arm["name"] != "B":
                _need(
                    all(set(fields).isdisjoint(sample) for sample in (before, after)),
                    "control contamination",
                )
                continue
            _need(
                all(
                    type(sample[k]) is int and sample[k] >= 0
                    for sample in (before, after)
                    for k in fields
                ),
                "prefix counters",
            )
            delta = [after[k] - before[k] for k in fields]
            _need(
                before[fields[0]] == 0
                and (delta == [1, 1, 78, 0] or not passed and delta[0] == 0),
                "unconfirmed 55/26 execution",
            )
            counts, capacity = watch.before_counts(arm)
            _need(
                len(counts) == 16
                and len(capacity) == 14
                and (
                    not passed
                    or counts[-2] > 0
                    and any(capacity[i] for i in (2, 3, 4, 5, 8, 9, 10, 11))
                ),
                "pre-send execution",
            )
            observed.append(delta)
    return {"final_pair": observed, "scalar_by_column": scalar}


def _snapshot(folder):
    """Only the portable journal moves when another measured trial is appended."""
    from ironmule._experience_store import sha
    from lab.portable_gpu import generation_bundle

    return {
        f"{folder.name}/{p.name}": sha(generation_bundle._read(p))
        for p in folder.iterdir()
        if p.name != "experience.zip"
    }


def _extension(report, previous, prior, snapshots):
    from ironmule._experience_store import encode

    trials = report["trials"]
    _need(
        len(trials) == len(snapshots) == len(previous) + 1
        and encode(trials[:-1]) == encode(previous)
        and prior == snapshots[:-1]
        and report["answers"] == 636 * len(trials)
        and report["import_authorized"] is False,
        "altered or noncontiguous history",
    )
    first = trials[0]
    _need(
        first["parent"] is None
        and "strategy" not in first
        and first["shape"] == [256, 64]
        and first["status"] in ("passed", "veto"),
        "unqualified first trial",
    )
    if previous:
        _need(
            first["status"] == "passed"
            and all(row["status"] == "veto" for row in previous[1:]),
            "trial after stop",
        )
    depth = sum(row["status"] == "passed" for row in trials)
    active = next(
        (row["event"] for row in reversed(trials) if row["status"] == "passed"), None
    )
    _need(
        report["promotions"] == depth and report["reported_winner"] == active,
        "reported winner",
    )


def _chain(bundles, base, expected_advice):
    from ironmule import ttft_policy
    from ironmule._experience_store import encode
    from lab.portable_gpu import generation_bundle as bundle
    from lab.portable_gpu import profile_front

    prior, previous, plans, records = [], [], set(), []
    champion = origin = None
    for name, digest in bundles:
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "checked"
            report = bundle.unpack(Path(name), root, digest)
            folders = bundle._folders(root)
            snapshots = [_snapshot(f) for f in folders]
            _extension(report, previous, prior, snapshots)
            step = report["trials"][-1]
            passed = step["status"] == "passed"
            folder = folders[-1]
            archive = bundle._json(folder / "archive.json")
            scope = archive["scope"]
            _match(scope, base)
            row = {
                "bundle": digest,
                "event": step["event"],
                "status": step["status"],
                "answers": step["answers"],
                "output": step["output"],
            }
            if not previous:
                advice = bundle._json(folder / "model.json")["advice"]
                _need(
                    encode(advice) == encode(expected_advice)
                    and archive["champion"] is None
                    and "strategy" not in scope,
                    "G1 seed",
                )
                champion, origin = scope, archive["origin_binary"]
                profile_front.verify(archive, origin)
            else:
                plan = scope["strategy"]
                key = ttft_policy._key(plan)
                _need(
                    key not in plans
                    and step["parent"] == previous[0]["event"]
                    and step["shape"] == previous[0]["shape"]
                    and step["status"] in ("passed", "veto")
                    and encode(archive["champion"]) == encode(champion)
                    and all(
                        plan[k] == 0 for k in ("tile", "triple", "gather", "ordered")
                    )
                    and plan["burst"] == 1
                    and "layout" not in plan,
                    "ineligible successor",
                )
                plans.add(key)
                row.update(strategy=plan, dispatch=_dispatch(archive, origin, passed))
            status = bundle._json(root / "status.json")
            _need(
                status["active"] == report["reported_winner"]
                and status["generation"] == report["promotions"]
                and status["revision"] == len(folders),
                "status",
            )
            if len(records) + 1 < len(bundles):
                _need(status["progress"]["blocked"] is False, "paused search")
            records.append(row)
            previous, prior = report["trials"], snapshots
    return records


def _control(root, tmp, kind, transfer, copy):
    import zipfile

    from ironmule._experience_store import sha
    from lab.portable_gpu import generation_bundle, paired_watch

    name, digest, hosts = transfer
    archive = tmp / kind / "panel.zip"
    data = generation_bundle._read(
        Path(name), 32 << 20 if kind == "screening" else 20 << 20
    )
    _need(sha(data) == digest, "changed isolated transfer")
    copy(root, Path(hosts), kind, archive.parent)
    archive.write_bytes(data)
    with zipfile.ZipFile(archive) as z:
        _need(z.getinfo("receipt.json").file_size <= 1 << 20, "receipt limit")
        receipt = json.loads(
            z.read("receipt.json"), object_pairs_hook=paired_watch._unique_pairs
        )
    return receipt["hardware"]


def _run(inputs, root, tmp, copy, advice):
    from lab.portable_gpu import profile_trial as t

    panel = inputs["panel"]
    pair = inputs["pair"]
    t.prefix_sources()
    card = _control(root, tmp, "screening", panel, copy)
    _need(
        set(card) == {"device_sha256", "gpu", "cc", "vram_mib", "driver", "cpu"}
        and card["device_sha256"] == inputs["device"]
        and card["gpu"] == "NVIDIA RTX A6000"
        and card["cc"] == "8.6"
        and type(card["vram_mib"]) is int
        and card["vram_mib"] > 44000
        and all(type(card[k]) is str and card[k] for k in ("cpu", "driver")),
        "changed device",
    )
    report = {
        "sources": inputs["sources"],
        "device": inputs["device"],
        "panel": panel[1],
        "pair": None,
        "transfers": [],
        "launch_authorized": False,
        "serving_authorized": False,
        "import_authorized": False,
    }
    try:
        _need(t._regrade(tmp / "screening", panel[1], True) == card, "J8 device")
    except ValueError as exc:
        if (
            str(exc) != "profile nominee did not win locally"
            or pair
            or inputs["bundles"]
        ):
            raise
        return dict(report, result="j8_veto")
    if not pair:
        return dict(report, result="awaiting_j16")
    _need(card == _control(root, tmp, "pair", pair, copy), "different J16 hardware")
    report["pair"] = pair[1]
    os.environ.update(_environment(panel[1], pair[1])[0])
    base = {"hardware": dict(card, arch="x86_64"), "runtime": {}}
    try:
        t.bind(SimpleNamespace(state=tmp / "study", action="status"), base, panel[1])
    except ValueError as exc:
        if str(exc) != "paired MMQ candidate did not win locally" or inputs["bundles"]:
            raise
        return dict(report, result="j16_veto")
    expected = _base(base["hardware"], base["runtime"], inputs["sources"])
    records = _chain(inputs["bundles"], expected, advice)
    return dict(
        report, result="http_replayed" if records else "awaiting_g1", transfers=records
    )


def _watcher(im, tmp):
    """The observer starts another interpreter with a filtered environment.

    Its normal bytecode cache must stay outside the sealed transfer. Verify
    resolution in that interpreter before relying on any verdict.
    """
    from lab.portable_gpu import reduction_build

    observer = tmp / "observer"
    shutil.copytree(im, observer)
    os.environ["PYTHONPATH"] = str(observer)
    script = """from pathlib import Path
from lab.portable_gpu import paired_watch
import sys
root = Path.cwd()
local = [m for name, m in sys.modules.items()
         if name.split('.')[0] in ('lab','friday_evidence','ironmule') or name.startswith('ironmule_')]
for module in local:
    paths = ([module.__file__] if getattr(module, '__file__', None) else []) + list(getattr(module, '__path__', []))
    if not paths or any(not Path(p).resolve(strict=True).is_relative_to(root) for p in paths):
        raise SystemExit(1)
print(Path(paired_watch.__file__).resolve().relative_to(root))"""
    with chdir(observer):
        origin = reduction_build.controlled([sys.executable, "-c", script], timeout=15)
        _need(origin.strip() == b"lab/portable_gpu/paired_watch.py", "observer source")
    return observer


def main():
    _need(
        sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode,
        "isolation",
    )
    helper = runpy.run_path(sys.argv[2])
    root = Path.cwd()
    im = (root / "im").resolve(strict=True)
    lib = Path(sys.argv[1]).resolve(strict=True)
    _need(lib.name in ("site-packages", "dist-packages"), "dependency path")
    sys.path[:] = [str(im), *sys.path, str(lib)]
    sys.meta_path.insert(0, helper["_Local"](im))
    from lab.portable_gpu import generation_history

    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        with chdir(_watcher(im, tmp)):
            advice = generation_history.advise(root / "seed.json")
            result = _run(json.load(sys.stdin), root, tmp, helper["_inputs"], advice)
            result["seed_sha256"] = advice["archive_sha256"]
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
