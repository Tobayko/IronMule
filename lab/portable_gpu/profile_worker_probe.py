"""Offline child of profile_worker. Import IronMule only from the verified private stage."""

from __future__ import annotations

import importlib.machinery
import json
import shutil
import sys
import tempfile
from contextlib import closing
from pathlib import Path


def _need(condition, reason):
    if not condition:
        raise ValueError(f"private worker probe failed ({reason})")


def _is_project(name):
    top = name.partition(".")[0]
    return top in {"lab", "friday_evidence", "ironmule"} or top.startswith("ironmule_")


class _Local:
    """Fail if an editable install or a third-party package could supply a missing module."""

    def __init__(self, root):
        self.root = root

    def find_spec(self, fullname, path=None, target=None):
        if not _is_project(fullname):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None:
            raise ModuleNotFoundError(fullname, name=fullname)
        sources = ([spec.origin] if spec.origin else []) + list(
            spec.submodule_search_locations or ()
        )
        _need(
            sources
            and all(
                Path(name).resolve(strict=True).is_relative_to(self.root)
                for name in sources
            ),
            "foreign module",
        )
        return spec


def inspect_worker(root):
    from ironmule import dream, reduce_codegen, ttft_policy
    from ironmule._experience_store import encode, sha
    from lab.portable_gpu import (
        generation_audit,
        managed_worker,
        mmvq_check,
        paired_watch,
        profile_front,
        profile_pair_panel,
        profile_repeat,
        profile_scalar,
        profile_trial,
        profile_watch,
        strategy_probe,
        verify_generations,
    )

    sources = profile_trial.prefix_sources()
    _need(
        len(sources) == 5
        and profile_repeat.CELLS == 198
        and profile_pair_panel.CELLS == 18,
        "isolated panels",
    )
    _need(
        profile_trial.PREFIX_HEADER == profile_watch.PREFIX_HEADER
        and profile_trial.PREFIX_BUILD == profile_watch.PREFIX_BUILD,
        "prefix identity",
    )
    _need(
        profile_trial.regression_rows() == {26}
        and profile_front.profile_overlap.advise()["candidate"] == "paired-prefix",
        "history",
    )
    _need(
        profile_trial.short_advice(profile_trial.SHORT_HISTORY.read_bytes())
        == profile_trial.SHORT_WAVE,
        "short profile",
    )
    _need(
        profile_trial.before_advice(
            profile_trial.TIMING.read_bytes(),
            profile_trial.WAKE_RESULT.read_bytes(),
            profile_trial.WAKE_WAVES.read_bytes(),
        )
        == profile_trial.BEFORE,
        "arrival profile",
    )
    _need(sha(mmvq_check.SOURCE.read_bytes()) == mmvq_check.PIN, "MMVQ oracle")
    _need(
        all(
            callable(f)
            for f in (
                generation_audit.audit,
                managed_worker.run,
                verify_generations.verify,
                strategy_probe.main,
                profile_scalar.audit,
            )
        ),
        "incomplete service",
    )
    advice = profile_front.nomination()
    _need(sha(encode(advice)) == ttft_policy.MIXED_DECODE_SHA, "changed nomination")
    seed = json.loads(
        (root / "seed.json").read_bytes(), object_pairs_hook=paired_watch._unique_pairs
    )
    scope = seed["scope"]
    shape = scope["shape"]
    _need(
        paired_watch.judge(seed)["passed"]
        and scope["runtime"]["group_equal_prompts"] is True
        and shape == [256, 64]
        and sha(reduce_codegen.generate([shape], default=shape))
        == scope["generated_sha256"],
        "seed",
    )
    # Synthetic Rust ABI round trip in memory only. Never write these observations to a journal.
    with closing(dream.Planner(dream.DEFAULT_CONFIG)) as model:
        model.fail(dream.ARMS[0], 1.0)
        state = model.checkpoint()
        with closing(dream.Planner(dream.DEFAULT_CONFIG, state)) as restored:
            _need(restored.checkpoint() == state, "planner restart")
    return {
        "planner_restart": "synthetic",
        "prefix_sources": len(sources),
        "j8_cells": profile_repeat.CELLS,
        "j16_cells": profile_pair_panel.CELLS,
        "advice": advice,
        "seed_shape": shape,
        "device_measurements": 0,
        "launch_authorized": False,
        "serving_authorized": False,
        "g2": False,
    }


def _inputs(root, hosts, kind, destination):
    """Use binaries and fixtures from the transfer. Import only pinned host arrays."""
    from ironmule._experience_store import sha
    from lab.portable_gpu import generation_bundle

    shutil.copytree(root / kind, destination)
    spec = json.loads((destination / "panel.json").read_bytes())
    for name, row in spec["fixtures"].items():
        body = generation_bundle._read(hosts / (name + ".host"), 16 << 20)
        _need(sha(body) == row["host"], "host array")
        (destination / (name + ".host")).write_bytes(body)


def _confirm_veto(root, proof, previous):
    """Replay the actual admission code in a temporary directory, never against live state."""
    import os
    from types import SimpleNamespace

    from lab.portable_gpu import profile_trial

    # This process has an isolated environment and exits immediately after replay.
    os.environ.update(
        IRONMULE_PROFILE_PREFIX=profile_trial.PREFIX,
        IRONMULE_PROFILE_SHORT=profile_trial.SHORT_WAVE,
        IRONMULE_PROFILE_BEFORE=profile_trial.BEFORE,
        IRONMULE_PROFILE_PAIR=previous,
        IRONMULE_PROFILE_MMQ=proof["receipt"],
    )
    args = SimpleNamespace(state=root / "study", action="status")
    base = {"hardware": dict(proof["hardware"], arch="x86_64"), "runtime": {}}
    try:
        profile_trial.bind(args, base, proof["receipt"])
    except ValueError as exc:
        _need(
            str(exc) == "profile nominee did not win locally" and not base["runtime"],
            "wrong veto",
        )
        return "blocked_by_j8"
    raise ValueError("the historical veto unexpectedly bound a worker")


def run():
    _need(
        sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode,
        "unisolated Python",
    )
    _need(not any(_is_project(k) for k in sys.modules), "preloaded project")
    root = Path.cwd()
    im = (root / "im").resolve(strict=True)
    lib = Path(sys.argv[1]).resolve(strict=True)
    _need(lib.name in ("site-packages", "dist-packages"), "dependency directory")
    sys.path[:] = [str(im), *sys.path, str(lib)]
    sys.meta_path.insert(0, _Local(im))
    report = inspect_worker(root)
    if len(sys.argv) > 2:
        from lab.portable_gpu import profile_front

        archives = list(map(Path, sys.argv[2:5]))
        result = profile_front.analyze(archives=archives)
        _need(
            result["archives"]
            and result["summary"]["proposal"] == report["advice"]["proposal"],
            "independent replay",
        )
        report["archives"] = result["archives"]
        report["summary"] = result["summary"]
    if len(sys.argv) > 5:
        from lab.portable_gpu import profile_pair_panel, profile_repeat, profile_trial

        # These are two different historical trials. Their receipts can never
        # qualify a current pair, even when one has a fully positive grid.
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            j8, j16 = Path(tmp) / "screening", Path(tmp) / "pair"
            _inputs(root, Path(sys.argv[6]), "screening", j8)
            _inputs(root, Path(sys.argv[8]), "pair", j16)
            proof = profile_repeat.verify(
                Path(sys.argv[5]),
                "e409c43a7287c903b577c9dd4d609ebb60244a50cc600eab63d11f33cdcb58f1",
                j8,
                spec_digest=profile_trial.PREFIX_BUILD,
            )
            previous = profile_trial.PREVIOUS_BEFORE[1]
            pair = profile_pair_panel.verify(
                Path(sys.argv[7]), previous, j16, spec_digest=profile_trial.PAIR_BUILD
            )
            paired = pair["summary"][profile_pair_panel.MODE]
            _need(
                paired["wins"] == 18 and not paired["losses"] and not paired["ties"],
                "historical pair",
            )
            report["replayed_j16"] = paired
            shutil.copyfile(sys.argv[5], j8 / "panel.zip")
            shutil.copyfile(sys.argv[7], j16 / "panel.zip")
            report["admission"] = _confirm_veto(Path(tmp), proof, previous)
            report["eligible_current_pair"] = False
        score = proof["summary"][profile_repeat.MODE]
        _need(
            profile_trial.nominate(proof, prefix=True) is None
            and (score["wins"], score["losses"]) == (194, 4),
            "historical veto",
        )
        report["replayed_j8"] = score
    report["local_imports"] = sum(_is_project(k) for k in sys.modules)
    print(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    run()
