"""Reproduce the live-Y service overlay independently of the two device panels.

The worker knows no provider credentials. Keep this archive separate from the
earlier panel inventory. The trusted receiver retains its own archive digest.
"""

from __future__ import annotations

import os
from pathlib import Path

from ironmule._experience_store import DIGEST, encode, sha

from . import profile_live_binding as binding
from . import profile_worker as worker

# Deliberately independent of the runtime's enumeration.
GENERATION = (
    "profile_live_service",
    "profile_live_probe",
    "profile_live_recheck",
    "profile_live_binding",
    "profile_live_native",
    "profile_y_native",
    "profile_live_y",
    "profile_live_routes",
    "profile_live_build",
    "profile_live_review",
    "profile_live_panel",
    "profile_live_pair",
    "profile_live_chain",
    "profile_live_bridge",
    "profile_y_binding",
    "profile_y_bridge",
    "profile_y_panel",
    "profile_y_copy",
    "profile_y_session",
    "profile_live_pair_build",
    "profile_feedback",
    "profile_routes",
)
INVENTORY = "live-service.sha256"
# The frozen template predates the cache, traffic feedback and performance
# model. Carry the reviewed dependency closure explicitly. An untracked
# file in a developer checkout must never silently become part of a worker.
DEPENDENCIES = (
    "im/ironmule/arrival_forecast.py",
    "im/ironmule/arrival_plan.py",
    "im/ironmule/critical_path.py",
    "im/ironmule/engine_deadlines.py",
    "im/ironmule/engine_evidence.py",
    "im/ironmule/expert_header.py",
    "im/ironmule/expert_profile.py",
    "im/ironmule/expert_race.py",
    "im/ironmule/expert_residency.py",
    "im/ironmule/expert_sector_layout.py",
    "im/ironmule/expert_study.py",
    "im/ironmule/expert_tiles.py",
    "im/ironmule/expert_transfer.py",
    "im/ironmule/ggml_cache.py",
    "im/ironmule/ggml_recurrent.py",
    "im/ironmule/matrix_layout.py",
    "im/ironmule/native_exposure.py",
    "im/ironmule/native_study.py",
    "im/ironmule/partition_probe.py",
    "im/ironmule/partition_reduction.py",
    "im/ironmule/performance_architecture.py",
    "im/ironmule/performance_audit.py",
    "im/ironmule/performance_balance.py",
    "im/ironmule/performance_fifo.py",
    "im/ironmule/performance_learning.py",
    "im/ironmule/performance_limits.py",
    "im/ironmule/performance_metrics.py",
    "im/ironmule/performance_paths.py",
    "im/ironmule/performance_plan.py",
    "im/ironmule/performance_work.py",
    "im/ironmule/resource_roofline.py",
    "im/ironmule/trial_ablation.py",
    "im/ironmule/trial_audit.py",
    "im/ironmule/trial_book.py",
    "im/ironmule/trial_coverage.py",
    "im/ironmule/trial_curve.py",
    "im/ironmule/trial_evidence.py",
    "im/ironmule/trial_factorial.py",
    "im/ironmule/trial_forecast.py",
    "im/ironmule/trial_history.py",
    "im/ironmule/trial_horizon.py",
    "im/ironmule/trial_policy.py",
    "im/ironmule/trial_portfolio.py",
    "im/ironmule/trial_random.py",
    "im/ironmule/trial_replay.py",
    "im/ironmule/trial_risk.py",
    "im/ironmule/trial_tree.py",
    "im/ironmule/trial_window.py",
    "im/ironmule/ttft_credit.py",
    "im/ironmule/w4_memory.py",
    "im/ironmule/warp_coefficient.py",
    "im/ironmule/warp_exchange.py",
    "im/ironmule/warp_replay.py",
    "im/ironmule_product/agent_review.py",
    "im/ironmule_product/ggml_install.py",
    "im/ironmule_product/learning_store.py",
    "im/ironmule_product/local_build.py",
    "im/ironmule_product/native_install.py",
    "im/ironmule_product/w4_startup.py",
    "im/ironmule_product/width_monitor.py",
    "im/lab/portable_gpu/dream_performance_generation.py",
    "im/lab/portable_gpu/dream_performance_input.py",
    "im/lab/portable_gpu/dream_performance_qwen.py",
    "im/lab/portable_gpu/late_pair_history.py",
    "im/lab/portable_gpu/odd_feedback.py",
    "im/lab/portable_gpu/packet_history.py",
    "im/lab/portable_gpu/performance_observation.py",
    "im/lab/portable_gpu/recovery_study.py",
)
STATIC = frozenset(("setup.sh", "stage.sh", "seed.json", "routes.json"))
_ANCHORS = b"""test -s /work/live-ticket.json
for key in IRONMULE_PROFILE_LIVE IRONMULE_PROFILE_LIVE_STUDY IRONMULE_PROFILE_LIVE_TIP; do
    [[ ${!key} =~ ^[0-9a-f]{64}$ ]] || exit 3
done
[[ "$(sha256sum /work/live-ticket.json | cut -d' ' -f1)" == "$IRONMULE_PROFILE_LIVE" ]] || exit 3
"""
require = worker._need


def _script(name, raw):
    source = worker._script(raw, setup=name == "setup.sh")
    anchor = b"umask 077\n"
    require(
        source.count(anchor) == 1 and source.count(b"inventory.txt") == 1,
        "launch template",
    )
    # Require the caller's three externally supplied values even before downloading.
    return source.replace(anchor, anchor + _ANCHORS).replace(
        b"inventory.txt", INVENTORY.encode()
    )


def assemble(base):
    """The frozen prior supplies only the script templates, model seed and CPU planner."""
    previous = worker._previous(base)
    current = worker._inputs(previous, None)
    files = {
        name: data
        for name, data in current.items()
        if name.startswith("im/") or name in STATIC
    }
    generated = binding.sources()
    for path in DEPENDENCIES:
        require(path not in files, "duplicate runtime dependency")
        files[path] = worker._read(worker.ROOT / path[3:])
    for module in GENERATION:
        name = module + ".py"
        files[worker.LAB + name] = (
            generated[name]
            if name in generated
            else worker._read(Path(__file__).with_name(name))
        )
    for name in ("setup.sh", "stage.sh"):
        files[name] = _script(name, files[name])
    files[INVENTORY] = worker._manifest(files)
    return files


def check(files, expected):
    """Only compare with a digest fixed by the caller before transfer."""
    require(
        type(expected) is str and DIGEST.fullmatch(expected) and type(files) is dict,
        "release pin",
    )
    require(
        all(
            type(n) is str
            and n.isascii()
            and all(c.isalnum() or c in "_./-" for c in n)
            and not Path(n).is_absolute()
            and ".." not in Path(n).parts
            and Path(n).as_posix() == n
            and type(value) is bytes
            and 0 < len(value) < worker.LIMIT
            for n, value in files.items()
        )
        and {n for n in files if not n.startswith("im/")} == {*STATIC, INVENTORY},
        "service members",
    )
    require(
        files[INVENTORY]
        == worker._manifest({n: v for n, v in files.items() if n != INVENTORY})
        and sha(worker._pack(files)) == expected,
        "live release changed",
    )
    for name, body in binding.sources().items():
        require(files.get(worker.LAB + name) == body, "live overlay mismatch")
    for path in DEPENDENCIES:
        require(files.get(path) == worker._read(worker.ROOT / path[3:]), "runtime dependency mismatch")
    for module in GENERATION:
        require(worker.LAB + module + ".py" in files, "missing live code")
    return sha(files[INVENTORY])


def stage(base, root, expected):
    """Stage only freshly regenerated trusted bytes in an empty local directory."""
    files = assemble(base)
    check(files, expected)
    root = Path(root).absolute()
    require(root == root.resolve(), "redirected staging root")
    root.mkdir(mode=0o700)
    for name, raw in files.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with dest.open("xb") as stream:
            os.fchmod(stream.fileno(), worker._mode(name))
            stream.write(raw)
    worker._verify_files(root, files)
    return files


def describe(base):
    from . import profile_contract

    files = assemble(base)
    digest = sha(worker._pack(files))
    return {
        "release": digest,
        "members": len(files),
        "inventory": check(files, digest),
        "sources": profile_contract.fingerprints(files, live_release=digest),
        "overlay": sha(encode({k: sha(v) for k, v in binding.sources().items()})),
        "serving_authorized": False,
        "g2": False,
    }
