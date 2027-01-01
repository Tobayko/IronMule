"""Offline receiver for the mixed 35B study. Use independently captured SHA-256 pins.

The worker cannot choose its protocol, predecessor, device, or accepted transfers.
A matching report is evidence for review only. It never authorizes provisioning or serving.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

from ironmule._experience_store import DIGEST, encode, sha

from . import profile_worker as worker

RELEASE = "ff515cba19a805032196ac57a66f815b0c6143619fb271d2ffb10da5f038d106"
BINDINGS = "c7b8198ab2967476058c8b87f56fcf9be7ac20aab04fa58cd4917f72d64353d1"
# Independent inventory of the two runtime digests. Never take either from G1.
CORE = [
    "cuda_dream",
    "paired_watch",
    "paired_35b",
    "trial_worker",
    "reduction_session",
    "reduction_build",
    "reduce_oracle",
]
GENERATION = [
    "champion_store",
    "generation_build",
    "generation_history",
    "generation_recovery",
    "watcher_learning",
    "strategy_probe",
    "strategy_search",
    "generations",
    "profile_panel",
    "profile_panel_worker",
    "profile_trial",
    "profile_binding",
    "profile_mmq",
    "profile_watch",
    "kernel_profile",
    "profile_fixed",
    "profile_tails",
    "profile_repeat",
    "profile_pair",
    "profile_pair_panel",
    "profile_overlap",
    "profile_front",
    "profile_scalar",
    "layout_lab",
    "layout_oracle",
    "route_fixture",
    "layout_check",
    "wave_watch",
    "short_oracle",
    "mmvq_oracle",
    "mmvq_check",
    "arrival_watch",
    "generation_bundle",
    "verify_generations",
    "transfer_advice",
    "managed_worker",
]


# The live service binds these sources independently in generations.binding.
# Keep the historical non-live panel fingerprint unchanged.
LIVE_LEARNING = (
    "im/ironmule/critical_path.py",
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
    "im/ironmule/trial_forecast.py",
    "im/ironmule/trial_history.py",
    "im/ironmule/ttft_credit.py",
    "im/ironmule/ttft_feedback.py",
    "im/ironmule_product/hardware_profile.py",
    "im/lab/portable_gpu/dream_performance_generation.py",
    "im/lab/portable_gpu/dream_performance_input.py",
    "im/lab/portable_gpu/dream_performance_qwen.py",
    "im/lab/portable_gpu/performance_observation.py",
)


def fingerprints(files, *, live_release=None):
    """Match the actual overlay, Rust library and generated study code by path."""
    additional = ()
    if live_release is None:
        worker._release(files)
    else:
        from . import profile_live_worker

        profile_live_worker.check(files, live_release)
        additional = profile_live_worker.GENERATION
    core = {
        name[3:]: sha(body)
        for name, body in files.items()
        if name.startswith(("im/ironmule/", "im/ironmule_product/"))
        and name.count("/") == 2
        and name.endswith(".py")
    }
    for name in (
        *[worker.LAB + k + ".py" for k in CORE],
        "im/ironmule_devices.py",
        "im/ironmule_cli.py",
        "im/ironmule/quality_reference.txt",
        worker.PLANNER,
    ):
        core[Path(name).name] = sha(files[name])
    generation = {}
    for name in (
        *[worker.LAB + k + ".py" for k in (*GENERATION, *additional)],
        worker.LAB + "mmq_oracle.cu",
        worker.LAB + "mmvq_oracle.cu",
        "im/ironmule/ttft_policy.py",
        "im/ironmule/moe_codegen.py",
        *(LIVE_LEARNING if live_release is not None else ()),
    ):
        worker._need(Path(name).name not in generation, "ambiguous generation source")
        generation[Path(name).name] = sha(files[name])
    return {
        "code_sha256": sha(encode(core)),
        "generation_code": sha(encode(generation)),
        "bindings_sha256": BINDINGS,
    }


def _path(name):
    path = Path(name).absolute()
    if path.resolve(strict=True) != path:
        raise ValueError("indirect evidence path")
    return str(path)


def request(device, panel, pair, bundles):
    """First pin a device, then one J8, one J16 and a contiguous series of transfers."""
    if not panel or len(bundles) > 4 or (bundles and not pair):
        raise ValueError("noncontiguous transfer")
    pins = set()

    def pin(value):
        if (
            type(value) is not str
            or not DIGEST.fullmatch(value)
            or value == "0" * 64
            or value in pins
        ):
            raise ValueError("absent or repeated external pin")
        pins.add(value)
        return value

    def control(row):
        if row is None:
            return None
        name, digest, hosts = row
        return [_path(name), pin(digest), _path(hosts)]

    return {
        "device": pin(device),
        "panel": control(panel),
        "pair": control(pair),
        "bundles": [[_path(name), pin(digest)] for name, digest in bundles],
    }


def review(template, payload, *, device, panel, pair=None, bundles=()):
    inputs = request(device, panel, pair, bundles)
    files = worker.assemble(template)
    raw = worker._read(payload)
    if sha(raw) != RELEASE:
        raise ValueError("unexpected worker package")
    inputs["sources"] = fingerprints(files)
    probe = Path(worker.__file__).with_name("profile_worker_probe.py")
    if sha(worker._read(probe)) != worker.PROBE:
        raise ValueError("unexpected worker probe")
    child = Path(__file__).with_name("profile_contract_probe.py")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work) / "transfer"
        worker._stage(raw, root, files)
        env = {
            "PATH": os.defpath,
            "HOME": work,
            "TMPDIR": work,
            "CUDA_VISIBLE_DEVICES": "-1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "LC_ALL": "C",
        }
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-B",
                str(child),
                sysconfig.get_path("purelib"),
                str(probe),
            ],
            cwd=root,
            env=env,
            input=encode(inputs),
            check=False,
            capture_output=True,
            timeout=180,
        )
        worker._verify_files(root, files)
    if result.returncode:
        # Never pass untrusted file content or child diagnostics through to a public report.
        raise ValueError("isolated mixed study replay rejected")
    report = json.loads(result.stdout)
    _check_result(report, inputs, sha(files["seed.json"]))
    return dict(worker=RELEASE, **report)


def _check_result(report, inputs, seed):
    expected = [entry[1] for entry in inputs["bundles"]]
    outcomes = (
        {"http_replayed"}
        if expected
        else {"j16_veto", "awaiting_g1"}
        if inputs["pair"]
        else {"j8_veto", "awaiting_j16"}
    )
    if (
        report["seed_sha256"] != seed
        or report["panel"] != inputs["panel"][1]
        or report["pair"] != (inputs["pair"][1] if inputs["pair"] else None)
        or report["result"] not in outcomes
        or [step["bundle"] for step in report["transfers"]] != expected
        or report["sources"] != inputs["sources"]
        or report["device"] != inputs["device"]
        or report["launch_authorized"] is not False
        or report["serving_authorized"] is not False
        or report["import_authorized"] is not False
    ):
        raise ValueError("unbound external review")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("payload", type=Path)
    parser.add_argument(
        "--device", required=True, help="independently probed device SHA-256"
    )
    for key in ("panel", "pair"):
        parser.add_argument(
            "--" + key,
            required=key == "panel",
            nargs=3,
            metavar=("ARCHIVE", "SHA256", "FIXTURES"),
        )
    parser.add_argument(
        "--bundle",
        action="append",
        nargs=2,
        metavar=("ZIP", "SHA256"),
        dest="bundles",
        default=[],
    )
    print(encode(review(**vars(parser.parse_args()))).decode())


if __name__ == "__main__":
    main()
