"""Receive fresh live-Y panels and the contiguous HTTP history in a clean interpreter.

Pin the local service archive, supervisor ticket, study, checkpoint and
device out of band. Never derive the expected parent from G1. A historical
panel may only be replayed as a diagnostic with zero HTTP transfers.
"""

from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
import sysconfig
import tempfile
from contextlib import chdir
from pathlib import Path

PROBE = "d0cffe4d5f09afaaec36c733e31692bf4df061a4f03522a321852f5bd713b63f"
LEARNING = {"performance_model": "generation-performance/2", "live_credit": "paired-drift-v1"}
DENY = {
    "serving_authorized": False,
    "import_authorized": False,
    "launch_authorized": False,
}


def require(ok, label):
    if not ok:
        raise ValueError(f"unverified live transfer ({label})")


def review(
    template,
    payload,
    *,
    release,
    hardware,
    digest,
    study,
    tip,
    ticket,
    bundle,
    worker,
    panel_zip,
    pair_zip,
    libraries=None,
    bundles=(),
    screen_pins=(),
    historical=False,
):
    """Run on the independent receiver, never inside the serving process."""
    from ironmule._experience_store import DIGEST, encode, sha

    from . import generation_bundle, profile_contract, profile_live_worker
    from . import profile_worker as old

    require(
        type(historical) is bool
        and type(bundles) in (tuple, list)
        and len(bundles) <= 4
        and type(screen_pins) in (tuple, list)
        and len(screen_pins) == max(0, len(bundles) - 1)
        and (not historical or not bundles),
        "history scope",
    )
    ids = [
        release,
        digest,
        study,
        tip,
        hardware["device_sha256"],
        *(value for _, value in bundles),
        *screen_pins,
    ]
    require(
        all(type(x) is str and DIGEST.fullmatch(x) for x in ids)
        and len(ids) == len(set(ids)),
        "anchors",
    )
    raw = old._read(payload)
    require(sha(raw) == release, "service transfer")
    here = Path(__file__).parent
    probes = [here / "profile_worker_probe.py", here / "profile_contract_probe.py"]
    require(
        [sha(old._read(p)) for p in probes] == [old.PROBE, PROBE], "changed receiver"
    )
    paths = {
        k: profile_contract._path(v)
        for k, v in (
            ("ticket", ticket),
            ("bundle", bundle),
            ("worker", worker),
            ("panel_zip", panel_zip),
            ("pair_zip", pair_zip),
        )
    }
    require(
        sha(generation_bundle._read(Path(paths["ticket"]), 2048)) == digest, "ticket"
    )
    with tempfile.TemporaryDirectory() as work:
        root = Path(work) / "review"
        files = profile_live_worker.stage(template, root, release)
        require(old._pack(files) == raw, "different candidate")
        sources = profile_contract.fingerprints(files, live_release=release)
        inputs = dict(
            **paths,
            digest=digest,
            study=study,
            tip=tip,
            hardware=hardware,
            historical=historical,
            screen_pins=list(screen_pins),
            libraries=profile_contract._path(libraries) if libraries else None,
            bundles=[[profile_contract._path(p), pin] for p, pin in bundles],
            sources=sources,
        )
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-B",
                str(Path(__file__).resolve()),
                sysconfig.get_path("purelib"),
                *map(str, probes),
            ],
            cwd=root,
            env={
                "PATH": os.defpath,
                "HOME": work,
                "TMPDIR": work,
                "CUDA_VISIBLE_DEVICES": "-1",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "LC_ALL": "C",
            },
            input=encode(inputs),
            capture_output=True,
            timeout=240,
            check=False,
        )
        old._verify_files(root, files)
    require(result.returncode == 0, "offline receiver rejected")
    report = json.loads(result.stdout)
    require(
        report["sources"] == sources
        and report["ticket"] == digest
        and report["screen_pins"] == list(screen_pins)
        and report["historical"] is historical
        and all(report[k] is False for k in DENY)
        and [row["bundle"] for row in report["transfers"]]
        == [pin for _, pin in bundles],
        "review scope",
    )
    return report


def _screens(transfers, pins, ticket):
    """After full journal replay, compare against separately read build digests."""
    from io import BytesIO
    from zipfile import ZipFile

    from ironmule._experience_store import sha
    from lab.portable_gpu import generation_bundle as bundle
    from lab.portable_gpu import paired_watch, profile_live_service

    checked = []
    for index, ((name, digest), pin) in enumerate(
        zip(transfers[1:], pins, strict=True), start=1
    ):
        raw = bundle._read(Path(name), bundle._MAX_TOTAL + (1 << 20))
        require(sha(raw) == digest, "changed HTTP evidence")
        with ZipFile(BytesIO(raw)) as archive:
            folders = [
                n.split("/")[0]
                for n in archive.namelist()
                if n.endswith("/archive.json")
            ]
            require(
                len(folders) == index + 1 and all(n.isdigit() for n in folders),
                "screen history",
            )
            key = max(folders, key=int) + "/archive.json"
            require(
                archive.getinfo(key).file_size <= bundle._limit(key), "archive size"
            )
            trial = json.loads(
                archive.read(key), object_pairs_hook=paired_watch._unique_pairs
            )
        images = trial["screen"]["live_preflight"]["binary"]
        expected = profile_live_service.screen_pin(
            images, ticket, transfers[index - 1][1]
        )
        require(expected == pin, "unconfirmed screen build")
        checked.append(expected)
    return checked


def _run(data, receiver, root):
    from ironmule._experience_store import encode, sha
    from lab.portable_gpu import generation_bundle, generation_history
    from lab.portable_gpu import profile_live_service as service
    from lab.portable_gpu import profile_trial as t

    info = {key: data[key] for key in ("study", "tip", "hardware", "digest")}
    raw = generation_bundle._read(Path(data["ticket"]), 2048)
    options = {k: Path(data[k]) for k in ("bundle", "worker", "panel_zip", "pair_zip")}
    if data["libraries"]:
        options["libraries"] = Path(data["libraries"])
    service.sources()
    graded = service.recheck.recheck(raw, **info, **options)
    require(
        graded["comparisons"] == [198, 18]
        and graded["g2"] is graded["serving_authorized"] is False,
        "incomplete panels",
    )
    panels = (graded["j8"], graded["j16"])
    report = dict(
        **DENY,
        sources=data["sources"],
        ticket=data["digest"],
        historical=data["historical"],
        panels=list(panels),
        comparisons=graded["comparisons"],
        transfers=[],
        screen_pins=[],
    )
    if data["historical"]:
        require(
            set(panels) == service.CLOSED and not data["bundles"],
            "unexpected historical panel",
        )
        return dict(report, result="historical_only")
    anchors = {k: graded[k] for k in ("study", "tip", "ticket", "version")}
    card = data["hardware"]
    receipts = service.receipts(anchors, card, *panels)
    receipts.update(
        short_wave=t.SHORT_WAVE, before_send=t.BEFORE, paired_prefix=t.PREFIX,
        **LEARNING,
    )
    expected = receiver["_base"](card, receipts, data["sources"])
    env, _ = receiver["_environment"](*panels)
    env.update(
        dict(
            zip(
                service.KEYS,
                (graded["ticket"], graded["study"], graded["tip"]),
                strict=True,
            )
        )
    )
    expected["runtime"]["environment_sha256"] = sha(encode(env))
    os.environ.update(env)
    report["transfers"] = receiver["_chain"](
        data["bundles"], expected, generation_history.advise(root / "seed.json")
    )
    report["screen_pins"] = _screens(
        data["bundles"], data["screen_pins"], data["digest"]
    )
    return dict(
        report, result="http_replayed" if report["transfers"] else "awaiting_g1"
    )


def main():
    require(
        sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode,
        "child isolation",
    )
    root = Path.cwd()
    im = (root / "im").resolve(strict=True)
    lib = Path(sys.argv[1]).resolve(strict=True)
    require(lib.name in ("site-packages", "dist-packages"), "dependencies")
    helper, receiver = (runpy.run_path(p) for p in sys.argv[2:])
    sys.path[:] = [str(im), *sys.path, str(lib)]
    sys.meta_path.insert(0, helper["_Local"](im))
    with (
        tempfile.TemporaryDirectory() as work,
        chdir(receiver["_watcher"](im, Path(work))),
    ):
        print(
            json.dumps(
                _run(json.load(sys.stdin), receiver, root),
                sort_keys=True,
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
