"""Exercise the sealed live worker on CPU before considering a GPU reservation.

Use a separately recorded release digest. No user payloads, network access,
model downloads or device probes are needed for this preflight.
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


def _need(condition, reason):
    if not condition:
        raise ValueError(f"unverified live worker preflight ({reason})")


def inspect(base, expected):
    from . import profile_contract as contract
    from . import profile_live_receiver as receiver
    from . import profile_live_worker as worker
    from . import profile_worker as frozen

    here = Path(__file__).parent
    probes = [here / "profile_worker_probe.py", here / "profile_contract_probe.py"]
    _need([frozen._sha(frozen._read(p)) for p in probes] == [frozen.PROBE, receiver.PROBE], "probe source")
    with tempfile.TemporaryDirectory() as work:
        root = Path(work) / "trial"
        files = worker.stage(base, root, expected)
        sources = contract.fingerprints(files, live_release=expected)
        env = {"HOME": work, "PATH": os.defpath, "CUDA_VISIBLE_DEVICES": "-1",
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "LC_ALL": "C"}
        child = subprocess.run(
            [sys.executable, "-I", "-S", "-B", __file__, sysconfig.get_path("purelib"), *probes],
            cwd=root, env=env, timeout=150, stdout=subprocess.PIPE, check=True,
        )
        frozen._verify_files(root, files)
        result = json.loads(child.stdout)
        _need(result["learning"] == receiver.LEARNING
              and sorted(contract.LIVE_LEARNING) == result["learning_files"]
              and sorted(worker.GENERATION) == result["live_files"]
              and result["device_measurements"] == 0
              and result["g2"] is result["launch_authorized"] is result["serving_authorized"] is False,
              "observer disagreement")
        return {"release": expected, "sources": sources, "members": len(files), **result}


def _child():
    _need(sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode, "interpreter")
    root = Path.cwd()
    im = (root / "im").resolve(strict=True)
    lib = Path(sys.argv[1]).resolve(strict=True)
    _need(lib.name in ("site-packages", "dist-packages"), "dependencies")
    helper, observer = (runpy.run_path(p) for p in sys.argv[2:])
    _need(not any(helper["_is_project"](k) for k in sys.modules), "preloaded project")
    sys.path[:] = [str(im), *sys.path, str(lib)]
    sys.meta_path.insert(0, helper["_Local"](im))
    from ironmule import ggml_cache, ggml_recurrent, ttft_feedback
    from ironmule_product import (
        ggml_bridge,
        learning_store,
        native_install,
        w4_startup,
        width_monitor,
    )
    from lab.portable_gpu import generation_history, generations, profile_live_service

    runtime = (ggml_cache, ggml_recurrent, ggml_bridge, learning_store, native_install, w4_startup, width_monitor)
    _need(all(Path(m.__file__).is_relative_to(im) for m in runtime), "runtime import")
    live = profile_live_service.sources()
    learning = [*generations.performance.sources(), Path(ttft_feedback.__file__),
                Path(ttft_feedback.ttft_credit.__file__)]
    with tempfile.TemporaryDirectory() as work, chdir(observer["_watcher"](im, Path(work))):
        advice = generation_history.advise(root / "seed.json")
        _need(advice["shape"] == [256, 64], "seed replay")
    report = helper["inspect_worker"](root)
    return {
        "learning": {generations.performance.FIELD: generations.performance.VERSION,
                     "live_credit": ttft_feedback.LIVE_CREDIT},
        "learning_files": sorted(p.relative_to(root).as_posix() for p in learning),
        "live_files": sorted(p.stem for p in live),
        "planner_restart": report["planner_restart"], "prefix_sources": report["prefix_sources"],
        "device_measurements": report["device_measurements"], "g2": report["g2"],
        "launch_authorized": report["launch_authorized"], "serving_authorized": report["serving_authorized"],
    }


if __name__ == "__main__":
    if __package__:
        import argparse

        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("base", type=Path)
        parser.add_argument("release")
        args = parser.parse_args()
        print(json.dumps(inspect(args.base, args.release), sort_keys=True))
    else:
        print(json.dumps(_child(), sort_keys=True))
