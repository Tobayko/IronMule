"""Diagnose a denied CPU trace. Allow one different, fully isolated library layout."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from ironmule._experience_store import encode

from . import dream_prefill_collect as study
from . import dream_prefill_search as search
from .dream_match import need

p, w = study.p, study.worker
obs = w.observe
PINS = {
    **study.PINS,
    "abort.log": "bd6e3cbc8cb0b6f4a8e479ed9d275b0d5cdff7b7bca64df4a7f4a42d99c133d6",
    "plan.json": "8df2cbf1506f5f2182c64fe5f93e0638d18d98afecad6bbb61800933bc26d0a2",
    "stock.json": "3412acaa9b3d467d1711d4d6200ae2b9825469bed5e2534efc5937802c596260",
    "maps.log": "27c24ef864aa75e76ef6a36f282d05d14b1bf5f84c50eacf95dfd89c2f56285b",
    "isolated.log": "de7c747c367103f6f244658e496d8c3db8a02e7f6bcedbc5eb22303a90fc1eea",
    "repair.md": "2f1556301842552417d604e0d0a3f97f03dff8adefb41a91c4016b3d99804345",
    **search.PINS,
}
EXPECTED = {**w.trace.LIBS, "libggml-cpu": obs.READER}


def maps(data):
    stages = {}
    current = None
    for line in data.decode().splitlines():
        if line in ("binding", "loaded", "closed"):
            current = line
            need(line not in stages, "repeated stage")
            stages[current] = []
        else:
            name, digest = line.split()
            stages[current].append([name.partition(".so")[0], digest])
    need(list(stages) == ["binding", "loaded", "closed"], "missing checkpoint")
    return [sorted(rows) for rows in stages.values()]


def diagnose(folder):
    files = {k: study.c.host.old.prior.artifact(folder / k, v) for k, v in PINS.items()}
    plan = study.plan()
    need(encode(plan) + b"\n" == files["plan.json"], "different control trial")
    search.audit.index(json.loads(files["stock.json"]), False)
    good = sorted([k, v] for k, v in EXPECTED.items())
    bad = sorted([*good, ["libggml-cpu", w.trace.LIBS["libggml-cpu"]]])
    need(
        maps(files["maps.log"]) == [good, bad, bad]
        and maps(files["isolated.log"]) == [good] * 3
        and b"private CPU reader ABI" in files["abort.log"],
        "unresolved mixed libraries",
    )
    veto = {
        "protocol": PINS,
        "reader_valid": False,
        "reason": "failed_final_abi_check",
        "reproduced_library_counts": [4, 5, 5],
        "isolated_counts": [4, 4, 4],
        "max_isolated_probes": 1,
        "discarded": True,
        "gpu": False,
        **p.plan.DENY,
    }
    fixed = {
        "scope": p.scope("prefill_isolation", "prefill_audit", "prefill_search"),
        "control_plan": PINS["plan.json"],
        "deny_original": True,
        "libraries": EXPECTED,
        "protocol": PINS,
        "reader_only": True,
        "max_processes": 1,
        "gpu": False,
        **p.plan.DENY,
    }
    return plan, veto, fixed, files


def record(db, folder, restore=False):
    first, veto, fixed, files = diagnose(folder)
    parent = study.parent(db)
    need(restore or p.plan.record(db, "prefill_claim"), "no diagnostic claim")
    claim = p.plan.save(db, "prefill_claim", first["scope"], first, [parent])
    refusal = p.plan.save(db, "prefill_veto", fixed["scope"], veto, [claim], files)
    return fixed, [refusal, claim, parent]


def check_folder(path):
    need(
        path.is_absolute()
        and not path.is_symlink()
        and ":" not in str(path)
        and {v.name for v in path.iterdir()}
        == {k + s for k in EXPECTED for s in (".so", ".so.1")},
        "unexpected library tree",
    )
    for k, d in EXPECTED.items():
        lib = path / (k + ".so.1")
        need(
            not lib.is_symlink()
            and (path / (k + ".so")).resolve() == lib
            and w.trace.data.digest(lib) == d,
            "altered CPU image",
        )


def collect(store, model, profile, root):
    with p.locked(store) as db:
        fixed, deps = record(db, root)
        need(not p.plan.record(db, "isolated_claim"), "already consumed")
        libs = root / "isolated"
        check_folder(libs)
        folder = store / "isolated"
        folder.mkdir(mode=0o700)
        study.c.save(folder / "loader.json", encode(fixed) + b"\n")
        p.claim(db, "isolated_claim", fixed["scope"], fixed, deps)
        env = {k: os.environ[k] for k in ("PATH", "TMPDIR", "IRONMULE_GGML_BINDINGS")}
        env.update(
            LD_LIBRARY_PATH=str(libs),
            LLAMA_CPP_LIB_PATH=str(libs),
            PYTHONPATH=str(p.ROOT.parent.parent),
            HOME=str(folder),
            CUDA_VISIBLE_DEVICES="-1",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            PYTHONNOUSERSITE="1",
            IRONMULE_GGML_GPU_LAYERS="0",
            IRONMULE_GGML_PACK="0",
            IRONMULE_PILOT="0",
            IRONMULE_W4="0",
            IRONMULE_KG="0",
            IRONMULE_GGML_REDUCTION_TRIAL="1",
        )
        result = subprocess.run(
            [sys.executable, "-B", "-m", __name__, str(model), str(profile)],
            cwd=folder,
            env=env,
            check=True,
            timeout=420,
            stdout=subprocess.PIPE,
        )
        need(0 < len(result.stdout) < 4 << 20, "unexpected record size")
        check_folder(libs)
        study.c.save(folder / "reader.json", result.stdout)


class Checked(obs.Reader):
    def start(self, length, width, mask):
        obs.verify_reader(w.trace.gg.bindings())
        super().start(length, width, mask)


if __name__ == "__main__":
    need(
        len(sys.argv) == 3
        and os.environ["LLAMA_CPP_LIB_PATH"] == os.environ["LD_LIBRARY_PATH"],
        "private worker",
    )
    check_folder(Path(os.environ["LLAMA_CPP_LIB_PATH"]))
    with patch.object(obs, "Reader", Checked):
        print(encode(w.run(Path(sys.argv[1]), Path(sys.argv[2]), True)).decode())
