"""Combine independent evidence into one bounded follow-up, with no promotion."""

import json
import re
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_delta_ablation as previous
from . import dream_match_cuda as cuda
from . import dream_match_gpu as gpu
from . import dream_match_host as host
from . import dream_match_study as study
from . import dream_match_transfer as transfer

p, need = study.p, study.need
PINS = {
    "cuda.json": "23449d66a88c6ba2c54c0dcfceb2806951afce71bbdb2f7e82209612b2df7740",
    "host.json": "9876d071c3501b4738e1c710d98e8f7b4f34baa8adc40e1621326c05bcbeb9a4",
    "compile.log": "32966e8daa651adbfa5f6cc79ac0ad4d00430ea7ce49e743ccc67d74280385b9",
}


def artifact(file, digest):
    need(
        file.is_file() and not file.is_symlink() and file.stat().st_size <= 1 << 20,
        "missing build artifact",
    )
    raw = file.read_bytes()
    need(sha(raw) == digest, "changed build artifact")
    return raw


def verify_build(root):
    files = {k: artifact(root / k, h) for k, h in PINS.items()}
    manifest = json.loads(files["cuda.json"])
    fixture = json.loads(files["host.json"])
    need(
        manifest["arch"] == "sm_86"
        and manifest["flags"] == list(cuda.FLAGS)
        and manifest["source"] == cuda.SOURCE
        and manifest["headers"] == cuda.HEADERS
        and manifest["vec"] == cuda.VEC
        and fixture["fixture"] == host.FIXTURE
        and sha(Path(host.__file__).with_suffix(".cpp").read_bytes()) == host.FIXTURE
        and not manifest["executed"]
        and not fixture["gpu"],
        "compile environment",
    )
    log = files["compile.log"].decode()
    registers = [int(n) for n in re.findall(r"Used (\d+) registers", log)]
    need(
        log.count("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads")
        == len(registers)
        == 4,
        "compiler coverage",
    )
    units = manifest["units"]
    for k in cuda.ARMS:
        u = units[k]
        source = artifact(root / "units" / (k + ".cu"), u["source"])
        blob = artifact(root / "units" / (k + ".cubin"), u["cubin"])
        code = cuda.device_text(blob)
        need(
            sha(code) == u["text"]
            and len(code) == u["bytes"]
            and (b"im_fold_impl(" in source) == (k in ("both", "reuse"))
            and (
                b"#pragma unroll 2\n    for (int kbx ="
                in source.split(b"void im_probe(")[1]
            )
            == (k in ("both", "unroll")),
            "incomplete ablation",
        )
    need(len({u["text"] for u in units.values()}) == 4, "duplicate device code")
    return {
        "pins": PINS,
        "units": units,
        "registers": dict(zip(cuda.ARMS, registers, strict=True)),
        "host_checks": fixture["checks"],
        "gpu_executed": False,
    }


def next_step(result, profile, search, compiled):
    families = result["decision"]["families"]
    mixed = families["invert"]
    loss = mixed["slots"][1]["later_than_both"]
    win = mixed["slots"][0]["earlier_than_both"]
    opposed = loss == win == mixed["cells"]
    aligned = gpu.nominate(profile)
    # The CPU intervention can falsify the simple policy on this CPU only.
    # The GPU target requires distinct device evidence of its own.
    proposal = None
    if (
        opposed
        and set(result["decision"]["retire"]) == {"split", "invert"}
        and aligned == "q4"
        and compiled["host_checks"] == 131072
        and not compiled["gpu_executed"]
        and not search["strict_advantage"]
    ):
        proposal = {
            "target": "q4_moe_dual_decode",
            "shape": [256, 8, 1, 32, 2, 1],
            "arms": list(cuda.ARMS),
            "max_studies": 1,
            "change_one_factor": "expert_overlap",
            "hold_fixed": [
                "activation",
                "weights",
                "shapes",
                "clock_policy",
                "ordered_inputs",
            ],
            "require": [
                "even_rows",
                "whole_k_blocks",
                "matched_routes",
                "device_correctness",
                "stock_repeat",
                "new_cost_clearance",
            ],
            "execute": False,
        }
    return {
        "scope": "offline_experiment_planning",
        "worker_tradeoff": opposed,
        "first_prediction_supported": mixed["first_beats_zero_both_seeds"],
        "finish_carry_rejected": mixed["finish_zero_beats_carry_both_seeds"],
        "cross_device_cause_proven": False,
        "gpu_target": aligned,
        "proposal": proposal,
        "search_advantage": search["strict_advantage"],
        **p.plan.DENY,
    }


def analyze(result, profile_path, root):
    profile = gpu.project(profile_path)
    compiled = verify_build(root)
    table, _ = previous.make_table(previous.read("shadow"))
    search = transfer.compare(table)
    lesson = next_step(result, profile, search, compiled)
    files = {
        "gpu.json": encode(profile) + b"\n",
        "build.json": encode(compiled) + b"\n",
        "transfer.json": encode(search) + b"\n",
    }
    return {**lesson, "pins": {k: sha(v) for k, v in files.items()}}, files


def remember(store, profile_path, root):
    with p.locked(store) as db:
        last = p.plan.record(db, "match_decision")
        ablation = previous.plan.record(db, "ablation")
        result = study.replay()
        need(
            last
            and last["payload"] == result["decision"]
            and ablation
            and previous.evaluate(previous.read("shadow")) == ablation["payload"],
            "missing linked evidence",
        )
        lesson, files = analyze(result, profile_path, root)
        code = p.scope(
            "match_lesson",
            "match_gpu",
            "match_cuda",
            "match_host",
            "match_transfer",
            "delta_search",
        )
        p.plan.save(
            db, "match_lesson", code, lesson, [last["id"], ablation["id"]], files
        )
    return lesson, files
