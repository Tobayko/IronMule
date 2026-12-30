"""One selective CPU experiment or replay. It can never update the service."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_native_audit as audit
from . import dream_selective as trial
from . import dream_selective_review as grade
from . import dream_selective_search as search

native = trial.native
need = trial.need
ROOT = native.ROOT


def programs(suffixes):
    names = ["lab/portable_gpu/dream_selective" + k + ".py" for k in suffixes]
    return {f: sha((ROOT / f).read_bytes()) for f in names}


def claim_scope():
    return {"sources": programs(("", "_worker")), "receipt": trial.PRIOR}


def _record(db, stage):
    rows = list(db.entries(kind="selective." + stage))
    need(
        len(rows) <= 1 and all(not row["imported"] for row in rows),
        "duplicate or imported stage",
    )
    return rows[0] if rows else None


def _measure(model, library, design, variant):
    """Use only the two expected local library sets with a clean environment."""
    bindings = Path(os.environ["IRONMULE_GGML_BINDINGS"]).resolve(strict=True)
    reference = Path(os.environ["LLAMA_CPP_LIB_PATH"]).resolve(strict=True)
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "plan.json"
        path.write_bytes(encode(design) + b"\n")
        results = {}
        for name, folder in (
            ("reference", reference),
            ("candidate", library.resolve(strict=True)),
        ):
            env = {
                "HOME": work,
                "TMPDIR": work,
                "PATH": os.defpath,
                "PYTHONPATH": str(ROOT),
                "PYTHONNOUSERSITE": "1",
                "IRONMULE_GGML_GPU_LAYERS": "0",
                "CUDA_VISIBLE_DEVICES": "-1",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "IRONMULE_GGML_THREADS": "2",
                "IRONMULE_GGML_REDUCTION_TRIAL": "1",
                "IRONMULE_GGML_PACK": "0",
                "IRONMULE_PILOT": "0",
                "IRONMULE_W4": "0",
                "IRONMULE_KG": "0",
                "IRONMULE_GGML_BINDINGS": str(bindings),
                "LLAMA_CPP_LIB_PATH": str(folder),
                "LD_LIBRARY_PATH": str(folder),
            }
            expected = {**native.build.LIBS}
            if name == "candidate":
                expected["ggml-cpu"] = variant
            for k, v in expected.items():
                need(
                    sha((folder / f"lib{k}.so.1").read_bytes()) == v
                    and sha((folder / f"lib{k}.so").read_bytes()) == v,
                    "native dependency",
                )
            cmd = [
                sys.executable,
                "-B",
                "-m",
                "lab.portable_gpu.dream_selective_worker",
                str(model),
                expected["ggml-cpu"],
                str(path),
                name,
            ]
            raw = subprocess.run(
                cmd,
                cwd=ROOT,
                env=env,
                timeout=650,
                stdin=subprocess.DEVNULL,
                check=True,
                stdout=subprocess.PIPE,
            ).stdout
            results[name] = json.loads(raw)
            need(encode(results[name]) + b"\n" == raw, "worker receipt")
        return results


def _read(receipt, pin):
    blob = native.generation_bundle._read(receipt, 1 << 20)
    need(sha(blob) == pin, "receipt digest")
    rows = json.loads(blob)
    need(
        encode(rows) + b"\n" == blob and set(rows) == {"reference", "candidate"},
        "canonical records",
    )
    return rows


def analyze(plan, observations, variant, tok):
    cells, totals = grade.grade_trials(
        plan, observations["reference"], observations["candidate"], variant, tok
    )
    report = grade.analyze(plan, cells, totals)
    comparison = search.compare(plan, cells)
    calibration = {}
    robust = {}
    for arm, result in report["arms"].items():
        calibration[arm] = {}
        robust[arm] = {}
        for k in grade.METRICS:
            strata = [result["forecast"][lead][k] for lead in trial.WIDTHS]
            active = [r for r in strata if r["estimate"] != 1]
            calibration[arm][k] = bool(
                active and all(r["mae"] < r["null_mae"] for r in active)
            )
            matched = [result["against_faster"][lead][k] for lead in trial.WIDTHS]
            robust[arm][k] = calibration[arm][k] and all(
                r["mae"] < r["null_mae"] for r in matched if r["estimate"] != 1
            )
    # Never retune a second treatment on this test set.
    vetoed = report["result"] == "reject"
    return {
        "report": report,
        "search": comparison,
        "lessons": {
            "useful_against_null": calibration,
            "lower_mae_both_denominators": robust,
            "status": "archive_rejection" if vetoed else "require_external_test",
            "same_sweep_allowed": False,
            "unseen_devices": 0,
            **trial.DENY,
        },
        **trial.DENY,
    }


def study(db, anchor, parent, proof, variant, tok, *, receipts=None, run=None):
    need(receipts is None or run is None, "conflicting modes")
    plan = trial.propose(parent, proof)
    scope = claim_scope()
    final_scope = {
        "claim": scope,
        "review": programs(("_review", "_search", "_study")),
        "variant": variant,
    }
    claim = _record(db, "claim")
    final = _record(db, "result")
    if claim is None:
        need(
            final is None and (receipts is not None or run is not None), "missing study"
        )
        db.append("selective.claim", scope, plan, dependencies=[anchor])
        claim = _record(db, "claim")
        if run is not None:
            receipts = run(plan)
    need(
        claim["dependencies"] == [anchor]
        and claim["scope"] == scope
        and not claim["artifacts"]
        and encode(claim["payload"]) == encode(plan),
        "changed precommitment",
    )
    if final:
        need(
            final["scope"] == final_scope
            and final["dependencies"] == [claim["id"]]
            and set(final["artifacts"]) == {"pairs.json"},
            "incomplete review",
        )
        raw = db.read_artifact(final["id"], "pairs.json")
        need(
            receipts is None or encode(receipts) + b"\n" == raw, "conflicting evidence"
        )
        receipts = json.loads(raw)
    need(receipts is not None, "spent attempt without receipts")
    raw = encode(receipts) + b"\n"
    result = analyze(plan, receipts, variant, tok)
    result["plan"] = plan
    result["receipts"] = sha(raw)
    need(
        claim_scope() == scope
        and final_scope["review"] == programs(("_review", "_search", "_study")),
        "source drift",
    )
    if final is None:
        db.append(
            "selective.result",
            final_scope,
            result,
            artifacts={"pairs.json": raw},
            dependencies=[claim["id"]],
        )
    need(encode(_record(db, "result")["payload"]) == encode(result), "changed result")
    db.verify()
    return result


def review(model, store, *, library=None, receipt=None, pin=None):
    need((receipt is None) == (pin is None) and not (receipt and library), "mode")
    proof = audit.audit(model, store)
    from ironmule.gguf_tokenizer import GgufTokenizer

    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        db.verify()
        (anchor,) = native._records(db, "attribution")
        need(encode(proof) == encode(anchor["payload"]), "anchor")
        parent = {"receipts": trial.PRIOR}
        for stage, key in (
            ("application", "report"),
            ("lessons", "lessons"),
            ("plan", "plan"),
        ):
            parent[key] = native._records(db, stage)[0]["payload"]
        for stage, key in (
            ("profile", "diagnosis"),
            ("screen", "screen"),
            ("forecast", "proposal"),
            ("validation", "selection"),
        ):
            parent[key] = native._records(db, stage)[0]["payload"]
        parent.update(trial.DENY)
        source = native.read(
            ROOT / "lab/portable_gpu/results/epyc-native-20261226.json", trial.PRIOR
        )
        variant = source["extension"]["binary"]
        raw = _read(receipt, pin) if receipt else None
        run = (
            (lambda plan: _measure(model.resolve(strict=True), library, plan, variant))
            if library
            else None
        )
        with closing(GgufTokenizer(str(model.resolve(strict=True)))) as tok:
            return study(
                db, anchor["id"], parent, proof, variant, tok, receipts=raw, run=run
            )
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--store", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-library", type=Path)
    mode.add_argument("--receipt", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    print(
        encode(
            review(
                args.model,
                args.store,
                library=args.run_library,
                receipt=args.receipt,
                pin=args.sha256,
            )
        ).decode()
    )


if __name__ == "__main__":
    main()
