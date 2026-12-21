"""Reconstruct separate per-load and per-metric records from immutable Dream trials."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ironmule import reduce_codegen
from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import paired_35b, paired_watch, reduction_session


def _group(scope):
    # The CUDA specialization may differ. Never mix devices, model revisions,
    # other native libraries, controller versions or workload definitions.
    binding = {k: v for k, v in scope.items() if k not in ("shape", "generated_sha256", "binary")}
    binding["binary"] = {k: v for k, v in scope["binary"].items() if k != "libggml-cuda.so"}
    return sha(encode(binding))


def _keep(records, load, metric, value, **details):
    row = records.setdefault(load, {})
    better = max if metric in paired_35b.HIGHER else min
    if metric not in row or better(value, row[metric]["value"]) != row[metric]["value"]:
        row[metric] = {"value": value, **details}


def report(memory):
    """Report each source separately. No return value of this function enables a worker."""
    memory.verify()
    entries = list(memory.entries())
    revoked = {key for row in entries if row["kind"] == reduction_session.REVOKE
               for key in row["dependencies"] if not row["imported"]}
    groups, excluded = {}, []
    for row in entries:
        if row["kind"] != reduction_session.DECISION:
            continue
        key, scope, outcome = row["id"], row["scope"], row["payload"]
        if "trial.json" not in row["artifacts"]:
            excluded.append({"decision": key, "reason": "incomplete"})
            continue
        archive = json.loads(memory.read_artifact(key, "trial.json"))
        verdict = paired_watch.judge(archive)
        if (scope != archive["scope"] or sha(encode(verdict)) != outcome["verdict_sha256"]
                or verdict["status"] != outcome["status"] or verdict["passed"] is not outcome["passed"]):
            raise ValueError("decision does not match replay")
        if verdict["status"] == "invalid":
            excluded.append({"decision": key, "reason": verdict["reasons"]})
            continue
        source = memory.read_artifact(key, "reduction.cu")
        if (scope["shape"] != outcome["shape"] or sha(source) != scope["generated_sha256"]
                or source != reduce_codegen.generate([scope["shape"]], default=scope["shape"])
                or outcome["oracle"] != {"matched": 40, "fallback_batches": 3}):
            raise ValueError("unverified reduction")
        identity = _group(scope)
        # Portable imports are diagnostic data, even if they contain an old pass.
        group = groups.setdefault(("import:" + row["origin"] if row["imported"] else "local") + "/" + identity,
                                  {"orders": {}, "decisions": []})
        removed = key in revoked or (not row["imported"] and reduction_session.withdrawn(memory, scope, key))
        status = "withdrawn" if removed else verdict["status"]
        group["decisions"].append({"decision": key, "shape": scope["shape"], "status": status})
        for period in verdict["rounds"]:
            by_order = group["orders"].setdefault(period["order"], {
                "seed": period["seed"], "controls": {}, "observed": {}, "passed": {}})
            for load, metrics in period["performance"].items():
                for metric, comparison in metrics.items():
                    for arm in ("A", "AA"):
                        _keep(by_order["controls"], load, metric, comparison[arm], decision=key, arm=arm)
                    for category in ("observed", "passed"):
                        if category == "passed" and (status != "passed" or row["imported"]):
                            continue
                        _keep(by_order[category], load, metric, comparison["candidate"],
                              decision=key, status=status, relative_gain=comparison["relative_gain"])
    return {"groups": groups, "excluded": excluded}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    if not (args.directory / "experience.sqlite3").is_file():
        parser.error("no journal at that location")
    print(json.dumps(report(Memory(args.directory)), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
