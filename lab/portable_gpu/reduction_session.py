"""Private trial admission. Only a local, replayable decision can enable a worker."""
from __future__ import annotations

import hmac
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from ironmule import reduce_codegen
from ironmule._experience_store import encode, key_bytes, locked, sha

from . import paired_35b, paired_watch, trial_worker
from .reduction_build import controlled

DECISION = "cuda.reduction.decision"
REVOKE = "cuda.reduction.rollback"


def watch(archive):
    """The observer has no controller or memory handle and gets no proposed score."""
    out = controlled([sys.executable, "-m", paired_watch.__name__], data=encode(archive), timeout=45)
    result = json.loads(out)
    if type(result.get("passed")) is not bool or result.get("status") not in {"passed", "veto", "invalid"}:
        raise ValueError("unrecognized watcher response")
    if result["passed"] and (result["status"] != "passed" or result["scope"] != archive["scope"]
                             or result["reasons"] or not result["records"]):
        raise ValueError("inconsistent watcher response")
    return result


def _withdrawal(scope, key):
    return "withdrawn-" + sha(encode([scope, key])) + ".seal"


def withdrawn(memory, scope, key):
    # A damaged or unreadable local withdrawal is still a veto. The marker
    # can only remove permission and is independent of database restoration.
    try:
        (memory.root / _withdrawal(scope, key)).lstat()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return True


def _seal(memory, scope, key, *, write=False, revoke=None):
    # This pointer intentionally stays out of portable archives and backups.
    # Restoring a pre-rollback database cannot resurrect a revoked candidate.
    path = memory.root / ("reduction-" + sha(encode(scope)) + ".seal")
    if revoke is not None:
        path = memory.root / _withdrawal(scope, revoke)
    with locked(memory.root) as directory:
        tag = hmac.digest(key_bytes(memory.root), encode([scope, key]), "sha256")
        if not write:
            return not path.is_symlink() and hmac.compare_digest(path.read_bytes(), tag)
        with tempfile.TemporaryDirectory(dir=memory.root) as folder:
            temp = Path(folder) / "seal"
            with temp.open("xb") as out:
                os.fchmod(out.fileno(), 0o600)
                out.write(tag)
                out.flush()
                os.fsync(out.fileno())
            os.replace(temp, path)
            os.fsync(directory)


def decide(memory, archive, *, source, oracle, proposal, seconds):
    scope = archive["scope"]
    if (sha(source) != scope["generated_sha256"]
            or source != reduce_codegen.generate([scope["shape"]], default=scope["shape"])
            or oracle != {"matched": 40, "fallback_batches": 3}):
        raise ValueError("unverified reduction")
    if not any(r["id"] == proposal and not r["imported"] and r["payload"]["shape"] == scope["shape"]
               and all(scope.get(k) == v for k, v in r["scope"].items())
               for r in memory.entries(kind="cuda.reduction.proposal")):
        raise ValueError("unbound or foreign proposal")
    verdict = watch(archive)
    outcome = {"shape": scope["shape"], "passed": verdict["passed"], "seconds": seconds,
               "status": verdict["status"], "oracle": oracle, "verdict_sha256": sha(encode(verdict))}
    if verdict["passed"]:
        ratios = [r["performance"]["aggregate"]["output_tps"] for r in verdict["rounds"]]
        outcome["log_ratio"] = max(math.log(r["stronger_control"] / r["candidate"]) for r in ratios)
    key = memory.append(DECISION, scope, outcome, dependencies=[proposal],
                        artifacts={"trial.json": encode(archive), "reduction.cu": source})
    _seal(memory, scope, key if verdict["passed"] else None, write=True)
    return key, verdict


def selected(memory, scope):
    """Fail closed on restart, imports, partial writes, mismatched source, or stale evidence."""
    try:
        memory.verify()
        rows = [r for r in memory.entries(scope=scope)
                if not r["imported"] and r["kind"] in (DECISION, REVOKE)]
        if not rows or rows[-1]["kind"] == REVOKE:
            return None
        row = rows[-1]
        decision = row["payload"]
        if (withdrawn(memory, scope, row["id"])
                or decision["passed"] is not True or decision["status"] != "passed"
                or decision["oracle"] != {"matched": 40, "fallback_batches": 3}
                or decision["shape"] != scope["shape"]):
            return None
        source = memory.read_artifact(row["id"], "reduction.cu")
        if (sha(source) != scope["generated_sha256"]
                or source != reduce_codegen.generate([scope["shape"]], default=scope["shape"])):
            return None
        archive = json.loads(memory.read_artifact(row["id"], "trial.json"))
        if archive["scope"] != scope:
            return None
        verdict = watch(archive)
        if (verdict["passed"] and sha(encode(verdict)) == decision["verdict_sha256"]
                and _seal(memory, scope, row["id"])):
            return row["id"]
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError):
        return None
    return None


def rollback(memory, scope, key, reason):
    _seal(memory, scope, None, write=True, revoke=key)
    _seal(memory, scope, None, write=True)
    memory.append(REVOKE, scope, {"reason": reason, "at_ns": time.time_ns()}, dependencies=[key])


def warmup_tasks(width, seed=23):
    if type(width) is not int or not 1 <= width <= max(paired_35b.WIDTHS):
        raise ValueError("invalid warmup width")
    return next(wave[:width] for wave in paired_35b._workload(seed)[0] if len(wave) >= width)


def warmup(url, deadline, width=1, *, seed=23):
    return untimed(url, deadline, warmup_tasks(width, seed))


def prefix_pairs():
    """The two independent mixed tails in the pinned qualification workload."""
    pairs = [paired_35b._workload(seed)[1][-1] for seed in paired_35b.SEEDS]
    if len(pairs) != 2 or any(len(pair) != 2 for pair in pairs):
        raise ValueError("unexpected mixed startup workload")
    return pairs


def untimed(url, deadline, tasks):
    # The returned evidence is only for startup checks. Exclude it from timings.
    from concurrent.futures import ThreadPoolExecutor
    from urllib.parse import urlsplit
    from urllib.request import urlopen

    width = len(tasks)
    with urlopen(url + "/v1/models", timeout=10) as response:
        model = json.load(response)["data"][0]["id"]
    address = urlsplit(url)
    with ThreadPoolExecutor(width) as pool:
        row = paired_35b._wave(pool, (address.hostname, address.port), model, tasks, 60, deadline)
    if len(row["requests"]) != width or not all(r["correct"] for r in row["requests"]):
        raise ValueError("worker failed untimed correctness check")
    return row


@contextmanager
def serving(memory, scope, model, root, *, identity, timeout=600):
    """Activate only in an owned process. A failed canary reopens the reference once."""
    from contextlib import ExitStack

    key = selected(memory, scope) if scope == identity() else None
    with ExitStack() as stack:
        if key:
            try:
                url = stack.enter_context(trial_worker.worker(model, root, candidate=True, timeout=timeout))
                before = trial_worker.snapshot(url)
                width = 2 if scope["runtime"].get("group_equal_prompts") else 1
                warmup(url, time.monotonic() + 90, width)
                after = trial_worker.snapshot(url)
                paired_watch.check_worker(before, scope, "B", 0)
                paired_watch.check_worker(after, scope, "B", width)
                if (scope != identity() or after["gguf_sha256"] != scope["gguf_sha256"]
                        or not after["argmax_on_device"] or after["compact"] <= before["compact"]
                        or after["fallback"] != before["fallback"]):
                    raise ValueError("canary dispatch mismatch")
            except Exception:
                stack.close()
                rollback(memory, scope, key, "startup_or_canary")
                key = None
        if key is None:
            url = stack.enter_context(trial_worker.worker(model, root, candidate=False, timeout=timeout))
        try:
            yield url, key
        except Exception:
            if key:
                rollback(memory, scope, key, "worker_failure")
            raise
