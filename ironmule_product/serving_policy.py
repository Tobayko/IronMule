"""Fit a serving cost model and replay request arrivals offline.

Dream considers group size, admission during decode and queue waits. Its
recommendations are advisory. A simulation cannot authorize a worker.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import stat
import statistics
import tempfile
import threading
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from . import state
from .errors import StateError

POLICY_FILE = "serving-policy.json"
LOG_FILE = "serving-log.jsonl"
WIDTHS = (1, 2, 4, 8)
GATHERS_MS = (0, 50, 150, 400)
ORDERS = ("fifo", "sjf")
SCHEDULE_SCHEMA = "ironmule.schedule_evidence.v1"


@dataclass(frozen=True)
class ServingPolicy:
    max_width: int = 32
    join: bool = False  # SERVE8 killed: joining cost 1B 14 % aggregate tok/s with 4 chats (SERVE8c)
    gather_ms: int = 0
    source: str = "default"
    order: str = "fifo"  # RL6: "sjf" starts the waiting request with the smallest output limit first

    def __post_init__(self) -> None:
        if not (type(self.max_width) is int and 1 <= self.max_width <= 32):
            raise ValueError("max_width must be an int in 1..32")
        if type(self.join) is not bool:
            raise ValueError("join must be a bool")
        if not (type(self.gather_ms) is int and 0 <= self.gather_ms <= 2000):
            raise ValueError("gather_ms must be an int in 0..2000")
        if self.order not in ORDERS:
            raise ValueError("order must be fifo or sjf")


@contextmanager
def _local_file(path: Path, flags: int):
    """Allow owner-written legacy logs in a private product root. Never follow a redirected file."""
    state._ensure_directory(path.parent)
    fd = os.open(path, flags | os.O_NONBLOCK | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1
                or stat.S_IMODE(info.st_mode) & ~0o644):
            raise StateError("unsafe serving state")
        # Older versions used the account umask. Narrow permissions only on an explicit write.
        if flags & os.O_RDWR and info.st_mode & 0o077:
            os.fchmod(fd, 0o600)
        yield fd
    finally:
        os.close(fd)


def load_policy(root: Path) -> ServingPolicy:
    """The stored policy, or the default (widest groups, no joining, no wait: SERVE4's queueing)
    if none is stored. A malformed file is ignored rather than trusted: scheduling falls back to it."""
    path = Path(root) / POLICY_FILE
    try:
        if not path.exists():
            return ServingPolicy()
        with _local_file(path, os.O_RDONLY) as fd:
            raw = os.pread(fd, state._MAX_JSON_BYTES + 1, 0)
        if len(raw) > state._MAX_JSON_BYTES:
            return ServingPolicy()
        data = json.loads(raw, object_pairs_hook=state._unique_object)
        if type(data["source"]) is not str:
            return ServingPolicy()
        return ServingPolicy(**{k: data[k] for k in ("max_width", "join", "gather_ms", "source")},
                             order=data.get("order", "fifo"))
    except (OSError, ValueError, KeyError, TypeError, RecursionError, StateError):
        return ServingPolicy()


def serving_policy(root: Path) -> ServingPolicy:
    """Apply stored operator policies, excluding legacy simulator recommendations."""
    policy = load_policy(root)
    return ServingPolicy() if policy.source == "dream" else policy


def stored_policy_exists(root: Path | None) -> bool:
    return root is not None and (Path(root) / POLICY_FILE).exists() and load_policy(root).source != "dream"


def qualified_schedule(binding: dict[str, Any], folder: Path | None = None) -> tuple[ServingPolicy, dict] | None:
    """RL6/LD1-V: a fixed schedule shipped with the hardware comparison that qualified it, for exactly the
    model, revision, GPU name, GPU count and engine it was measured on. Anything else, or a record whose digest,
    schema or verdict does not hold, gives None and the default schedule serves."""
    folder = Path(__file__).with_name("dispatch") if folder is None else Path(folder)
    for path in sorted(folder.glob("*/schedule.json")):
        try:
            record = json.loads(path.read_text())
            body = {k: v for k, v in record.items() if k != "sha256"}
            if (hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != record.get("sha256")
                    or body.get("schema") != SCHEDULE_SCHEMA or body.get("verdict") != "pass"):
                continue
            wanted = body.get("binding") or {}
            if any(wanted.get(key) != binding.get(key) for key in {"model_id", "revision", "gpu", "devices", *wanted}):
                continue
            policy = body["policy"]
            return (ServingPolicy(max_width=policy["max_width"], gather_ms=policy["gather_ms"],
                                  order=policy["order"], source=f"qualified:{body['experiment']}"), body)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def schedule_record(experiment: str, binding: dict[str, Any], policy: ServingPolicy, domain: list[str],
                    rival: str, gain: float, gain_ci95: list[float], noise: float) -> dict[str, Any]:
    """The record `qualified_schedule` accepts, from a passed comparison; the verdict is the bound's."""
    body = {"schema": SCHEDULE_SCHEMA, "experiment": experiment, "binding": binding,
            "policy": {"max_width": policy.max_width, "gather_ms": policy.gather_ms, "order": policy.order},
            "domain": list(domain), "rival": rival, "gain": gain, "gain_ci95": list(gain_ci95), "noise": noise,
            "verdict": "pass" if gain_ci95[0] > noise else "fail"}
    return {**body, "sha256": hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}


def save_policy(root: Path, policy: ServingPolicy, evidence: dict[str, Any] | None = None) -> Path:
    path = Path(root) / POLICY_FILE
    state._ensure_directory(path.parent)
    if os.path.lexists(path):
        try:
            with _local_file(path, os.O_RDWR):
                pass  # verify or upgrade the permissions of a private legacy file
        except OSError as exc:
            raise StateError("cannot open serving policy") from exc
    state._atomic_write(path, {**asdict(policy), "evidence": evidence or {}})
    return path


class ServingLog:
    """JSON lines, one per completed request; times in seconds on one monotonic clock. Capped at
    ``max_bytes`` (about 5000 requests at the default): keep recent complete rows on rotation."""

    def __init__(self, root: Path, max_bytes: int = 1 << 20, name: str = LOG_FILE):
        if Path(name).name != name or name in ("", ".", "..") or type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("a local log name and a positive byte limit are required")
        self.path = Path(root) / name
        self.max_bytes = max_bytes
        self._lock = threading.Lock()

    def append(self, record: dict[str, Any]) -> None:
        try:
            line = (json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode()
            if len(line) > self.max_bytes:
                return
            with self._lock, _local_file(self.path, os.O_RDWR | os.O_APPEND | os.O_CREAT) as fd:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                size = os.fstat(fd).st_size
                if size + len(line) <= self.max_bytes and (not size or os.pread(fd, 1, size - 1) == b"\n"):
                    os.write(fd, line)
                    return
                room = self.max_bytes - len(line)
                previous = self._tail(fd, size, room if size <= room else min(room, self.max_bytes // 2))
                temp_fd, temp = tempfile.mkstemp(dir=self.path.parent, prefix=f".{self.path.name}.")
                try:
                    with os.fdopen(temp_fd, "wb") as stream:
                        stream.write(previous)
                        stream.write(line)
                    os.replace(temp, self.path)
                finally:
                    Path(temp).unlink(missing_ok=True)
        except (OSError, StateError, TypeError, ValueError, RecursionError, OverflowError):
            pass  # logging never fails a request

    @staticmethod
    def _tail(fd: int, size: int, limit: int) -> bytes:
        # Include the preceding byte when clipping so a line exactly at the boundary survives.
        start = max(0, size - limit - 1)
        data = os.pread(fd, size - start, start)
        if size > limit:
            data = data.partition(b"\n")[2]
        return data[:data.rfind(b"\n") + 1]  # a torn final write is not a training example

    def read(self) -> list[dict[str, Any]]:
        try:
            if not self.path.exists():
                return []
            with self._lock, _local_file(self.path, os.O_RDONLY) as fd:
                lines = self._tail(fd, os.fstat(fd).st_size, self.max_bytes).splitlines()
        except (OSError, StateError):
            return []
        out = []
        for line in lines:
            try:
                record = json.loads(line, object_pairs_hook=state._unique_object)
            except (ValueError, RecursionError):
                continue
            if type(record) is not dict:
                continue
            times = [record.get(k) for k in ("arrive", "start", "first", "end")]
            if (not all(type(t) in (float, int) and 0 <= t < 2**63 and math.isfinite(t) for t in times)
                    or times != sorted(times)
                    or not all(type(record.get(k)) is int and 0 <= record[k] <= 2**31 - 1
                               for k in ("prompt_tokens", "new_tokens"))
                    or type(record.get("width")) is not int or not 1 <= record["width"] <= 32):
                continue
            out.append(record)
        return out


@dataclass(frozen=True)
class CostModel:
    """Seconds per prompt token of prefill, and seconds per decode round at each group width."""
    prefill_s_per_token: float
    round_s: dict[int, float]

    def step(self, width: int) -> float:
        known = sorted(self.round_s)
        if width in self.round_s:
            return self.round_s[width]
        below = [w for w in known if w < width]
        above = [w for w in known if w > width]
        if below and above:
            lo, hi = below[-1], above[0]
            return self.round_s[lo] + (self.round_s[hi] - self.round_s[lo]) * (width - lo) / (hi - lo)
        edge = below[-1] if below else above[0]
        return self.round_s[edge] * (width / edge if width > edge else 1.0)


def fit(records: Iterable[dict[str, Any]]) -> CostModel | None:
    """Prefill cost from requests that ran alone (first token minus start over prompt tokens),
    round cost per width from every request's decode (end minus first over its new tokens)."""
    records = list(records)
    alone = [(r["first"] - r["start"]) / r["prompt_tokens"] for r in records
             if r["width"] == 1 and r["prompt_tokens"] > 0 and r["first"] >= r["start"]]
    if not alone:
        alone = [(r["first"] - r["start"]) / r["prompt_tokens"] for r in records
                 if r["prompt_tokens"] > 0 and r["first"] >= r["start"]]
    rounds: dict[int, list[float]] = {}
    for r in records:
        if r["new_tokens"] > 1 and r["end"] > r["first"]:
            rounds.setdefault(int(r["width"]), []).append((r["end"] - r["first"]) / (r["new_tokens"] - 1))
    if not alone or not rounds:
        return None
    return CostModel(statistics.median(alone), {w: statistics.median(v) for w, v in rounds.items()})


def simulate(arrivals: list[tuple[float, int, int]], policy: ServingPolicy, cost: CostModel,
             capacity: int = 8) -> dict[str, float]:
    """Replay (arrival s, prompt tokens, new tokens) through one model under ``policy``.

    A free server takes the oldest waiting chats up to the group width (waiting up to gather_ms
    for more when fewer are there), prefills them one after another, then decodes in rounds whose
    cost depends on how many still stream; with ``join`` a chat that arrives while the group runs
    is prefilled at the next round boundary and streams from there while the width allows.
    Returns p95 and max time to first token and aggregate tokens per second."""
    width = max(1, min(policy.max_width, capacity))
    pending = sorted(arrivals)
    i, now, ttft, total_tokens = 0, 0.0, [], 0
    first_arrival = pending[0][0] if pending else 0.0
    queue: list[tuple[float, int, int]] = []

    def admit(until: float) -> None:
        nonlocal i
        while i < len(pending) and pending[i][0] <= until:
            queue.append(pending[i])
            i += 1

    while i < len(pending) or queue:
        admit(now)
        if not queue:
            now = pending[i][0]
            continue
        if width > 1 and len(queue) < width and policy.gather_ms > 0:
            now += policy.gather_ms / 1000.0
            admit(now)
        group = queue[:width]
        del queue[:width]
        active: list[list[float]] = []  # [remaining tokens]
        for arrive, prompt, new in group:
            now += prompt * cost.prefill_s_per_token
            ttft.append(now - arrive)
            total_tokens += new
            if new > 1:
                active.append([new - 1])
        while active:
            now += cost.step(len(active))
            for entry in active:
                entry[0] -= 1
            active = [e for e in active if e[0] > 0]
            if policy.join and width > 1:
                admit(now)
                while queue and len(active) < width:
                    arrive, prompt, new = queue.pop(0)
                    now += prompt * cost.prefill_s_per_token
                    ttft.append(now - arrive)
                    total_tokens += new
                    if new > 1:
                        active.append([new - 1])
    ttft.sort()
    span = max(now - first_arrival, 1e-9)
    p95 = ttft[math.ceil(0.95 * len(ttft)) - 1] if ttft else 0.0
    return {"p95_ttft_s": p95, "max_ttft_s": ttft[-1] if ttft else 0.0, "tok_s": total_tokens / span,
            "requests": len(ttft)}


def dream(records: list[dict[str, Any]], current: ServingPolicy, capacity: int = 8) -> tuple[ServingPolicy, dict]:
    """Rank distinct feasible schedules without sacrificing simulated throughput or TTFT."""
    if type(capacity) is not int or not 1 <= capacity <= 32:
        raise ValueError("capacity must be an integer in 1..32")
    cost = fit(records)
    if cost is None or len(records) < 8:
        return current, {"reason": "not enough log", "records": len(records)}
    if any(type(r["arrive"]) not in (int, float) or not math.isfinite(r["arrive"]) for r in records):
        raise ValueError("invalid serving arrival")
    t0 = min(r["arrive"] for r in records)
    arrivals = [(r["arrive"] - t0, int(r["prompt_tokens"]), int(r["new_tokens"])) for r in records]
    base = simulate(arrivals, current, cost, capacity)
    table = []
    for width in sorted({min(width, capacity) for width in WIDTHS}):
        choices = [(False, 0)] if width == 1 else [(join, gather) for join in (True, False) for gather in GATHERS_MS]
        for join, gather in choices:
            candidate = ServingPolicy(width, join, gather, "dream")
            table.append((candidate, simulate(arrivals, candidate, cost, capacity)))
    feasible = [(p, m) for p, m in table if m["tok_s"] >= base["tok_s"]
                and m["p95_ttft_s"] <= base["p95_ttft_s"] and m["max_ttft_s"] <= base["max_ttft_s"]
                and m != base]
    best, metrics = min(feasible or [(current, base)], key=lambda pm: (pm[1]["p95_ttft_s"], -pm[1]["tok_s"]))
    evidence = {"records": len(records), "current": {**asdict(current), **base}, "chosen": metrics,
                "cost": {"prefill_s_per_token": cost.prefill_s_per_token, "round_s": {str(width): seconds for width, seconds in cost.round_s.items()}},
                "candidates": len(table), "capacity": capacity}
    if not feasible:
        evidence["reason"] = "no simulated improvement"
    return best, evidence
