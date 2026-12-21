"""One exclusive, cost-bounded A40 experiment using an injected RunPod v2 adapter.

The adapter supplies snapshot(), create(request) and terminate(id). It must
include every pod (including clusters), use short timeouts, never retry a
create and preserve the supplied lifecycle fields. No cloud keys or provider
responses are stored. The caller must bound its work by job.deadline and
arrange for PID 1 to exit by then. The provider stop is a separate backstop.
"""
from __future__ import annotations

import fcntl
import json
import math
import os
import re
import secrets
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

GPU = "NVIDIA A40"
END = int(datetime(2026, 12, 19, 9, tzinfo=timezone.utc).timestamp())
WORK = 80 * 60
STOP = WORK + 300
CAP = 4350
RATE = 90
DISK = 5
RESERVE = math.ceil((STOP + 300) * (RATE + DISK) / 3600)
_ERRORS = (OSError, RuntimeError, TypeError, ValueError, KeyError)


@dataclass(frozen=True)
class Lease:
    id: str
    name: str
    deadline: int
    stop_at: int


def _money(value):
    if type(value) not in (int, float) or not 0 <= value < math.inf:
        raise ValueError("missing or invalid USD amount")
    return Decimal(str(value))


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate ledger field")
    return result


@contextmanager
def _locked(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("an existing local ledger is required")
    lock = path.with_name(path.name + ".lease.lock")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "rb") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = json.loads(path.read_bytes(), object_pairs_hook=_unique)
        if type(state) is not dict or type(state.get("pods")) is not list:
            raise ValueError("invalid ledger history")
        spent = _money(state.get("spent"))
        if any(type(row) is not dict for row in state["pods"]):
            raise ValueError("invalid ledger row")
        history = sum(_money(row.get("usd")) for row in state["pods"])
        # The legacy CLI rounded individual charges to the nearest mill.
        if history > spent + Decimal("0.0005") * len(state["pods"]):
            raise ValueError("inconsistent prior spend")
        yield state, math.ceil(max(history, spent) * 100)


def _save(path, state):
    raw = json.dumps(state, allow_nan=False, indent=1).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        pending = Path(f.name)
        try:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _pods(view):
    pods = view["pods"]
    if type(pods) is not list or any(type(p) is not dict for p in pods):
        raise ValueError("incomplete pod inventory")
    return pods


def _identify(booking, pod):
    """Only the reserved random name can establish ownership of an ID."""
    if (type(pod) is not dict or pod.get("name") != booking["name"]
            or type(pod.get("id")) is not str or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", pod["id"])
            or booking["id"] not in (None, pod["id"])):
        raise ValueError("unexpected pod identity")
    booking["id"] = pod["id"]


def _rate(booking, pod):
    rate = _money(pod.get("cost"))
    if rate > _money(booking["peak"]):
        booking["peak"] = pod["cost"]
    return rate


def _check(booking, pod):
    _identify(booking, pod)
    rate = _rate(booking, pod)
    restart = pod["restarts"]
    if type(pod.get("stopAt")) is not str:
        raise ValueError("missing provider cutoff")
    stop = datetime.fromisoformat(pod["stopAt"].replace("Z", "+00:00"))
    gpu = pod["gpu"]
    mounts, disk = pod.get("mounts"), pod.get("disk")
    if type(mounts) is not dict or any(mounts.values()) or type(disk) is not int or not 0 < disk <= 80:
        raise ValueError("unexpected storage charges")
    if (not 0 < rate * 100 <= RATE or pod["cloud"] != "SECURE" or gpu["id"] != GPU
            or type(gpu["count"]) is not int or gpu["count"] != 1
            or pod["status"] not in ("PROVISIONING", "STARTING", "RUNNING")
            or stop.tzinfo is None or stop.timestamp() != booking["started"] + STOP
            or restart["policy"] != "NEVER" or restart["terminateOnExit"] is not True
            or restart.get("max") is not None or restart.get("count", 0) != 0):
        raise ValueError("unsafe A40 deployment or missing provider cutoff")


def _finish(path, state, prior, provider, now, sleep, *, live=False):
    booking = state["pod"]
    if (not isinstance(booking, dict) or booking.get("guard") != "a40-v1"
            or not re.fullmatch("ironmule-[0-9a-f]{32}", booking["name"])
            or type(booking["started"]) is not int or type(booking["seen"]) is not bool
            or booking["reserved_cents"] != RESERVE or any(r.get("name") == booking["name"] for r in state["pods"])):
        raise ValueError("unrecognized reservation")
    # On restart match the saved name and ID against a fresh listing before
    # sending a termination. Never select by GPU type or list position.
    target = booking["id"] if live else None
    quiet = 0
    sent = False
    for attempt in range(8):
        if attempt:
            sleep(2)
        if target and not sent:
            try:
                provider.terminate(target)
                sent = True
            except _ERRORS:
                pass  # A lost reply still requires a fresh inventory.
        try:
            view = provider.snapshot()
            pods = _pods(view)
            mine = [p for p in pods if p.get("name") == booking["name"]]
            if len(mine) == 1:
                _identify(booking, mine[0])
                target = booking["id"]
                newly_seen = not booking["seen"]
                booking["seen"] = True
                _rate(booking, mine[0])
                if newly_seen:
                    _save(path, state)
            if not pods:
                target = None
            if not pods and booking["id"] and (booking["seen"] or sent) and _money(view["currentSpendPerHr"]) == 0:
                quiet += 1
                if quiet == 2:
                    break
                continue
        except _ERRORS:
            pass
        quiet = 0
    else:
        _save(path, state)
        raise RuntimeError("unverified cleanup, reservation remains blocked")

    seconds = math.ceil(now() - booking["started"])
    if seconds < 0:
        raise ValueError("clock moved backwards during lease")
    rate = math.ceil(_money(booking["peak"]) * 100) or RATE
    charge = ((seconds + 60) * (rate + DISK) + 3599) // 3600
    state["pods"].append({"name": booking["name"], "gpu": GPU, "hours": seconds / 3600,
                          "usd": charge / 100, "cost": booking["peak"] or None})
    state.update(spent=(prior + charge) / 100, pod=None)
    _save(path, state)


def reconcile(path, provider, *, now=time.time, sleep=time.sleep):
    """Resume cleanup only. Ambiguous creation without an observed ID stays blocked."""
    path = Path(path)
    with _locked(path) as (state, prior):
        if state.get("pod") is not None:
            _finish(path, state, prior, provider, now, sleep)


@contextmanager
def lease(path, provider, *, now=time.time, sleep=time.sleep):
    """Reserve once, create once, and verify termination on every exit path."""
    path = Path(path)
    with _locked(path) as (state, prior):
        if state.get("pod") is not None or prior + RESERVE > CAP:
            raise ValueError("an outstanding lease or insufficient cumulative budget")
        view = provider.snapshot()
        if (_pods(view) or _money(view["currentSpendPerHr"]) != 0
                or _money(view["clientBalance"]) * 100 < RESERVE or not 0 < _money(view["price"]) * 100 <= RATE):
            raise ValueError("active resources, insufficient balance or excessive rate")
        start = math.floor(now())
        if start <= 0 or start + STOP + 600 >= END:
            raise ValueError("insufficient time to complete and close the study")
        name = "ironmule-" + secrets.token_hex(16)
        if any(row.get("name") == name for row in state["pods"]):
            raise ValueError("duplicate experiment name")
        request = {"name": name, "cloud": "SECURE", "gpu": {"id": GPU, "count": 1},
                   "startSsh": False, "startJupyter": False,
                   "stopAt": datetime.fromtimestamp(start + STOP, timezone.utc).isoformat(),
                   "restarts": {"policy": "NEVER", "terminateOnExit": True}}
        booking = state["pod"] = {"guard": "a40-v1", "name": name, "id": None, "started": start,
                                  "peak": 0, "seen": False, "reserved_cents": RESERVE}
        _save(path, state)
        try:
            _check(booking, provider.create(request))
            _save(path, state)
            fresh = provider.snapshot()
            pods = _pods(fresh)
            if len(pods) != 1:
                raise ValueError("expected exactly one new pod")
            _check(booking, pods[0])
            booking["seen"] = True
            _save(path, state)
            if _money(fresh["currentSpendPerHr"]) * 100 > RATE + DISK or not start <= now() < start + 300:
                raise ValueError("unexpected account spend or late provisioning response")
            yield Lease(booking["id"], name, start + WORK, start + STOP)
        finally:
            _finish(path, state, prior, provider, now, sleep, live=True)
