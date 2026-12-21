"""Replay native exact-eight activation from the private paired HTTP archive."""
from __future__ import annotations

from . import paired_35b

VERSION = "exact-eight-v1"
FIELD = "width8_calls"


def _reading(state):
    calls = state["prefill"][FIELD]
    compact = state["compact"]
    if (state["argmax_on_device"] is not True or type(state["fallback"]) is not int or state["fallback"]
            or any(type(n) is not int or not 0 <= n < 2**63 for n in (calls, compact))):
        raise ValueError("invalid width8 compact reading")
    return calls, compact


def _candidate(arm, seed):
    result = arm["result"]
    if result["seed"] != seed:
        raise ValueError("width8 candidate seed mismatch")
    # Bind the claimed widths to the actual seeded tasks and completed streams.
    paired_35b.replay(result)
    calls, compact = _reading(arm["before"])
    activated = 0
    for section in ("copy_waves", "quality_waves"):
        for wave in result[section]:
            current, rows = _reading(wave["worker"])
            delta = current - calls
            tokens = [r["completion_tokens"] for r in wave["requests"]]
            width = len(tokens)
            # A stream contributes at most one output per compact invocation.
            # Wider waves can pass through eight as shorter streams finish.
            available = sum(min(n, delta) for n in tokens)
            if rows - compact != sum(tokens) or not 0 <= 8 * delta <= available:
                raise ValueError("impossible width8 dispatch in HTTP wave")
            if section == "copy_waves" and width == 8:
                activated += delta
            calls, compact = current, rows
    if _reading(arm["after"]) != (calls, compact):
        raise ValueError("width8 end snapshot differs from final wave")
    if not activated:
        raise ValueError("inactive width8 dispatch in eight-stream copy panel")
    return activated


def _control(arm, *, measured):
    snapshots = [arm["before"], arm["after"]]
    for section in ("copy_waves", "quality_waves"):
        snapshots.extend(wave["worker"] if measured else wave.get("worker", {})
                         for wave in arm["result"][section])
    if any(FIELD in (state.get("prefill") or {}) for state in snapshots):
        raise ValueError("unexpected width8 counter on control or unmarked worker")


def verify(archive) -> list[int]:
    """Return copy-panel launches per order. A G1 or legacy run has no probe."""
    from .paired_watch import ORDERS

    try:
        scope = archive["scope"]
        runtime = scope.get("runtime")
        if not isinstance(runtime, dict):
            runtime = {}
        if "width8" in runtime and runtime["width8"] != VERSION:
            raise ValueError("unknown width8 protocol")
        enabled = "width8" in runtime and bool(scope.get("strategy"))
        if not enabled:
            for period in archive["rounds"]:
                for arm in period["arms"]:
                    _control(arm, measured=False)
            return []
        if not archive.get("champion"):
            raise ValueError("width8 trial requires champion controls")
        counts = []
        for period, seed, order in zip(archive["rounds"], paired_35b.SEEDS, ORDERS, strict=True):
            if period["seed"] != seed or tuple(arm["name"] for arm in period["arms"]) != order:
                raise ValueError("invalid width8 order")
            for arm in period["arms"]:
                if arm["name"] == "B":
                    counts.append(_candidate(arm, seed))
                else:
                    _control(arm, measured=True)
        return counts
    except (AttributeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("incomplete width8 evidence") from exc
