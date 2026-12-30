"""Resume a precommitted, side-effect-free local trial after a lost worker.

Never retry a completed rejection or silently discard a started worker. A
boot discontinuity starts a fresh clock domain. The caller verifies the
input manifest, output receipts and worker termination before using this
index. This code cannot retry a remote submission or activate an artifact.
"""

from __future__ import annotations

from dataclasses import dataclass

from ._experience_store import DIGEST, encode, sha


def _check(condition: bool, what: str) -> None:
    if not condition:
        raise ValueError(f"unverified local replay ({what})")


def _tick(n: int) -> bool:
    return type(n) is int and 0 < n < 2**63


@dataclass(frozen=True)
class Completed:
    tag: str
    start: int
    end: int
    elapsed: int
    receipt: str

    def check(self, after: int):
        _check(
            all(_tick(n) for n in (self.start, self.end, self.elapsed))
            and after < self.start
            and self.start + self.elapsed <= self.end,
            "overlapping or incomplete interval",
        )
        _check(
            type(self.receipt) is str and DIGEST.fullmatch(self.receipt) is not None,
            "invalid receipt",
        )


@dataclass(frozen=True)
class Replay:
    remaining: tuple[str, ...]
    completed: int
    elapsed_ns: int
    interrupted: str
    binding: str


def resume_local(
    order: tuple[str, ...],
    prefix: tuple[Completed, ...],
    *,
    pending: str,
    started_ns: int,
    source: str,
    anchor: str,
    terminated: bool,
) -> Replay:
    """Authenticate exactly one interrupted position. Never grant a second restart."""
    _check(
        terminated is True
        and type(order) is tuple
        and 0 < len(order) <= 65536
        and all(
            type(n) is str
            and 0 < len(n) <= 64
            and n.isascii()
            and n.replace("_", "").replace("-", "").isalnum()
            for n in order
        )
        and len(set(order)) == len(order),
        "non-unique plan or live worker",
    )
    _check(
        type(source) is str
        and DIGEST.fullmatch(source) is not None
        and type(anchor) is str
        and DIGEST.fullmatch(anchor) is not None,
        "missing immutable evidence",
    )
    _check(
        type(prefix) is tuple
        and len(prefix) < len(order)
        and all(
            type(row) is Completed and row.tag == order[i]
            for i, row in enumerate(prefix)
        )
        and type(pending) is str
        and pending == order[len(prefix)]
        and _tick(started_ns),
        "gap or repeated result",
    )
    previous = total = 0
    identities = set()
    for row in prefix:
        row.check(previous)
        _check(row.receipt not in identities, "copied worker")
        identities.add(row.receipt)
        total += row.elapsed
        previous = row.end
    _check(previous < started_ns, "orphan overlaps completed worker")
    identity = sha(
        encode(
            [
                "local-restart/1",
                source,
                anchor,
                order,
                [[x.tag, x.start, x.end, x.elapsed, x.receipt] for x in prefix],
                pending,
                started_ns,
            ]
        )
    )
    return Replay(order[len(prefix) :], len(prefix), total, pending, identity)


def finish_local(
    replay: Replay, completed: tuple[Completed, ...], *, from_ns: int
) -> dict:
    """The interrupted worker has unknown resource use. It never counts as success."""
    _check(
        type(replay) is Replay
        and type(completed) is tuple
        and _tick(from_ns)
        and all(type(row) is Completed for row in completed)
        and tuple(row.tag for row in completed) == replay.remaining
        and replay.remaining
        and replay.interrupted == replay.remaining[0],
        "incomplete continuation",
    )
    previous = from_ns
    for row in completed:
        row.check(previous)
        previous = row.end
    _check(len({x.receipt for x in completed}) == len(completed), "duplicate worker")
    total = sum(x.elapsed for x in completed)
    return {
        "resume": replay.binding,
        "finished_before": replay.completed,
        "finished_after": len(completed),
        "interrupted": replay.interrupted,
        "interrupted_elapsed_ns": None,
        "complete_cost": False,
        "clock_domains": 2,
        "known_elapsed_ns": replay.elapsed_ns + total,
        "repeated_results": 0,
        "device": False,
        "adopt": False,
    }
