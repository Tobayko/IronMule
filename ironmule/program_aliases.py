"""Identify redundant, byte-exact experiments before scheduling execution.

Never decide equivalence from numerical similarity. The caller supplies
verified programs, contexts and a single frozen fixture. Earlier data may
be used only after revalidating its witness under the same ABI.
"""

from __future__ import annotations

from dataclasses import dataclass

from ._experience_store import sha


def _check(ok):
    if not ok:
        raise ValueError("unverified program identity or comparison axes")


@dataclass(frozen=True)
class Program:
    name: str
    body: bytes
    contract: bytes

    def __post_init__(self):
        _check(
            type(self.name) is str
            and 0 < len(self.name) <= 64
            and self.name.isascii()
            and self.name.isalnum()
        )
        for data in (self.body, self.contract):
            _check(type(data) is bytes and 0 < len(data) <= 2**20)


def representatives(treatments, *, controls=()):
    """First owner of a body. An ABI conflict invalidates the reuse plan."""
    _check(
        type(treatments) is tuple
        and type(controls) is tuple
        and treatments
        and len(treatments) + len(controls) <= 512
    )
    programs = controls + treatments
    _check(
        all(type(v) is Program for v in programs)
        and len({v.name for v in programs}) == len(programs)
    )
    owners = {}
    result = {}
    for v in programs:
        first = owners.setdefault(sha(v.body), v)
        _check(first.body == v.body and first.contract == v.contract)
        result[v.name] = first.name
    return result


def rectangle(cells, *ledgers):
    """Common first-seen factors on every row; no measurements are inputs."""
    _check(type(cells) is tuple and 2 <= len(cells) <= 32 and 1 <= len(ledgers) <= 8)
    _check(
        all(
            type(row) is tuple and 1 < len(row) <= 32 and len(row) == len(cells[0])
            for row in cells
        )
    )
    order = tuple(v for row in cells for v in row)
    _check(all(type(v) is str and v for v in order) and len(set(order)) == len(order))
    for ledger in ledgers:
        _check(
            type(ledger) is dict
            and len(ledger) <= 512
            and all(type(k) is str and k for k in ledger)
            and set(order) <= set(ledger)
        )
        seen = set(ledger).difference(order)
        for k in (*sorted(seen), *order):
            owner = ledger[k]
            _check(
                type(owner) is str
                and (k == owner or owner in seen)
                and ledger[owner] == owner
            )
            seen.add(k)
    return tuple(
        i
        for i, group in enumerate(zip(*cells, strict=True))
        if all(table[k] == k for table in ledgers for k in group)
    )
