"""Reconcile route tables with an independent physical-to-submitted row map.

Only for the tagged, linear CPU diagnostic. CUDA packing is a projection.
No map inferred from equal expert counts or from the payload itself suffices.
"""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_reuse174 as reuse
from . import dream_row178 as trace
from .dream_match import need

plan = trace.plan


def recover(tags, body, physical):
    """Restore coherent permutations only. Verify each projection and rank."""
    n = len(tags)
    need(
        type(physical) is tuple
        and len(physical) == n
        and all(type(i) is int for i in physical)
        and sorted(physical) == list(range(n))
        and type(body) is bytes
        and len(body) == trace.ROW * n,
        "unbound permutation",
    )
    canonical = [None] * n
    for j, key in enumerate(physical):
        canonical[key] = body[j * trace.ROW : (j + 1) * trace.ROW]
    raw = b"".join(canonical)
    trace.require_origin(tags, raw)
    return raw


def mixed(table, dst, owners):
    """Count directly on the stable scatter. Owners need not be contiguous."""
    live = []
    for jt, (_, lo, hi, _) in enumerate(table):
        if len({owners[d // 8] for d in dst[lo:hi]}) > 1:
            live.append(jt)
    return live


def project(segment, body, physical):
    need(segment.pair(), "outside 55 pair")
    recover(segment.tags, body, physical)
    rows = [
        list(body[j * trace.ROW : (j + 1) * trace.ROW : trace.SLOT.size])
        for j in range(110)
    ]
    counter = Counter(e for row in rows for e in row)
    counts = [counter[i] for i in range(256)]
    table = reuse.shape.packet(110, counts)[1]
    packet = reuse.shape.scatter(rows, table)
    reuse.shape.verify(110, counts, packet)
    dst = packet[2]
    host = [v[0] for v in segment.rows]
    need(
        host == [host[0]] * 55 + [host[-1]] * 55 and host[0] != host[-1], "owner layout"
    )
    known = [host[j] for j in physical]
    naive = mixed(table, dst, host)
    actual = mixed(table, dst, known)
    proof = reuse.census(table, dst, 55, 55)
    need(proof["mixed_positions"] == sha(encode(naive)), "contiguous model divergence")
    return {
        "naive": len(naive),
        "mapped": len(actual),
        "false_mixed": len(set(naive) - set(actual)),
        "missed": len(set(actual) - set(naive)),
        "table": sha(encode(table)),
        "wrong_owners": sum(i != j for i, j in zip(host, known, strict=True)),
        "positions": sha(encode(actual)),
    }


def audit(groups, plain, altered):
    panels = {"archive_shapes": Counter(), "other_shapes": Counter()}
    proof = {}
    refusals = []
    for s, kind, body in trace.frames(groups, plain, altered):
        if kind < 2:
            panel = panels[
                "other_shapes" if s.label in plan.cache.host.HOLD else "archive_shapes"
            ]
            if kind:
                panel.update(crops=1, selected=len(s.outputs()))
            else:
                panel.update(segments=1, rows=len(s.rows))
                if s.pair():
                    proof[s.ordinal] = project(s, body, tuple(range(110)))
            continue
        stage, errors = trace.diagnosis(s.tags, body)
        need(
            stage == {4: "down", 5: "selection"}.get(kind, "activation"),
            "unexplained difference",
        )
        permutation = trace.order(110, kind)
        desc = {
            "label": s.label,
            "call": s.call,
            "index": s.ordinal,
            "kind": plan.FAULTS[kind],
            "stage": stage,
            "bad_ranks": errors,
        }
        if kind in (4, 5):
            try:
                recover(s.tags, body, permutation)
            except ValueError:
                pass
            else:
                need(False, "incoherent origin recovered")
            desc["projection"] = None
        else:
            changed = project(s, body, permutation)
            original = proof[s.ordinal]
            need(changed["table"] == original["table"], "altered histogram")
            desc["projection"] = changed
        refusals.append(desc)
    need(len(proof) == 12 and len(refusals) == 60 and len(panels) == 2, "coverage")
    return {
        "clean": {k: dict(v) for k, v in panels.items()},
        "pairs": {str(k): v for k, v in proof.items()},
        "failures": refusals,
        "cuda_executed": False,
        "model": False,
        "issued": False,
    }


def lessons(report):
    """Count positions, never aggregate disagreeing identities into a pass."""
    data = {}
    for name in plan.FAULTS.values():
        affected = [r for r in report["failures"] if r["kind"] == name]
        projections = [r["projection"] for r in affected if r["projection"] is not None]
        need(
            len(affected) == 12 and len({r["index"] for r in affected}) == 12,
            "missing intervention",
        )
        data[name] = {
            "detected": len(affected),
            "coherent": len(projections),
            "equal_count_changed_positions": sum(
                p["naive"] == p["mapped"] and p["missed"] > 0 for p in projections
            ),
            "wrong_total": sum(p["naive"] != p["mapped"] for p in projections),
            **{
                k: sum(p[k] for p in projections)
                for k in ("false_mixed", "missed", "wrong_owners")
            },
        }
    return data
