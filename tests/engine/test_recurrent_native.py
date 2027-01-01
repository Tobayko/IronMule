"""Bounds and adversarial witnesses for the experimental hybrid graph."""

from __future__ import annotations

from copy import deepcopy

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu import recurrent_codegen as gen
from lab.portable_gpu import recurrent_graph_archive as sealed
from lab.portable_gpu import recurrent_native as n
from lab.portable_gpu import recurrent_native_review as audit


def test_pruning_preserves_every_legal_partial_rewind():
    """Exhaust positions rather than comparing just the last native state."""
    assert gen.proof()["cases"] == 2560
    for depth in range(5):
        for size in range(1, 513):
            legal = set(range(min(depth, size - 1) + 1)) if size <= depth + 1 else {0}
            writes = set(range(min(depth + 1, size))) if gen.live(size, depth) else {0}
            assert writes == legal
    for args in ((True, 1), (0, 0), (1, -1), (1, 1.0)):
        with pytest.raises(ValueError):
            gen.live(*args)


def test_codegen_requires_both_pinned_graph_writers_and_rollback_proof():
    with pytest.raises(ValueError, match="upstream"):
        gen.generate({name: b"bad" for name in gen.ORIGINAL}, "both")
    with pytest.raises(ValueError, match="CPU source"):
        gen.instrument(b"bad")
    with pytest.raises(ValueError, match="geometry"):
        n.expected("conv", 2, 0, 3)


def test_native_plan_has_distinct_unseen_prompts_and_matched_ablations():
    seen = set()
    for i, order in enumerate(n.ORDERS):
        panel = n.tasks(i, "A")
        for arm in order:
            assert n.tasks(i, arm) == (panel[:3] if arm in ("C", "D") else panel)
        for _, group in panel:
            for task in group:
                assert task.prompt not in seen
                seen.add(task.prompt)
    assert len(seen) == 20
    assert n.ORDERS[0][:3] == ("A", "B", "AA") and n.ORDERS[1][:3] == ("B", "A", "AA")
    assert len(set(n.manifest()["panels"][0].values())) == 2


def markers(label, shapes):
    return [[w, t, n.expected(n.VARIANTS[label], 0 if label == "R" else n.DEPTH, w, t)] for w, t in shapes]


def test_two_writers_and_ordinary_reference_must_have_distinct_counters():
    shapes = [(2, 55), (2, 3), (2, 2), (2, 1)]
    payload = {label: audit.witness(markers(label, shapes), shapes, label) for label in n.VARIANTS}
    g, c = "gdn_state_bytes", "conv_state_bytes"
    assert payload["A"] == payload["AA"]
    assert payload["C"][g] == payload["A"][g] > payload["B"][g] == payload["D"][g] > payload["R"][g]
    assert payload["D"][c] == payload["A"][c] > payload["B"][c] == payload["C"][c] > payload["R"][c]
    # One row and all protected rows still store the same number of states.
    assert payload["A"][g] - payload["B"][g] == 2 * 18 * 2 * 1048576
    for wrong in ("A", "C", "D", "R"):
        with pytest.raises(ValueError, match="execution"):
            audit.witness(markers(wrong, shapes), shapes, "B")


@pytest.mark.parametrize("index", range(9))
def test_witness_rejects_one_bad_operator_counter(index):
    shapes = [(4, 3)]
    logs = markers("B", shapes)
    logs[0][2][index] += 1
    with pytest.raises(ValueError, match="execution"):
        audit.witness(logs, shapes, "B")


def test_probe_rejects_changed_continuation_after_valid_rollback_and_missing_checks():
    digest = sha(b"logits")
    checks = {label: {"checks": [
        {"before": [digest] * (w * t), "after": [digest] * w, "shape": [w, t, rewind],
         "calls": markers(label, [(w, t), (w, 1)])} for w, t, rewind in n.PROBE
    ]} for label in audit.PREFLIGHT}
    assert audit.probes(checks)["vectors_per_graph"] == sum(w * (t + 1) for w, t, _ in n.PROBE)
    damaged = deepcopy(checks)
    damaged["D"]["checks"][3]["after"][1] = sha(encode("one changed float"))
    with pytest.raises(ValueError, match="continuation"):
        audit.probes(damaged)
    del checks["C"]
    with pytest.raises(ValueError, match="incomplete"):
        audit.probes(checks)


def test_complete_native_receipt_replays_even_adverse_references():
    bundle = sealed.receipts.document(sealed.DATA, 1 << 20, sealed.PIN)
    full = sealed.audit(bundle)
    report = sealed.brief(full)
    assert report["vote"] is None and report["outcome"] == "pause"
    assert report["all_identical"] and report["requests"] == report["correct"] == 112
    assert report["waves"] == 44 and report["checks"]["vectors_per_graph"] == 98
    counts = report["logical_state_bytes"]
    assert counts["A"] == counts["AA"] == 12444106752
    # These workloads never verify a short speculative block. Only the
    # rollback probe above needs extra planes. Capacity still costs memory.
    assert counts["B"] == counts["R"] == 11636047872
    for row in full["rows"]:
        for field in ("gdn_state_bytes", "conv_state_bytes"):
            assert row["state"]["B"][field] == row["state"]["R"][field]
    bound = report["peak_state_bound_bytes"]
    assert bound["B"] == bound["A"] == bound["AA"] == 423886848
    assert bound["R"] == 208404480
    uneven = [x for x in report["trials"] if x["case"] == "uneven"]
    assert len(uneven) == 2 and all(not row["losses"][k] for row in uneven for k in ("A", "AA"))
    assert uneven[0]["losses"]["R"] and not uneven[1]["losses"]["R"]
    # A true numerical win still requires an independent outer seal.
    bundle["observations"]["0-B.json"]["waves"][0]["trace"]["rows"][0]["first"] = 1
    with pytest.raises(ValueError, match="bundle"):
        sealed.audit(bundle)
