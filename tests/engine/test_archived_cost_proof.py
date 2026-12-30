"""Bounded historical replay must never approve an unrecorded successor."""

from pathlib import Path

import pytest

from lab.portable_gpu import archived_cost_proof as proof
from lab.portable_gpu import epyc_parent

ROOT = Path(__file__).resolve().parents[2]


def test_the_journal_and_engine_recover_exact_earlier_bytes_for_the_read_only_checks():
    journal = "lab/portable_gpu/dream_offline_record.py"
    assert proof.source_matches(ROOT, journal, proof.PAIRS[journal][0], {})
    engine = "ironmule/ggml_engine.py"
    _, earlier, _ = epyc_parent.REVISIONS[engine]
    assert proof.source_matches(ROOT, engine, earlier, {})
    assert not proof.source_matches(ROOT, engine, "f" * 64, {})


@pytest.mark.parametrize("name", sorted(proof.PAIRS))
def test_public_copy_and_private_proof_have_distinct_identities(name, tmp_path):
    earlier, current = proof.PAIRS[name]
    assert proof.source_matches(ROOT, name, current, {})
    if not name.endswith("/dream_offline_record.py"):
        assert not proof.source_matches(ROOT, name, earlier, {})
        assert not proof.source_matches(
            ROOT, name, earlier, dict.fromkeys(proof.RECEIPTS, b"{}")
        )
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    path.write_bytes((ROOT / name).read_bytes() + b"\n")
    for expected in (current, earlier):
        assert not proof.source_matches(tmp_path, name, expected, {})
    link = tmp_path / "redirect"
    link.symlink_to(ROOT / name)
    assert not proof.source_matches(tmp_path, "redirect", current, {})
