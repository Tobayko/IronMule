"""Bounded historical replay must never approve an unrecorded successor."""

import hashlib
from pathlib import Path

import pytest

from lab.portable_gpu import archived_cost_proof as proof
from lab.portable_gpu import dream_stream_study
from lab.portable_gpu import epyc_parent

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("name", [
    "ironmule/ggml_engine.py",
    "ironmule_product/worker.py",
    "ironmule_product/ggml_bridge.py",
    "ironmule_product/service.py",
])
def test_release_replays_exact_epyc_sources_but_rejects_relabelled_edits(name, tmp_path, monkeypatch):
    """Compare with the sealed HTTP capture, independent of the splice table."""
    earlier = dream_stream_study.read("http")["source"][name]
    current = (ROOT / name).read_bytes()
    actual = hashlib.sha256(current).hexdigest()
    assert actual != earlier
    assert epyc_parent.scope({name: actual}) == {name: earlier}
    path = tmp_path / name
    path.parent.mkdir()
    monkeypatch.setattr(epyc_parent, "ROOT", tmp_path)
    edited = current + b"\n"
    path.write_bytes(edited)
    for claimed in (actual, hashlib.sha256(edited).hexdigest(), earlier):
        with pytest.raises(ValueError, match="unknown runtime source"):
            epyc_parent.scope({name: claimed})
    path.unlink()
    path.symlink_to(ROOT / name)
    with pytest.raises(ValueError, match="redirected source"):
        epyc_parent.scope({name: actual})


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
