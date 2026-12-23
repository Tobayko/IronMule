"""The serialized-prompt diagnosis can nominate only an isolated experiment."""
import json
from types import SimpleNamespace

import pytest

from lab.portable_gpu import profile_overlap as overlap
from lab.portable_gpu import profile_panel


def test_repeated_tradeoff_and_unreliable_direct_maximum():
    result = overlap.advise()
    assert result["http_orders"] == 2 * result["plans"] == 18
    assert result["maximum_losses"] == 12
    assert result["direct_max_passes"] == result["failed_http_max_among_these"] == 5
    assert result["serving_authorized"] is result["performance_evidence"] is False
    assert result["candidate"] == "paired-prefix"


def test_reject_stale_repeated_or_mismatched_history(tmp_path):
    studies = []
    for label, _ in overlap.HISTORY:
        name = f"rtx-a6000-{label}-35b-20261222.json"
        body = (overlap.RESULTS / name).read_bytes()
        (tmp_path / name).write_bytes(body)
        studies.append(json.loads(body))
    assert overlap._diagnose(studies[:1]) is None
    with pytest.raises(ValueError, match="unmatched"):
        overlap._diagnose([studies[1], studies[1]])
    (tmp_path / name).write_bytes(body[:-9])
    with pytest.raises(ValueError, match="history changed"):
        overlap.advise(tmp_path)
    studies[-1]["trials"][2]["measurements"][1]["last2"]["55_ttft_ms"][1] = 1.
    assert overlap._diagnose(studies) is None


def test_each_token_appears_once_in_its_own_stream_with_exact_positions():
    # Cover all unequal short lengths, including a one-token suffix.
    for n in range(2, 64):
        for m in range(n + 1, 65):
            prompts = [list(range(n)), list(range(100, 100 + m))]
            capacity = max(2 * n, m - n)
            first, last = overlap.batches(prompts, capacity)
            assert [len(first), len(last)] == [2 * n, m - n]
            assert first + last == [(t, pos, seq, pos == len(ids) - 1)
                                    for seq, ids in enumerate(prompts) for pos, t in enumerate(ids)]
            with pytest.raises(ValueError, match="shape"):
                overlap.batches(prompts, capacity - 1)


@pytest.mark.parametrize("shape", [(1, 55), (26, 26), (55, 26), (26, 65)])
def test_incompatible_pairs_have_no_prefix_plan(shape):
    with pytest.raises(ValueError, match="shape"):
        overlap.batches([range(n) for n in shape], 256)


def test_refuse_real_device_before_touching_context():
    engine = SimpleNamespace(gpu_layers=1)
    with pytest.raises(ValueError, match="CPU context"):
        overlap._greedy(engine, (range(26), range(55)), "paired-prefix")


def test_extension_is_separate_and_all_previous_cells_are_required(tmp_path, monkeypatch):
    old = profile_panel.LENGTHS
    monkeypatch.setattr(overlap, "probe", lambda _: {"rows": [52, 29], "outside_isolated_panel": [29]})
    dest = tmp_path / "extension"
    proof = overlap.prepare(None, dest)
    root = dest / "lab/portable_gpu"
    sources = overlap.panel_sources()
    assert set(sources) == {"profile_panel.py", "profile_repeat.py"}
    for name, body in sources.items():
        assert (root / name).read_bytes() == body
        assert overlap.sha(body) == proof["isolated_sources"][name]
    assert f"LENGTHS = {(*old, 29)}".encode() in sources["profile_panel.py"]
    assert b"* 3 * 11" in sources["profile_repeat.py"]
    assert b'isolated_pick=MODE if min(gains) > 0 else None' in sources["profile_repeat.py"]
    assert profile_panel.LENGTHS == old and 29 not in old
    with pytest.raises(FileExistsError):
        overlap.prepare(None, dest)
