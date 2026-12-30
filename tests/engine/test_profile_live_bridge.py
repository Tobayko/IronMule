"""CPU-only handoff tests with synthetic scores and real journals and checkpoints."""

from __future__ import annotations

import pytest

from ironmule._experience_store import sha
from lab.portable_gpu import profile_live_bridge as bridge
from lab.portable_gpu import profile_live_pair as paired
from lab.portable_gpu import profile_live_panel as panel

STUDY, DEVICE = sha(b"study"), sha(b"device")


def _owner(root, **changes):
    paths = {
        k: root / k
        for k in ("observations", "state", "bundle", "previous", "worker", "fixture")
    }
    return bridge.Supervisor(root / "anchors", study=STUDY, **(paths | changes))


def test_workers_and_checkpoints_cannot_share_a_directory(tmp_path):
    with pytest.raises(ValueError, match="overlapping"):
        _owner(tmp_path, observations=tmp_path / "anchors")
    nested = tmp_path / "state" / panel.MODE / STUDY / "paired"
    with pytest.raises(ValueError, match="overlapping"):
        _owner(tmp_path, worker=nested)
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path / "observations", target_is_directory=True)
    with pytest.raises(ValueError, match="unsafe observation"):
        _owner(tmp_path, observations=alias)


def _cells(widths, last):
    cells = [
        {
            "rows": n,
            "block": b,
            "order": list(o),
            "case": i,
            "A": 11,
            "B": 8,
            "AA": 10,
            "gain": 1 - 8 / 10,
            "p95": {"A": 12, "B": 9, "AA": 11},
            "spread": dict.fromkeys(o, 0.1),
        }
        for n in widths
        for b in range(3)
        for o in paired.frames.ORDERS
        for i in range(3)
    ]
    cells[-1].update(B=last, gain=1 - last / 10)
    return cells


@pytest.fixture
def wire(tmp_path, monkeypatch):
    owner = _owner(tmp_path)
    starts = []

    class Link:
        j8 = j16 = 8
        corrupt = None

        def prepare(self, payload):
            assert payload == b"workers"
            return DEVICE

        def start(self, stage, pins):
            rows, _ = owner._check()
            assert rows[-1]["stage"] == ("begin" if stage == "panel" else "pair-begin")
            assert pins[1] == STUDY and pins[-1] == DEVICE
            if stage == "pair":
                assert pins[2:4] == (rows[2]["id"], rows[1]["receipt"])
            starts.append(stage)
            return sha(stage.encode())

        def allow_pair(self, key):
            rows, _ = owner._check()
            assert rows[-1]["stage"] == "pair-begin" and rows[2]["id"] == key
            starts.append("allow")

        def download(self, stage):
            rows, _ = owner._check()
            assert rows[-1]["receipt"] == sha(stage.encode())
            return b"damaged" if self.corrupt == stage else stage.encode()

    link = Link()

    def j8(data, digest, *args, **kw):
        cells = _cells(panel.ROWS, link.j8)
        return dict(
            version=panel.VERSION,
            manifest=kw["pin"],
            study=kw["study"],
            receipt=digest,
            hardware={"device_sha256": kw["device"]},
            comparisons=cells,
            diagnostics=panel.common._diagnostics(cells),
            **panel.summary(cells),
        )

    def j16(data, digest, *args, **kw):
        cells = _cells([298], link.j16)
        rank = paired.pair.rank({298: {paired.pair.MODE: cells}})
        return dict(receipt=digest, hardware=kw["hardware"], comparisons=cells, **rank)

    monkeypatch.setattr(bridge, "package", lambda *_: b"workers")
    monkeypatch.setattr(paired.pair, "_host", lambda *_: None)
    for reader, verify in ((panel, j8), (paired, j16)):
        monkeypatch.setattr(reader, "bound", lambda *_: None)
        monkeypatch.setattr(reader, "verify", verify)
    return owner, link, starts


@pytest.mark.parametrize("stage", ["panel", "pair"])
def test_changed_transfer_is_terminal(tmp_path, wire, stage):
    owner, link, starts = wire
    link.corrupt = stage
    with pytest.raises(ValueError, match="transfer changed"):
        owner.collect(link)
    assert starts == (["panel"] if stage == "panel" else ["panel", "allow", "pair"])
    assert not (owner.observed / f"{stage}.zip").exists()
    with pytest.raises(ValueError, match="existing study"):
        _owner(tmp_path).collect(link)


def test_last_j8_loss_blocks_j16_even_after_restart(tmp_path, wire):
    owner, link, starts = wire
    link.j8 = 10.5
    tip = owner.collect(link)
    assert starts == ["panel"]
    restarted = _owner(tmp_path)
    assert restarted.finish(tip) == tip
    result = restarted.replay(tip)
    assert result["j16"] is None and result["isolated_pass"] is False
    (owner.memory / "paired").mkdir()
    with pytest.raises(ValueError, match="pair after veto"):
        restarted.replay(tip)


@pytest.mark.parametrize("last", [8, 10])
def test_independent_tip_required_to_finish_and_replay(tmp_path, wire, last):
    owner, link, starts = wire
    link.j16 = last
    tip = owner.collect(link)
    assert starts == ["panel", "allow", "pair"]
    with pytest.raises(ValueError, match="ungraded"):
        owner.replay(tip)
    final = _owner(tmp_path).finish(tip)
    restarted = _owner(tmp_path)
    with pytest.raises(ValueError, match="stale"):
        restarted.replay(tip)
    result = restarted.replay(final)
    assert result["isolated_pass"] is (last < 10)
    assert result["g2"] is result["serving_authorized"] is False
    assert result["j8"] == sha(b"panel") and result["j16"] == sha(b"pair")
    if last == 8:
        (owner.observed / "pair.zip").write_bytes(b"other")
    else:
        (owner.root / "capture").write_text((owner.root / "pair-capture").read_text())
    with pytest.raises(ValueError):
        restarted.replay(final)
