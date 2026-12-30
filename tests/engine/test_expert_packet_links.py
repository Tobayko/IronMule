"""Verify isolated link cuts and reject incomplete timing histories."""

import pytest

from ironmule import expert_packet_links as links
from lab.portable_gpu import dream_packets557_cuda as mix


def test_cut_releases_only_one_late_packet_and_preserves_every_destination():
    geometry = links.packets.Layout(tile=64)
    shared = links.cut(geometry, 0)
    for i in range(4):
        result = links.cut(geometry, 1 << i)
        assert result["packets_checked"] == shared["packets_checked"]
        assert result["anchors"] == 5
        assert [
            j
            for j, (a, b) in enumerate(
                zip(result["packets"], shared["packets"], strict=True)
            )
            if a != b
        ] == [i + 4]
        assert result["packets"][i + 4] == [1, i, 0]
        blocks = mix.release_link(1 << i).split("        {\n")[1:]
        assert len(blocks) == 4
        for j, block in enumerate(blocks):
            assert (
                f"const int r=im275_writer_row(tid, {j});" in block
                and "im275_q(r, tid%8)" in block
            )
            assert ("odd554" in block) == (j != i)
            assert (mix.code.READ in block) == (j == i)
    for m in (-1, 3, 16, True):
        with pytest.raises(ValueError):
            mix.release_link(m)


def test_wrong_timing_explanation_or_incomplete_replication_cannot_schedule_cut():
    cells = {
        str(i) + "a": {
            "image": str(i & 5),
            "extra": {},
            "metrics": {"single_sites": 690 - 8 * bool(i & 2), "single_lead": 10},
        }
        for i in range(8)
    }
    steps = [{"header": k, "wait": 30, "delta": 30 - k, "commit": 16} for k in (3, 20)]
    data = {i: {"schedule": {"single": {"steps": steps}}} for i in cells}
    assert len(links.propose(cells, data, ["a"], 5)["variants"]) == 10
    assert links.propose(cells, data, ["a"], 9)["next"] == "pause"
    steps[1]["commit"] = 21
    assert links.propose(cells, data, ["a"], 5)["next"] == "pause"
    steps[1]["delta"] += 1
    with pytest.raises(ValueError):
        links.propose(cells, data, ["a"], 5)
    with pytest.raises(ValueError):
        links.propose(cells, {}, ["a"], 5)
    with pytest.raises(ValueError):
        mix.proposal({}, cells, data, b"unverified")


def test_two_plane_single_header_never_or_combines_pointer_bits():
    expr = mix.address()
    assert (
        expr
        == "reinterpret_cast<const block_q4_K *>((r&8)?x_gate:x)+(offset_x|index459|((r&7)<<3)|((r&112)<<2));"
    )
    with pytest.raises(ValueError):
        mix.lower(b"fake", b"fake", ("x", "y"), [True, 0])
