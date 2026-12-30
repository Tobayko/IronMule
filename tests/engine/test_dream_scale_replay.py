"""Keep the archived CPU counters and fault images bound to the selected reader."""

import json

from ironmule._experience_store import sha


def test_replay_links_every_mutated_program_to_the_published_instructions():
    from lab.portable_gpu import dream_scale_faults as faults
    from lab.portable_gpu import dream_scale_feedback as before
    from lab.portable_gpu import dream_scale_phase_report as after
    from lab.portable_gpu import dream_scale_views as views

    data = after.DATA.with_name("q4k-scale-replay-20261230.json").read_bytes()
    assert (
        sha(data) == "83b1a892c22a81f5c671cfad0cfa973dc2d8137584113816e6ded4517643d54d"
    )
    report = json.loads(data)
    assert report["previous"] == after.PIN
    assert report["performance"] is None
    for record in (report, report["reader"], *report["evidence"].values()):
        assert all(
            record[key] is False for key in ("device", "eligible", "grant", "service")
        )
    assert not report["reader"]["executed"]
    assert report["reader"]["registers"] == report["control"]["registers"] == 118
    assert [report[k]["bytes"] for k in ("control", "reader")] == [44160, 44032]

    def panel(source, key):
        data = source.DATA.read_bytes()
        assert sha(data) == source.PIN
        return [tuple(r) for r in json.loads(data)["panels"][key]["words"]]

    old, new = panel(before, "0"), panel(after, "2")
    names = set()
    for k, route in views.routes(old, new).items():
        page = views._decode(new, k, route)
        for name, image, reason, position in faults.faults(page):
            tag = "fault799" + k + name
            assert tag not in names
            names.add(tag)
            case = report["faults"][tag]
            assert case["confirmed"] is True
            assert case["why"] == case["expected"] == reason
            assert case["position"] == position
            assert sha(image) == case["image"]
    assert len(names) == 104 and names == report["faults"].keys()
    assert sum(report["excluded"].values()) == 139
    samples = [s for group in report["evidence"].values() for s in group["samples"]]
    assert len(samples) == 52 and sum(s["words"] for s in samples) == 352256
    assert sum(s["prior"]["issued"] for s in samples) == 11607168
    assert sum(s["delta"]["issued"] for s in samples) == -65536
    for sample in samples:
        assert all(
            sample["delta"][k] == 0
            for k in (
                "mma",
                "checked_weights",
                "global_input",
                "global_output",
                "outputs",
            )
        )
