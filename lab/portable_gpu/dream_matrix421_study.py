"""Offline matrix study. Require both controls, every ablation and the rejects."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_matrix420_receipts as receipts
from . import dream_matrix421_addresses as pointers
from .dream_match import need

cross = receipts.cross
review = cross.review
same = receipts.same
get = receipts.get


def portable(raw):
    need(sha(raw["protocol421.md"]) == pointers.PROTOCOL, "pointer design drift")
    source = get(raw, "source413")
    files = get(raw, "manifest413")
    worker = "lab/portable_gpu/dream_matrix413_capture.py"
    # The measured worker predated a single import-group blank line.
    # Reverse that formatting edit and require the original, sealed bytes.
    current = Path(__file__).with_name("dream_matrix413_capture.py").read_bytes()
    marker = b"import numpy as np\n\nfrom ironmule._experience_store"
    need(current.count(marker) == 1, "capture import layout")
    captured = current.replace(marker, marker.replace(b"\n\n", b"\n"))
    need(
        source["worker"] == files[worker] == sha(captured)
        and source["files"] == sha(encode(files))
        and source["controller"] == sha(raw["frames413.py"])
        and source["study"] == sha(raw["plan413.md"])
        and source["sandbox"] == sha(raw["record413.py"]),
        "wrong capture software",
    )
    kit = get(raw, "kit410")
    need(
        kit["digest"] == get(raw, "begin411")["toolchain"]
        and kit["files"] == 2985
        and sha(encode(get(raw, "unused410")))
        == "3950c8cb1baa0e81e7e301c793eff33a9e56172395a3a16bf8c153d8817966d5",
        "different kit or unchanged code inventory",
    )
    initial = review.profile(raw)
    same(initial, get(raw, "machine416"))
    design = cross.planner.plan(raw)
    same(design, get(raw, "policy417"))
    results = cross.result(raw, initial, design)
    control = review.planner.CONTROL
    addresses = {}
    for arm, row in (initial | results["images"]).items():
        if row["forks"] or row.get("rejection"):
            continue
        if arm == control:
            image = get(raw, "images294")["images"][control]
        else:
            image = get(raw, "asm-" + arm)["image"]
        cfg = review.planner.treatment(arm) if arm in initial else design["cases"][arm]
        code = review.m.parse(review.plain(raw["sass-" + arm + ".z"]), image)
        addresses[arm] = pointers.Replay(pointers.memory.Slice(code), cfg).run()
    need(
        set(addresses) == {control, "x", "l", "lx", "lxm", "xm", "xb", "xmb"}
        and results["known_spills"] == ["lxb", "lxmb"]
        and design["learned"]["omitted"] == ["lxy", "ly", "xy", "y"],
        "changed resource and path screen",
    )
    return {
        "arithmetic": sha(encode(initial)),
        "address_models": addresses,
        "second": results,
        "resources": design["controls"],
        "forecast_feedback": design["learned"],
        "q4_bound": get(raw, "policy410")["whole_q4_upper_bound"],
        "screen": "static_cpu_only",
        "active_path_time_ns": None,
        "ttft_effect_ns": None,
        "hardware_execution": False,
        "production_gain": None,
        "adopt": False,
        "g2": False,
    }


def reconcile(raw):
    task = portable(raw)
    proof = receipts.replay(raw)
    combined = get(raw, "machine416") | task["second"]["images"]
    need(
        len({c["code"] for c in combined.values()}) == len(combined) == 14,
        "reused machine code",
    )
    native = get(raw, "native420")
    parts = {(k, field): d for k, field, n, d in native["parts"] if receipts.index(n)}
    need(
        native["private"] is True
        and native["execute"] is False
        and len(native["parts"]) == len(parts) == 39,
        "incomplete local archive",
    )
    jobs = get(raw, "jobs420")
    for run in proof["cuda"]:
        for arm in run["order"]:
            build = jobs["built-" + arm + "a.json"]
            need(
                all(build[k] == parts[arm, k] for k in ("object", "ptx", "cubin")),
                "private image binding",
            )
    return {
        "schema": "ironmule.matrix-evidence/1",
        "study": task,
        "evidence": proof,
        "activation_allowed": False,
        "grant": False,
        "device_execution": False,
        "qualified": False,
        "training_labels": 0,
        "max_proposals": 0,
        "next": "pause",
        "g2": False,
    }
