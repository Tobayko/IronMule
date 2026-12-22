"""Private serving trial of the fixed-depth J=8 kernel.

An earlier panel is only a nomination. Regrade a fresh panel from this
card before allowing candidate builds. Controls never see the new unit.
"""
from __future__ import annotations

import ctypes
import functools
import os
from pathlib import Path

from ironmule._experience_store import DIGEST, encode, sha

from . import profile_panel, profile_repeat

VERSION = "j8-fixed-depth-v1"
HEADER = "d137d31931bd1447209cc2dcc87a62212d8e4e72525db2e5c63402e15762846f"
BUILD = "c51ca9f072050f994bd3164b90c65a95db1db2e6b9b25aa84bb54d9dcd6fbac6"
PRIOR = "a20b4443df3bb15817da7831a34ed0dd709141bf797596228a78dd9e58d5c57d"
REPEAT = "38f61415ebf083add432a86284d257cb9733496bd9d19332b6ef2e6c0e26de1d"
THIRD = "1287e0b219126094377ca840b8376f1d64d839d74fbf62f7a829bf9ff734da7f"


MODE = profile_repeat.MODE
HISTORY = Path(__file__).with_name("results") / "rtx-a6000-j8-20261222.json"
HISTORY_SHA = "302ac3a54e64abaa3639cd21b117e31c8e0aed4dabcafa715963c57f12a362a6"


FOLLOWUP = HISTORY.with_name("rtx-a6000-j8-repeat-20261222.json")
FOLLOWUP_SHA = "72f47e4047d16963cb88e1b5b8dd90b2957d067fec1a6ba5ce15d94b964cb689"
PRIOR_BUILD = "133ea314698638eee3ccb9eedd993247f380d0381059b3f1cbb6cc3f084b84d2"


def regression_rows():
    """Find shapes where both previous transformations failed across the full history."""
    import json

    runs = []
    for path, digest in ((HISTORY, HISTORY_SHA), (FOLLOWUP, FOLLOWUP_SHA)):
        raw = path.read_bytes()
        if sha(raw) != digest:
            raise ValueError("changed MMQ history")
        data = json.loads(raw)
        if data["build"] != PRIOR_BUILD or data["prompt_rows"] != list(profile_panel.LENGTHS):
            raise ValueError("changed MMQ inputs")
        runs.extend(data["runs"])
    if [r["receipt"] for r in runs] != [PRIOR, REPEAT, THIRD]:
        raise ValueError("incomplete MMQ history")
    failed = []
    for mode in profile_panel.ARMS[1:]:
        sizes = set()
        for run in runs:
            samples = run["medians"][mode]
            if len(samples) != 60:
                raise ValueError("incomplete MMQ evidence")
            for i, (a, b, aa) in enumerate(samples):
                if b >= min(a, aa):
                    sizes.add(profile_panel.LENGTHS[i // 6])
        failed.append(sizes)
    return set.intersection(*failed)


def nominate(local):
    """Only the new implementation can advance. Retain every prior loss."""
    if local["receipt"] in (PRIOR, REPEAT, THIRD) or local["build"] != BUILD:
        raise ValueError("stale panel or changed MMQ inputs")
    if not regression_rows():
        raise ValueError("missing common MMQ regression")
    current = local["summary"][MODE]
    if (local["isolated_pick"] == MODE and current["wins"] == profile_repeat.CELLS
            and current["ties"] == current["losses"] == 0 and current["worst"] > 0):
        return MODE
    return None


def validate(entry, hardware):
    if (type(entry) is not dict or set(entry) != {"version", "header", "build", "panel", "device"}
            or entry["version"] != VERSION or entry["header"] != HEADER or entry["build"] != BUILD
            or not DIGEST.fullmatch(entry["panel"]) or entry["panel"] in (PRIOR, REPEAT, THIRD)
            or entry["device"] != hardware["device_sha256"] or not DIGEST.fullmatch(entry["device"])
            or hardware["gpu"] != "NVIDIA RTX A6000" or hardware["cc"] != "8.6"):
        raise ValueError("unbound profile trial")


@functools.lru_cache(maxsize=1)
def _regrade(root, digest):
    proof = profile_repeat.verify(root / "panel.zip", digest, root, spec_digest=BUILD)
    if nominate(proof) != MODE:
        raise ValueError("profile nominee did not win locally")
    return proof["hardware"]


def bind(args, base, digest):
    """Only a measured local requalification can open this trial."""
    root = Path(args.state).parent / "screening"
    archive = root / "panel.zip"
    if (not DIGEST.fullmatch(digest) or archive.is_symlink() or archive.stat().st_size > 32 << 20
            or sha(archive.read_bytes()) != digest or sha((root / "panel.json").read_bytes()) != BUILD
            or getattr(args, "layout_traces", None) is not None
            or any(key in base["runtime"] for key in ("width8", "width_search", "stagger_dispatch", "burst_counterprobe"))):
        raise ValueError("changed panel or conflicting CUDA protocol")
    hw = base["hardware"]
    entry = {"version": VERSION, "header": HEADER, "panel": digest, "build": BUILD, "device": hw["device_sha256"]}
    validate(entry, hw)
    if hw.get("arch") != "x86_64" or _regrade(root, digest) != {k: v for k, v in hw.items() if k != "arch"}:
        raise ValueError("device changed after isolation")
    base["runtime"]["profile_mmq"] = entry


def challenge(engine, tokenizer, digest):
    """Add graded 2+14 and 7+9 completions to the direct screening fingerprint."""
    from ironmule.ggml_binary import loaded_objects
    from ironmule_product.ggml_bridge import _cuda_image

    from . import kernel_profile, paired_35b

    role, expected = os.environ["IRONMULE_J8_PROBE"].split("/")
    if (role not in ("control", "candidate") or not DIGEST.fullmatch(expected) or
            loaded_objects(engine.L.llama_cpp._lib).get("backend/CUDA") != expected):
        raise ValueError("wrong frozen library")
    image, loaded = _cuda_image(engine)
    marker = getattr(image, "ironmule_profile_mmq_sha256", None)
    calls = getattr(image, "ironmule_profile_mmq_calls", None)
    if not loaded or (marker is not None) != (role == "candidate") or (marker is None) != (calls is None):
        raise ValueError("unexpected profile exports")
    if marker is not None:
        marker.argtypes, marker.restype = [], ctypes.c_char_p
        calls.argtypes, calls.restype = [], ctypes.c_uint64
        if marker() != HEADER.encode("ascii"):
            raise ValueError("wrong J8 kernel")
    answers = []
    for seed, case in zip(paired_35b.SEEDS, ("2+14", "7+9"), strict=True):
        tasks, split = kernel_profile.panel(seed)[case]
        prompts = [tokenizer.apply_chat_template([{"role": "user", "content": task.prompt}],
                   tokenize=True, add_generation_prompt=True, enable_thinking=False) for task in tasks]
        engine._clear()
        before = calls() if calls is not None else 0
        rows = kernel_profile._run(engine, tokenizer, tasks, split, prompts)
        if calls is not None:
            delta = calls() - before
            if not 0 < delta <= 39*len(tasks) or delta % 39:
                raise ValueError("missing J8 execution on staggered workloads")
        if len(rows) != 16 or not all(item["correct"] for item in rows):
            raise ValueError("incorrect staggered answer")
        answers.append(rows)
    return sha(encode([digest, answers]))
