"""Private serving trial of the fixed-depth J=8 and J=16 kernels.

An earlier panel is only a nomination. Regrade a fresh panel from this
card before allowing candidate builds. Controls never see the new unit.
"""
from __future__ import annotations

import ctypes
import functools
import json
import os
import time
from pathlib import Path

from ironmule._experience_store import DIGEST, encode, sha

from . import profile_pair_panel, profile_panel, profile_repeat

VERSION = "j8-j16-fixed-v1"
SHORT_VERSION = "j8-j16-short-v1"
SHORT_WAVE = "short-first-v1"
WAKE_VERSION = "j8-j16-wake-v1"
FIFO_WAKE = "fifo-wake-v1"
WAKE_AFTER_NS = 1797967196064014090
BEFORE_VERSION = "j8-j16-before-v1"
BEFORE = "fifo-before-v1"
BEFORE_AFTER_NS = 1797975808815918819
PREFIX_VERSION = "j8-j16-prefix-v1"
PREFIX = "paired-prefix-v1"
PREFIX_AFTER_NS = 1797983589936969513
PREFIX_HEADER = "aa54ef8e9fcfb202e04931825b7b6fc6d277d6179be6a5ca5ed14427981597b3"
PREFIX_BUILD = "1277a374304c1e34d148e10a1a3bb8ed3dc3110ac24118cb1355949fc030cdda"
PREVIOUS_BEFORE = (
    "b2ff4dde4f4e10e53b56741174fa8cc48088c5debd481917141c4b6bd96f9c3b",
    "8cf6201d9445a08292502bd87fe5815171ec01cfbb7984d97dc8fd2ca004776a",
)
HISTORICAL_ROWS = (62, 110, 31, 26, 55, 60, 35, 30, 27, 52)
PREVIOUS_DUAL = ("b3b894b7e148d7e4a1435564a2b1cf189ced0cb25fde855112a300bb98912f8d",
                 "c07139cd7f0466a669908e359c61c9d417f248a30fa561a550bb76486462acab")
SHORT_HISTORY = Path(__file__).with_name("results") / "rtx-a6000-short-history-20261222.json"
SHORT_SHA = "8145000398b8f566cca07fa8686288275e4563f869356ef098c54152bba168d9"
WAVES = SHORT_HISTORY.with_name("rtx-a6000-short-waves-20261222.json")
TIMING = SHORT_HISTORY.with_name("rtx-a6000-wake-timing-20261222.json")
WAKE_WAVES = SHORT_HISTORY.with_name("rtx-a6000-wake-waves-20261222.json")
WAKE_RESULT = SHORT_HISTORY.with_name("rtx-a6000-wake-35b-20261222.json")
PREVIOUS_WAKE = (
    "57a5097d34c17e1beda2216443e9d06dc9642158bf010fc6502d7cc0edc73ed0",
    "6c07ea397edf1ef7cbb3af10d49bc552653d533527613363cc66501ef073a01a",
)
SERVICE = SHORT_HISTORY.with_name("rtx-a6000-short-35b-20261222.json")
PREVIOUS_SHORT = (
    "a1262a08aeb33060ba8f726ad9394f4a21215177de7c514373a093c2c4729d50",
    "37ad9962c9884fef2523b1641cee6eb5b0b2d95702312602409a69d5c9e793e8",
    "54c19483cda6b36e523b3b1a6a9e4f242821be008bbc4c76747e8fed6ff7997b",
    "627ab68868f56c5c18d8c689269ab6977a328c3eef4c7fd6855631c08359e2d1",
)
HEADER = "98d01cfee900d0e5ed0d1196c7dbbef865d7b6611a77eaf419373d574535f330"
BUILD = "c51ca9f072050f994bd3164b90c65a95db1db2e6b9b25aa84bb54d9dcd6fbac6"
PRIOR = "a20b4443df3bb15817da7831a34ed0dd709141bf797596228a78dd9e58d5c57d"
REPEAT = "38f61415ebf083add432a86284d257cb9733496bd9d19332b6ef2e6c0e26de1d"
THIRD = "1287e0b219126094377ca840b8376f1d64d839d74fbf62f7a829bf9ff734da7f"


FOURTH = "a610e2419c98de2c80eee73542bea55795e8e629761f4bd3b0b97c69a99e5cc7"
PAIR_BUILD = "c1c9ad2f91791e1e9c1c5ba5abb945689f646fa20fa7ce83a62f72ecc6fddda4"
HISTORICAL = (PRIOR, REPEAT, THIRD, FOURTH)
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
        if data["build"] != PRIOR_BUILD or data["prompt_rows"] != list(HISTORICAL_ROWS):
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
                    sizes.add(HISTORICAL_ROWS[i // 6])
        failed.append(sizes)
    return set.intersection(*failed)


def nominate(local, *, prefix=False):
    """Only the new implementation can advance. Retain every prior loss."""
    excluded = HISTORICAL
    if prefix:
        excluded += PREVIOUS_DUAL + PREVIOUS_SHORT + PREVIOUS_WAKE + PREVIOUS_BEFORE
    if local["receipt"] in excluded or local["build"] != (PREFIX_BUILD if prefix else BUILD):
        raise ValueError("stale panel or changed MMQ inputs")
    if (profile_panel.LENGTHS != (HISTORICAL_ROWS + (29,) if prefix else HISTORICAL_ROWS)
            or profile_repeat.CELLS != (198 if prefix else 180)):
        raise ValueError("wrong isolated grid or comparison count")
    if not regression_rows():
        raise ValueError("missing common MMQ regression")
    current = local["summary"][MODE]
    if (local["isolated_pick"] == MODE and current["wins"] == profile_repeat.CELLS
            and current["ties"] == current["losses"] == 0 and current["worst"] > 0):
        return MODE
    return None


def short_advice(raw):
    """Nominate a reversal only for a repeated inversion and loss on both hosts."""
    import json
    from statistics import median

    if sha(raw) != SHORT_SHA:
        raise ValueError("unverified short-wave history")
    history = json.loads(raw)
    if history["lengths"] != [55, 26] or history["statistic"] != "ttft_ms":
        raise ValueError("incorrect short-wave history")
    seen = set()
    for record in history["history"]:
        seen.add(record["archive_sha256"])
        cases = [(i, s) for i in range(1, 4) for s in (44021, 44117)]
        if [(r["trial"], r["seed"]) for r in record["measurements"]] != cases:
            raise ValueError("missing short-wave control")
        for r in record["measurements"]:
            arms = r["timings"]
            if (arms["B"][0] >= arms["B"][1]
                    or median(arms["B"]) <= min(median(arms["A"]), median(arms["AA"]))):
                return None
    return SHORT_WAVE if len(seen) == len(history["history"]) == 2 else None


def wake_advice(waves, service):
    """Nominate a queue experiment only for recurrent incomplete pairing.

    The historical costs affect ranking only. Times and qualification on a
    previous card never count toward the new machine's performance gates.
    """
    if (sha(waves) != "685472ab55f137ea7e600deb6b90c594622bbeaa3a1d0755fcf62b3b35bd097a"
            or sha(service) != "4bc91620fb9c45cc2426480e10446f8e7a7672a60dea45d49101581c3004c8fe"):
        raise ValueError("unverified FIFO history")
    log, results = json.loads(waves), json.loads(service)
    if (log["source"] != results["artifact"] or results["panel_receipts"] != list(PREVIOUS_SHORT[2:])
            or [t["status"] for t in results["trials"]] != ["passed", "veto", "veto", "veto"]):
        raise ValueError("unmatched FIFO history")
    costs = []
    for orders, trial in zip(log["trials"][1:], results["trials"][1:], strict=True):
        for width in (4, 8):
            batch = [r for period in orders for r in period["B"][:14] if r[0] == width]
            if len(batch) != 8 or sum(r[2] < r[1] and r[5] is not None for r in batch) < 4:
                raise ValueError("insufficient evidence for a wake trial")
        worst = 0.
        for period in trial["measurements"]:
            for label, metric in (("2", "output_tps"), ("mixed", "output_tps"),
                                  ("mixed", "ttft_p50_ms"), ("last2", "ttft_p95_ms")):
                a, b, aa = period[label][metric]
                ratio = max(a, aa) / b if metric == "output_tps" else b / min(a, aa)
                worst = max(worst, ratio - 1)
        p = trial["strategy"]
        costs.append([p["stripe"], p["packed"], p["burst"], round(worst * 1_000_000)])
    return costs


def before_advice(timing, service, waves):
    """Choose pre-send admission only for repeatable misses in both workload classes."""
    if (sha(timing) != "6d88561d0cce628778a0f83f8c284983ab84acaeb23823774a4f0b3d0742e0a6"
            or sha(waves) != "c6cd068ec3402f5c32cda7286a4184751399b681ab0cf0ee05f424e069e37ec4"
            or sha(service) != "aa7ed82d79dda0951058df08574f0bb97970f1cbbb490d4e35f9451efac0e585"):
        raise ValueError("unverified dispatch history")
    log, results, jobs = json.loads(timing), json.loads(service), json.loads(waves)
    if (not log["source"] == results["artifact"] == jobs["source"] or results["panel_receipts"] != list(PREVIOUS_WAKE)
            or [t["status"] for t in results["trials"]] != ["passed", "veto", "veto", "veto"]):
        raise ValueError("mismatched dispatch history")
    widths = [n for n in results["copy_schedule"] for _ in range(results["repetitions_per_step"])]
    lost, early = 0, 0
    for orders, trial, snapshots in zip(log["trials"], results["trials"][1:], jobs["trials"][1:], strict=True):
        for groups, arms in zip(orders, snapshots, strict=True):
            mixed, = groups[-2]
            if (trial["strategy"]["burst"] or mixed["wake"]["joins"] or not mixed["streamed"]
                    or mixed["first_us"] >= mixed["wake"]["sent_us"]):
                return None
            for width, events, row in zip(widths, groups[:-2], arms["B"][:-2], strict=True):
                if width in (4, 8) and row[2] < width // 2:
                    lost += 1
                    first = events[0]
                    early += int(bool(first["streamed"]) and first["first_us"] < first["wake"]["sent_us"])
    return BEFORE if lost and 2 * early > lost else None


def prefix_sources():
    """Verify the actual private imports, even when supplied via a separate build directory."""
    from . import profile_binding, profile_overlap, profile_pair

    modules = (profile_panel, profile_repeat, profile_pair, profile_binding)
    paths = [Path(m.__file__) for m in modules]
    pins = {
        "profile_panel.py": "b7bc962cf2ffab29106c33cefadde2b556c63d72a1303508216dc6cb92ccd1aa",
        "profile_repeat.py": "73607a1a00b472470b14936211037f3eac537fe23929e1c09fb9f7c4ea4a52f2",
        "profile_pair.py": "50bf0c2cd8f41668e17b26adf05c8e86d5cb98ffff19dc04a729a29ff0c75428",
        "profile_binding.py": "4878ee183c172032d2bc5950609e2823bb9c20efcc2a9870ec5dc8f995721b41",
    }
    if (any(p.is_symlink() for p in paths) or {p.name: sha(p.read_bytes()) for p in paths} != pins
            or profile_binding.HEADER != PREFIX_HEADER or profile_panel.LENGTHS != HISTORICAL_ROWS + (29,)
            or profile_repeat.CELLS != 198 or profile_pair_panel.CELLS != 18):
        raise ValueError("unverified prefix build overlay")
    return [*paths, Path(profile_overlap.__file__)]


def _version(short, wake, before, prefix):
    if prefix:
        return PREFIX_VERSION
    return BEFORE_VERSION if before else WAKE_VERSION if wake else SHORT_VERSION if short else VERSION


def validate(entry, hardware, *, short=False, wake=False, before=False, prefix=False, live=False):
    version = _version(short, wake, before, prefix)
    header = PREFIX_HEADER if prefix else HEADER
    build = PREFIX_BUILD if prefix else BUILD
    if live:
        from . import profile_live_service as service

        if not prefix or entry["panel"] in service.CLOSED:
            raise ValueError("unbound live panel")
        version, header, build = service.VERSION, service.binding.HEADER, service.panel.BUILD
    if (type(entry) is not dict or set(entry) != {"version", "header", "build", "panel", "device"}
            or entry["version"] != version
            or (prefix and (not before or entry["panel"] in PREVIOUS_BEFORE))
            or (before and (wake or entry["panel"] in PREVIOUS_WAKE))
            or ((wake or before) and (not short or entry["panel"] in PREVIOUS_SHORT))
            or entry["header"] != header
            or entry["build"] != build
            or (short and entry["panel"] in PREVIOUS_DUAL)
            or not DIGEST.fullmatch(entry["panel"]) or entry["panel"] in HISTORICAL
            or entry["device"] != hardware["device_sha256"] or not DIGEST.fullmatch(entry["device"])
            or hardware["gpu"] != "NVIDIA RTX A6000" or hardware["cc"] != "8.6"):
        raise ValueError("unbound profile trial")


@functools.lru_cache(maxsize=1)
def _regrade(root, digest, prefix=False):
    proof = profile_repeat.verify(root / "panel.zip", digest, root, spec_digest=PREFIX_BUILD if prefix else BUILD)
    if proof["receipt"] != digest or nominate(proof, prefix=prefix) != MODE:
        raise ValueError("profile nominee did not win locally")
    return proof["hardware"]


@functools.lru_cache(maxsize=1)
def _regrade_pair(root, digest):
    proof = profile_pair_panel.verify(root / "panel.zip", digest, root, spec_digest=PAIR_BUILD)
    mode = profile_pair_panel.MODE
    scores = proof["summary"][mode]
    if (proof["isolated_pick"] != mode or scores["wins"] != profile_pair_panel.CELLS
            or scores["ties"] or scores["losses"] or not scores["worst"] > 0):
        raise ValueError("paired MMQ candidate did not win locally")
    return proof["hardware"]


def bind(args, base, digest):
    """Only a measured local requalification can open this trial."""
    root = Path(args.state).parent / "screening"
    archive = root / "panel.zip"
    prefix = os.environ.get("IRONMULE_PROFILE_PREFIX")
    live = "IRONMULE_PROFILE_LIVE" in os.environ
    if ("profile_live" in base["runtime"] or live and not prefix
            or not live and {"IRONMULE_PROFILE_LIVE_STUDY", "IRONMULE_PROFILE_LIVE_TIP"}.intersection(os.environ)):
        raise ValueError("unassigned live receipt")
    if "paired_prefix" in base["runtime"] or prefix is not None and (
            prefix != PREFIX or os.environ.get("IRONMULE_PROFILE_BEFORE") != BEFORE
            or getattr(args, "action", None) == "learn" and time.time_ns() < PREFIX_AFTER_NS):
        raise ValueError("unbound or premature prefix trial")
    if prefix:
        from . import profile_overlap

        prefix_sources()
        advice = profile_overlap.advise()
        if not advice or advice["candidate"] != "paired-prefix":
            raise ValueError("missing historical prefix nomination")
    build = PREFIX_BUILD if prefix else BUILD
    if (not DIGEST.fullmatch(digest) or not live and (
            archive.is_symlink() or archive.stat().st_size > 32 << 20
            or sha(archive.read_bytes()) != digest or sha((root / "panel.json").read_bytes()) != build)
            or getattr(args, "layout_traces", None) is not None
            or any(key in base["runtime"] for key in ("width8", "width_search", "stagger_dispatch", "burst_counterprobe"))):
        raise ValueError("changed panel or conflicting CUDA protocol")
    hw = base["hardware"]
    short = os.environ.get("IRONMULE_PROFILE_SHORT")
    if short is not None and (short != SHORT_WAVE or "short_wave" in base["runtime"]
                              or short_advice(SHORT_HISTORY.read_bytes()) != short):
        raise ValueError("unbound short-wave scheduling")
    wake = os.environ.get("IRONMULE_PROFILE_WAKE")
    if wake is not None and (wake != FIFO_WAKE or short != SHORT_WAVE
                             or {"fifo_wake", "wake_costs"} & base["runtime"].keys()
                             or getattr(args, "action", None) == "learn" and time.time_ns() < WAKE_AFTER_NS):
        raise ValueError("unbound or premature FIFO wake trial")
    costs = wake_advice(WAVES.read_bytes(), SERVICE.read_bytes()) if wake else None
    before = os.environ.get("IRONMULE_PROFILE_BEFORE")
    if before is not None and (before != BEFORE or short != SHORT_WAVE or wake is not None
                               or {"before_send", "fifo_wake", "wake_costs"} & base["runtime"].keys()
                               or getattr(args, "action", None) == "learn" and time.time_ns() < BEFORE_AFTER_NS
                               or before_advice(TIMING.read_bytes(), WAKE_RESULT.read_bytes(),
                                                WAKE_WAVES.read_bytes()) != before):
        raise ValueError("unbound or premature pre-send trial")
    if live:
        from . import profile_live_service

        verified = profile_live_service.audit(root.parent, hw, digest, os.environ.get("IRONMULE_PROFILE_PAIR"))
        base["runtime"].update(**verified, short_wave=short, before_send=before, paired_prefix=prefix)
        return
    version = _version(short, wake, before, prefix)
    entry = {"version": version, "header": PREFIX_HEADER if prefix else HEADER, "panel": digest,
             "build": build, "device": hw["device_sha256"]}
    validate(entry, hw, short=bool(short), wake=bool(wake), before=bool(before), prefix=bool(prefix))
    if hw.get("arch") != "x86_64" or _regrade(root, digest, bool(prefix)) != {k: v for k, v in hw.items() if k != "arch"}:
        raise ValueError("device changed after isolation")
    pair_root = root.parent / "pair"
    pair_archive = pair_root / "panel.zip"
    pair = os.environ.get("IRONMULE_PROFILE_PAIR", "")
    if (not DIGEST.fullmatch(pair) or pair in HISTORICAL or pair == digest
            or (prefix and pair in PREVIOUS_BEFORE)
            or (short and pair in PREVIOUS_DUAL)
            or ((wake or before) and pair in PREVIOUS_SHORT) or (before and pair in PREVIOUS_WAKE)
            or pair_archive.is_symlink() or pair_archive.stat().st_size > 20 << 20
            or sha(pair_archive.read_bytes()) != pair
            or sha((pair_root / "panel.json").read_bytes()) != PAIR_BUILD
            or _regrade_pair(pair_root, pair) != _regrade(root, digest, bool(prefix))):
        raise ValueError("wrong paired MMQ panel or changed device")
    base["runtime"].update(profile_mmq=entry, profile_pair={"build": PAIR_BUILD, "panel": pair})
    if short:
        base["runtime"]["short_wave"] = short
    if wake:
        base["runtime"].update(fifo_wake=wake, wake_costs=costs)
    if before:
        base["runtime"]["before_send"] = before
    if prefix:
        base["runtime"]["paired_prefix"] = prefix


def _regroup_probe(engine, role):
    """Match the worker assignment only after verifying the frozen CUDA library."""
    from ironmule.ttft_policy import profile_regroup

    if role == "control":
        return False
    values = {k: os.environ.get("IRONMULE_MOE_" + k.upper()) for k in ("burst", "ordered", "gather")}
    if any(v not in ("0", "1") for v in values.values()) or values["gather"] != "0":
        raise ValueError("unbound direct MMQ scheduling plan")
    if not profile_regroup({k: int(v) for k, v in values.items()}):
        return False
    if type(engine.profile_regroups) is not int or engine.profile_regroups != 0:
        raise ValueError("stale direct regroup history")
    engine.enable_profile_regroup()
    return True


def _short_probe(engine, tokenizer, role, timings, *, clock=time.monotonic_ns):
    """Run the last two graded jobs together. Bind identities separately from clocks."""
    from ironmule.ggml_engine import Job
    from ironmule.ttft_policy import short_metrics

    from . import kernel_profile, paired_35b

    tasks, split = kernel_profile.panel(paired_35b.SEEDS[0])["tail2"]
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": task.prompt}],
               tokenize=True, add_generation_prompt=True, enable_thinking=False) for task in tasks]
    if (role not in ("control", "candidate") or split is not None or [len(p) for p in prompts] != [55, 26]
            or type(timings) is not list or timings):
        raise ValueError("unexpected short-wave tasks")
    engine._clear()
    before = engine.compact_rows
    steps = engine.profile_short_steps
    jobs = [Job(list(ids), task.limit) for task, ids in zip(tasks, prompts, strict=True)]
    start = clock()
    served = engine.run(jobs)
    stop = clock()
    if (len(served) != len(jobs) or any(a is not b for a, b in zip(served, jobs, strict=True))
            or engine._argmax_only is None or engine.full_fallback_rows
            or engine.compact_rows - before != sum(len(job.tokens) for job in jobs)
            or type(steps) is not int or type(engine.profile_short_steps) is not int
            or engine.profile_short_steps - steps != int(role == "candidate")
            or (role == "candidate" and jobs[1].first_ns >= jobs[0].first_ns)):
        raise ValueError("unconfirmed short-wave execution")
    answers = []
    for task, job in zip(tasks, jobs, strict=True):
        if (job.reused or not job.tokens or job.reason not in ("length", "eos")
                or not start < job.first_ns <= job.finished_ns <= stop
                or not task.grade(tokenizer.decode([t for t in job.tokens if not engine.eog(t)]))):
            raise ValueError("invalid short-wave output")
        answers.append(sha(encode([task.key, job.tokens, job.reason])))
    timings.extend([len(j.ids), j.first_ns - start, j.finished_ns - start] for j in reversed(jobs))
    short_metrics({"short_wave": timings})
    return answers


def challenge(engine, tokenizer, digest, *, staggered=None, short_wave=None, prefix_dispatch=None):
    """Add graded 2+14 and 7+9 completions to the direct screening fingerprint."""
    from ironmule.ggml_binary import loaded_objects
    from ironmule_product.ggml_bridge import _cuda_image

    from . import kernel_profile, paired_35b

    role, expected = os.environ["IRONMULE_J8_PROBE"].split("/")
    prefix = os.environ.get("IRONMULE_PROFILE_PREFIX")
    if prefix is not None and (
            prefix != PREFIX or short_wave is None or staggered is None
            or type(engine.profile_prefix_steps) is not int or engine.profile_prefix_steps
            or engine._profile_prefix is not False):
        raise ValueError("unbound direct prefix trial")
    split_candidate = bool(prefix) and role == "candidate"
    if ((prefix_dispatch is not None) != split_candidate
            or split_candidate and (type(prefix_dispatch) is not dict or prefix_dispatch)):
        raise ValueError("wrong prefix evidence destination")
    if (role not in ("control", "candidate") or not DIGEST.fullmatch(expected) or
            loaded_objects(engine.L.llama_cpp._lib).get("backend/CUDA") != expected):
        raise ValueError("wrong frozen library")
    image, loaded = _cuda_image(engine)
    marker = getattr(image, "ironmule_profile_mmq_sha256", None)
    calls = getattr(image, "ironmule_profile_mmq_calls", None)
    if not loaded or (marker is not None) != (role == "candidate") or (marker is None) != (calls is None):
        raise ValueError("unexpected profile exports")
    paired = getattr(image, "ironmule_profile_pair_calls", None)
    if (paired is None) != (marker is None):
        raise ValueError("unexpected paired profile exports")
    header = PREFIX_HEADER if prefix else HEADER
    if "IRONMULE_PROFILE_LIVE" in os.environ:
        from . import profile_live_binding as binding

        if not prefix or not DIGEST.fullmatch(os.environ["IRONMULE_PROFILE_LIVE"]):
            raise ValueError("unassigned live probe")
        binding.snapshot(image, candidate=split_candidate)
        header = binding.HEADER
    elif any(getattr(image, name, None) is not None for name in (
            "ironmule_profile_mmq_rows", "ironmule_profile_mmq_panel")):
        raise ValueError("live exports outside live probe")
    if marker is not None:
        paired.argtypes, paired.restype = [], ctypes.c_uint64
        copy_calls = paired()
        if not 0 < copy_calls < 2**63 or copy_calls % 39:
            raise ValueError("missing J16 execution on paired workloads")
        marker.argtypes, marker.restype = [], ctypes.c_char_p
        calls.argtypes, calls.restype = [], ctypes.c_uint64
        if marker() != header.encode("ascii"):
            raise ValueError("wrong J8 kernel")
    regroup = staggered is not None and _regroup_probe(engine, role)
    if split_candidate and not regroup:
        raise ValueError("prefix trial requires a no-gather burst plan")
    if short_wave is not None:
        if (staggered is None or os.environ.get("IRONMULE_PROFILE_SHORT") != SHORT_WAVE
                or os.environ.get("IRONMULE_MOE_ORDERED") != "0" or engine.profile_short_steps):
            raise ValueError("unbound direct short wave")
        if role == "candidate":
            engine.enable_profile_short()
            if split_candidate:
                engine.enable_profile_prefix()
    answers = []
    for seed, case in zip(paired_35b.SEEDS, ("2+14", "7+9"), strict=True):
        tasks, split = kernel_profile.panel(seed)[case]
        prompts = [tokenizer.apply_chat_template([{"role": "user", "content": task.prompt}],
                   tokenize=True, add_generation_prompt=True, enable_thinking=False) for task in tasks]
        engine._clear()
        before = calls() if calls is not None else 0
        kwargs = {"staggered": staggered} if staggered is not None else {}
        rows = kernel_profile._run(engine, tokenizer, tasks, split, prompts, **kwargs)
        if prefix and (type(engine.profile_prefix_steps) is not int or engine.profile_prefix_steps):
            raise ValueError("prefix credited outside the last two requests")
        if regroup:
            lengths = [len(ids) for ids in prompts[:split]]
            expected_regroups = int(split == 7 and 1 < len(set(lengths)) < len(lengths))
            if type(engine.profile_regroups) is not int or engine.profile_regroups != expected_regroups:
                raise ValueError("missing or unexpected staggered regroup")
        if paired is not None and paired() != copy_calls:
            raise ValueError("unexpected J16 submission on a staggered workload")
        if calls is not None:
            delta = calls() - before
            if not 0 < delta <= 39*len(tasks) or delta % 39:
                raise ValueError("missing J8 execution on staggered workloads")
        if len(rows) != 16 or not all(item["correct"] for item in rows):
            raise ValueError("incorrect staggered answer")
        answers.append(rows)
    if short_wave is not None:
        before = calls() if calls is not None else 0
        answers.append(_short_probe(engine, tokenizer, role, short_wave))
        if paired is not None:
            j8, j16 = calls() - before, paired() - copy_calls
            if j16 or j8 != 78:
                raise ValueError("unexpected short-wave MMQ dispatch")
        if prefix and (type(engine.profile_prefix_steps) is not int
                       or engine.profile_prefix_steps != int(split_candidate)):
            raise ValueError("unconfirmed direct prefix execution")
        if split_candidate:
            prefix_dispatch.update(steps=engine.profile_prefix_steps, j8=j8, j16=j16)
    return sha(encode([digest, answers]))
