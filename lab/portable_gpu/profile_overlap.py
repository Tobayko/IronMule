"""Diagnose short-prompt serialization and exercise an isolated CPU alternative.

The plan runs on fresh, independent recurrent streams only. This module has
no path to the live scheduler, the generation journal, or a rental.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import kernel_profile, paired_35b, paired_watch, profile_panel

HISTORY = (
    ("short", "4bc91620fb9c45cc2426480e10446f8e7a7672a60dea45d49101581c3004c8fe"),
    ("wake", "aa7ed82d79dda0951058df08574f0bb97970f1cbbb490d4e35f9451efac0e585"),
    ("before", "864e10161fd0a4801d0aa87681a24fef9d030bf8d917a3a21c948ce88ace17ae"),
)
CPU_REFERENCE = "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517"
RESULTS = Path(__file__).with_name("results")


def _diagnose(studies):
    """Require the same tradeoff on each host. Count each plan only once."""
    orders = losses = direct_passes = direct_misses = plans = 0
    archives = []
    for study in studies:
        if (
            study["sha256"] != paired_watch.MODEL_SHA256
            or study["hardware"]["gpu"] != "NVIDIA RTX A6000"
            or study["orders"] != ["A,B,AA", "B,A,AA"]
            or study["seeds"] != list(paired_35b.SEEDS)
            or study["columns"] != ["A", "B", "AA"]
            or study["artifact"] in archives
            or study["qualified_generations"] != 1
            or study["http_answers"] != 2544
            or [t["status"] for t in study["trials"]] != ["passed", "veto", "veto", "veto"]
        ):
            raise ValueError("unmatched short-prompt evidence")
        archives.append(study["artifact"])
        prior = losses
        for trial in study["trials"][1:]:
            if trial["short_dispatch"] != [[0, 1], [0, 1]] or len(trial["measurements"]) != 2:
                return None
            plans += 1
            missed = False
            for period in trial["measurements"]:
                tail = period["last2"]
                a, b, aa = tail["26_ttft_ms"]
                x, y, xx = tail["55_ttft_ms"]
                if not (b < min(a, aa) and y > max(x, xx) and b + y < min(a + x, aa + xx)):
                    return None
                orders += 1
                worse = max(b, y) > min(max(a, x), max(aa, xx))
                losses += worse
                missed |= worse
            probes = trial["short_probes"]

            def maxima(plan, probes=probes):
                times = [max(row[1] for row in p["timings"]) for p in probes if p["plan"] == plan]
                if len(times) != 2:
                    raise ValueError("missing direct repeat")
                return times

            if max(maxima(trial["strategy"])) <= min(maxima(probes[0]["plan"])):
                direct_passes += 1
                direct_misses += missed
        if prior == losses:
            return None
    if len(archives) < 2 or 2 * losses <= orders:
        return None
    return {
        "archives": archives,
        "plans": plans,
        "http_orders": orders,
        "maximum_losses": losses,
        "direct_max_passes": direct_passes,
        "failed_http_max_among_these": direct_misses,
        "candidate": "paired-prefix",
        "serving_authorized": False,
        "performance_evidence": False,
    }


def advise(folder=RESULTS):
    history = []
    for label, digest in HISTORY:
        data = (folder / f"rtx-a6000-{label}-35b-20261222.json").read_bytes()
        if sha(data) != digest:
            raise ValueError("short-prompt history changed")
        history.append(json.loads(data))
    return _diagnose(history)


def batches(prompts, capacity):
    """Exercise the same row construction as the isolated worker."""
    from ironmule.ggml_batch import paired_prefix_batches

    return paired_prefix_batches(prompts, capacity)


def _greedy(engine, prompts, mode):
    if (
        engine.gpu_layers
        or engine.seqs != 2
        or not engine.recurrent
        or engine.prefix_reuse
        or engine.shared
        or engine.speculate
        or engine.seq_ctx < max(map(len, prompts)) + 16
    ):
        raise ValueError("isolated recurrent CPU context required")
    if mode not in ("long-first", "short-first", "paired-prefix"):
        raise ValueError("unknown probe")
    engine._clear()
    tokens = [[], []]
    if mode == "paired-prefix":
        for seq, rows in enumerate(batches(prompts, engine.batch_cap)):
            (pick,) = engine._decode(rows)
            tokens[seq].append(pick)
    else:
        for seq in (1, 0) if mode == "long-first" else (0, 1):
            tokens[seq].append(engine._prefill(prompts[seq], seq))
    for _ in range(15):
        active = [s for s in (0, 1) if not engine.eog(tokens[s][-1])]
        if not active:
            break
        rows = [(tokens[s][-1], len(prompts[s]) + len(tokens[s]) - 1, s, True) for s in active]
        for s, pick in zip(active, engine._decode(rows), strict=True):
            tokens[s].append(pick)
    if not all(engine.eog(t[-1]) for t in tokens):
        raise ValueError("incomplete generation")
    return tokens


def probe(model):
    advice = advise()
    if not advice:
        raise ValueError("no repeatable short-prompt tradeoff")
    if os.environ.get("IRONMULE_GGML_GPU_LAYERS") != "0":
        raise ValueError("CPU only")
    from ironmule.ggml_engine import GPU_LAYERS, GgmlEngine
    from ironmule.gguf_tokenizer import GgufTokenizer

    digest = hashlib.sha256()
    with model.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != CPU_REFERENCE or GPU_LAYERS != "0":
        raise ValueError("wrong reference model or device")
    records = []
    modes = ["long-first", advice["candidate"], "short-first"]
    with (
        closing(GgufTokenizer(str(model))) as tokenizer,
        closing(
            GgmlEngine(
                str(model),
                seqs=2,
                seq_ctx=256,
                threads=2,
                speculate=False,
                kv_unified=False,
                flash_attn=True,
            )
        ) as engine,
    ):
        for seed in paired_35b.SEEDS:
            tasks = kernel_profile.panel(seed)["tail2"][0][::-1]
            prompts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": t.prompt}],
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for t in tasks
            ]
            if list(map(len, prompts)) != [26, 55]:
                raise ValueError("tokenizer drift")
            rows = [len(part) for part in batches(prompts, engine.batch_cap)]
            for order in (modes, [modes[1], modes[0], modes[2]]):
                outputs = [_greedy(engine, prompts, mode) for mode in order]
                if outputs[0] != outputs[1] or outputs[0] != outputs[2]:
                    raise ValueError("candidate changed the greedy continuation")
                if not all(
                    task.grade(tokenizer.decode(ids[:-1])) for task, ids in zip(tasks, outputs[0], strict=True)
                ):
                    raise ValueError("wrong reference answer")
                records.append(
                    {
                        "seed": seed,
                        "order": order,
                        "tokens": list(map(len, outputs[0])),
                        "prompts_sha256": sha(encode(prompts)),
                        "output_sha256": sha(encode(outputs[0])),
                    }
                )
    if any(a["output_sha256"] != b["output_sha256"] for a, b in zip(records[::2], records[1::2], strict=True)):
        raise ValueError("non-repeatable output")
    return {
        "advice": advice,
        "cpu_model_sha256": CPU_REFERENCE,
        "gpu_layers": 0,
        "records": records,
        "rows": rows,
        "outside_isolated_panel": sorted(set(rows).difference(profile_panel.LENGTHS)),
    }


def panel_sources(*, with_binding=False):
    """Generate the 11-grid panel and optionally its private native build overlay."""
    if type(with_binding) is not bool:
        raise ValueError("invalid binding request")
    templates = {
        "profile_panel.py": (
            "07b9fede717125d84011abbd761685893851ca623e118d98bdedf4123241802b",
            [
                (
                    "LENGTHS = (62, 110, 31, 26, 55, 60, 35, 30, 27, 52)",
                    ("# 29 is a proposed suffix, not part of the original trace.\n"
                    "LENGTHS = (62, 110, 31, 26, 55, 60, 35, 30, 27, 52, 29)"),
                )
            ],
        ),
        "profile_repeat.py": (
            "443c29c71428f81866c1b1e0c0c02008cfc59df0292e5383d44c6e0b692687dc",
            [
                ("len(frames.ORDERS) * 3 * 10", "len(frames.ORDERS) * 3 * 11"),
                ('len(spec["lengths"]) == 10', 'spec["lengths"] == [62, 110, 31, 26, 55, 60, 35, 30, 27, 52, 29]'),
            ],
        ),
    }
    if with_binding:
        # A ten-grid header is only valid for rollback in the new build.
        # No runtime, server or Watcher accepts the new digest here.
        prior = "98d01cfee900d0e5ed0d1196c7dbbef865d7b6611a77eaf419373d574535f330"
        unit = "b0e3ddac38d0cc87bfa38ede169426fa3a12fe77b1a467ac2097b9e20348364c"
        templates["profile_pair.py"] = (
            "46ed11026fedd40a67e988a30bef85352b100ced5f34e6105a9ccbf89f42d817",
            [("d137d31931bd1447209cc2dcc87a62212d8e4e72525db2e5c63402e15762846f",
              "bb23b9cf210dd26aca2c8e03518feacb16be0ffba6dd458aa5dae24d845b4263")],
        )
        templates["profile_binding.py"] = (
            "0a32ec89dc75e4228bfac8f531de97c97b3260082694c4ec4e2c9e2c9c36f551",
            [
                (prior, "aa54ef8e9fcfb202e04931825b7b6fc6d277d6179be6a5ca5ed14427981597b3"),
                ("_RETIRED = {", '_RETIRED = {\n    b"' + prior + '":\n        "' + unit + '",'),
            ],
        )
    sources = {}
    for name, (digest, edits) in templates.items():
        raw = Path(__file__).with_name(name).read_bytes()
        if sha(raw) != digest:
            raise ValueError("unexpected panel template")
        body = raw.decode()
        for old, new in edits:
            if body.count(old) != 1:
                raise ValueError("ambiguous panel edit")
            body = body.replace(old, new)
        sources[name] = body.encode()
    return sources


def prepare(model, directory=None, *, with_binding=False):
    """Build input for an isolated experiment only after exact CPU replay."""
    if type(with_binding) is not bool or (with_binding and directory is None):
        raise ValueError("private binding needs its own directory")
    result = probe(model)
    if directory is not None:
        if result["rows"] != [52, 29] or result["outside_isolated_panel"] != [29]:
            raise ValueError("unrecognized extension")
        sources = panel_sources(with_binding=with_binding)
        directory.mkdir(mode=0o700, exist_ok=False)
        dest = directory / "lab" / "portable_gpu"
        dest.mkdir(parents=True)
        for name, raw in sources.items():
            (dest / name).write_bytes(raw)
        result["isolated_sources"] = {name: sha(raw) for name, raw in sources.items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("--panel-dir", type=Path)
    dest.add_argument("--binding-dir", type=Path, help="include the pinned J8/J16 build overlay")
    args = parser.parse_args()
    result = prepare(args.model, args.binding_dir or args.panel_dir, with_binding=args.binding_dir is not None)
    print(json.dumps(result, allow_nan=False, sort_keys=True))
