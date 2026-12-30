"""Replay the Qwen3-32B paired HTTP studies. Read-only, with no path to serving or admission.

Keep identical-GGUF and different-weight AWQ results separate. Every cell must be present
exactly once in the declared order. Recompute the rates from wall time, the quality keys
from the workload and the paired summaries from all three repeats. Replaying a report
cannot verify the original clock or regrade text that the servers did not retain.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

from ironmule.factual_gate import cases
from ironmule_product import compare, compare_tokenizer
from lab.portable_gpu import fetch, fetch_awq, production_compare

WIDTHS = [1, 2, 4, 8, 16, 32]
PARAMETERS = dict(concurrency=WIDTHS, requests=8, max_tokens=32, context=2048, repeats=3, seed=2409712)
ENGINES = ("ironmule", "vllm")
DEPLOYMENTS = production_compare.DEPLOYMENTS
GGUF = fetch.MODELS["qwen3-32b"]
TOKENIZER = compare_tokenizer.TOKENIZERS["qwen3-32b"]
FILES = {**compare_tokenizer._QWEN_FILES, "config.json": TOKENIZER[2]}
TOKEN_HASH = hashlib.sha256(json.dumps(FILES, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def _unique(items):
    result = dict(items)
    require(len(items) == len(result), "duplicate JSON key")
    return result


def _scalar(value):
    v = float(value)
    require(math.isfinite(v), "invalid number")
    return v


def read(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(8 * 1024**2)
    require(len(raw) < 8 * 1024**2, "oversized report")
    return json.loads(raw, object_pairs_hook=_unique, parse_float=_scalar, parse_constant=_scalar)


def _same(actual, expected):
    # JSON's booleans and integral floats compare equal to integers in Python.
    return json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(expected, sort_keys=True, allow_nan=False)


# Frozen before the measurement, independent of both endpoints. Per repeat:
# rendered IDs including warmup, every prompt length, per-cell ID hashes without
# warmup and the timed lengths alone (the AWQ protocol omits grading lengths).
PROMPTS = (
    ("90eb29cbb6d21b35b9c9f71a5fc853865bb20ea19d190dfd7f15c1db6695ef18",
     "33c796c6a6e54e468f666f98eedfca4951c9273421b1840023bac0d6e6ee7a46",
     "46e658d11658e4be4a92513366f41c040f812682eae98ca0c2730a12b59a707e",
     "183a51defbc9d4215f41e9472870a9a461c9aa153111b40a1d3ae9a87277d0f7"),
    ("a0c068992ba3e3955eb52b93fd6a2594fe154f3a3d9c5400a9604471b56a7940",
     "45c530afad608c941dcaa8c45600942174373edced6946f0be236755568f2c6e",
     "d60b75334a4ab72ba41188033a1af4e9820e0ce3c304ffac3fe724cc0a0950d5",
     "183a51defbc9d4215f41e9472870a9a461c9aa153111b40a1d3ae9a87277d0f7"),
    ("4fbe9b8d4924baca62e0ad9860a1ad610f2e128ebe81f0c3c4ca3ad3aed85852",
     "b5b4b2d55376c57ac039134d87a2c8fa79f6ebc785f5d8536fd2816dbec8f968",
     "2bb414830d1601ede46600cff15b706fe4d5b3675c3b964557e1aac5831af41a",
     "183a51defbc9d4215f41e9472870a9a461c9aa153111b40a1d3ae9a87277d0f7"),
)


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def regenerate(tokenizer):
    """Optional independent reference. Reads only the pinned local tokenizer, never a model."""
    from types import SimpleNamespace

    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    root = Path(tokenizer)
    files = {f.name: f.read_bytes() for f in root.iterdir() if f.name in FILES}
    require({k: hashlib.sha256(v).hexdigest() for k, v in files.items()} == FILES, "unexpected tokenizer")
    tok = Tokenizer.from_str(files["tokenizer.json"].decode())
    template = json.loads(files["tokenizer_config.json"])["chat_template"]
    render = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                           extensions=["jinja2.ext.loopcontrols"]).from_string(template)

    def one(text):
        formatted = render.render(messages=compare.conversation(text), add_generation_prompt=True,
                                  enable_thinking=False)
        ids = tok.encode(formatted, add_special_tokens=False).ids
        return len(ids), _digest(ids)

    traces = []
    for rep in range(PARAMETERS["repeats"]):
        ids = [one(compare.WARMUP)[1]]
        counts, per_cell = [], []
        for timed, graded in compare.workloads(SimpleNamespace(**PARAMETERS), rep).values():
            jobs = [one(t) for t in timed]
            checks = [one(q.prompt) for q in graded]
            counts.append([[n for n, _ in jobs], [n for n, _ in checks]])
            per_cell.append([v for _, v in jobs + checks])
            ids.extend(per_cell[-1])
        traces.append((hashlib.sha256(bytes.fromhex("".join(ids))).hexdigest(), _digest(counts),
                       _digest(per_cell), _digest([perf for perf, _ in counts])))
    require(tuple(traces) == PROMPTS, "prompt contract drift")
    return tuple(traces)


def _check_inputs(rows, actors, key, native):
    # Agreement between both servers would also hold if both were fed the same wrong inputs.
    for rep, (_, lengths, digests, timed) in enumerate(PROMPTS):
        for name in actors:
            group = [r for r in rows if r["repeat"] == rep and r[key] == name]
            if native:
                require(_digest([r["prompt_ids_sha256"] for r in group]) == digests
                        and _digest([r["performance_prompt_tokens"] for r in group]) == timed,
                        "unexpected AWQ study trace")
            else:
                counts = [[r["performance_prompt_tokens"], r["quality"]["prompt_tokens"]] for r in group]
                require(_digest(counts) == lengths, "unexpected GGUF study trace")


def _check_protocol(report, native):
    p = report["protocol"]
    extra = ({"claim_scope", "ratio_order"} if native else
             {"engines", "id", "vllm_mode", "ttft_definition", "tpot_definition", "gap_definition", "runner_sha256"})
    require(set(p) == set(PARAMETERS) | extra | {"budget_seconds"}
            and type(p["budget_seconds"]) is int and 1200 <= p["budget_seconds"] <= (2600 if native else 3300)
            and type(report["elapsed_seconds"]) in (int, float), "invalid design or time budget")
    for k, wanted in PARAMETERS.items():
        require(_same(p[k], wanted), f"protocol mismatch: {k}")
    require(report["stage"] == "finished" and not report.get("failures") and "failure" not in report
            and "error_code" not in report and 0 < report["elapsed_seconds"] <= p["budget_seconds"],
            "unfinished or failed comparison")
    artifacts = report["artifacts"]
    if native:
        require(report["schema"] == production_compare.SCHEMA and report["status"] == "measured"
                and p["ratio_order"] == list(DEPLOYMENTS)
                and p["claim_scope"] == "deployment configurations with different weight files",
                "wrong deployment protocol")
        require(artifacts["gguf"] == dict(repo=GGUF[0], commit=GGUF[1], bytes=GGUF[3],
                                         sha256=GGUF[4], quantization="Q4_K_M")
                and artifacts["tokenizer"] == dict(repo=TOKENIZER[0], commit=TOKENIZER[1],
                                                   files=FILES, sha256=TOKEN_HASH),
                "GGUF or tokenizer manifest changed")
        awq = artifacts["awq"]
        require(all(awq[k] == v for k, v in fetch_awq._manifest().items())
                and awq["manifest_sha256"] == fetch_awq._manifest_digest()
                and awq["verified"] is True and awq["tokenizer_files_match"] is True,
                "AWQ manifest changed")
    else:
        require(report["schema"] == "ironmule.compare.v1" and report["status"] == "complete"
                and report["failures"] == [] and report["model"] == GGUF[2] and p["id"] == compare.PROTOCOL
                and p["engines"] == list(ENGINES) and p["vllm_mode"] == "default"
                and p["ttft_definition"] == compare.TTFT_DEFINITION
                and p["tpot_definition"] == compare.TPOT_DEFINITION
                and p["gap_definition"] == compare.GAP_DEFINITION and compare._sha256(p["runner_sha256"]),
                "wrong GGUF protocol")
        require(artifacts == dict(gguf_sha256=GGUF[4], tokenizer_sha256=TOKEN_HASH),
                "changed GGUF or tokenizer")


def same_device(uid, worker):
    """Match the full NVML UUID to the 16 raw CUDA bytes, or two identical study aliases."""
    if type(uid) is not str or type(worker) is not str:
        return False
    if re.fullmatch(r"GPU-ampere-[a-zA-Z0-9-]+", uid):
        return worker == uid
    if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uid):
        return False
    return worker == uid[4:].replace("-", "").lower()


def _arms(report, native, key, order):
    arms = report["deployments" if native else "arms"]
    require(_same([[a[key], a["repeat"]] for a in arms], order), "missing, reordered or duplicate arms")
    devices, implementations, machines, loaders, prompts = set(), set(), set(), set(), {}
    for arm in arms:
        ident = arm["identity"]
        engine = ENGINES[(DEPLOYMENTS if native else ENGINES).index(arm[key])]
        require(ident["engine"] == engine and ident["provider"] == "cuda" and ident["placement_verified"] is True
                and ident["device"] == report["device"] and report["device"].startswith("GPU-")
                and ident["tokenizer_sha256"] == TOKEN_HASH and ident["tokenizer_files"] == FILES, "unverified placement or tokenizer")
        devices.add(ident["device_name"])
        if engine == "ironmule":
            require(ident["autonomous"] is True and ident["serving_device"] == "gpu" and ident["version"],
                    "unverified autonomous serving")
            binding = ident["ggml"]
            require(binding["gguf_sha256"] == GGUF[4] and compare._sha256(binding["implementation"])
                    and type(binding["engine_version"]) is int and binding["engine_version"] > 0
                    and isinstance(binding["machine"], str) and binding["machine"]
                    and binding["provider"] == "cuda" and binding["gpu_layers"] > 0
                    and same_device(ident["device"], binding["cuda_uuid"]) and all(
                        binding[k] is None or compare._sha256(binding[k]) for k in ("kg_sha256", "w4_table_sha256")),
                    "unbound implementation or device")
            machines.add(binding["machine"])
            implementations.add((ident["version"], binding["implementation"], binding["engine_version"],
                                 binding["kg_sha256"], binding["w4_table_sha256"]))
        else:
            require(ident["version"] == "0.11.0", "changed vLLM release")
        if native and engine == "vllm":
            require("gguf_sha256" not in ident and ident["weight_format"] == "awq"
                    and ident["awq_manifest_sha256"] == fetch_awq._manifest_digest()
                    and ident["loaded_quantization"] in ("awq", "awq_marlin")
                    and ident["loaded_dtype"] in ("float16", "bfloat16", "float32"), "unverified AWQ loader")
            loaders.add((ident["loaded_quantization"], ident["loaded_dtype"]))
        else:
            require(ident["gguf_sha256"] == GGUF[4], "changed GGUF weight")
        proof = ({"verified": arm["prompt_ids_verified"], "digest": arm["prompt_token_digest"]}
                 if native else arm["tokenization"])
        digest, rep = proof["digest"], arm["repeat"]
        require(proof["verified"] is True and compare._sha256(digest) and prompts.setdefault(rep, digest) == digest,
                "unverified or unmatched rendered prompt IDs")
    require(len(devices) == len(implementations) == len(machines) == 1 and len(loaders) == int(native)
            and prompts == {i: row[0] for i, row in enumerate(PROMPTS)},
            "mixed runtime or unexpected prompt IDs")
    return dict(device=devices.pop(), implementation=list(implementations.pop()),
                machine_digest=hashlib.sha256(machines.pop().encode()).hexdigest(),
                vllm_loader=list(loaders.pop()) if native else ["gguf"],
                prompt_digests=list(prompts.values()))


def _row(row, native, rep, width):
    """Check all measured counts without synthesizing absent AWQ quality lengths."""
    n = max(width, PARAMETERS["requests"])
    seed = compare._workload_seed(PARAMETERS["seed"], rep, width)
    q = row["quality"]
    answers = q["answers"]
    require(answers.keys() == {c.key for c in cases(seed)} and len(answers) == 18
            and all(type(v) is bool for v in answers.values())
            and type(q["total"]) is int and q["total"] == len(answers)
            and type(q["passed"]) is int and q["passed"] == sum(answers.values()), "invalid holdout")
    gen, lengths, wall = row["generation"], row["performance_prompt_tokens"], row["wall_s"]
    require(type(row["requests"]) is int and row["requests"] == n == len(gen) == len(lengths)
            and type(gen) is list and type(lengths) is list
            and all(type(pair) is list and len(pair) == 2 for pair in gen)
            and all(type(p) is int and 0 < p <= PARAMETERS["context"] - 32 for p in lengths)
            and all(type(t) is int and 0 < t <= 32 and stop in ("stop", "length")
                    and (t == 32 or stop == "stop") for t, stop in gen), "invalid output work")
    total = sum(t for t, _ in gen)
    fields = ("wall_s", "tokens_per_second", "requests_per_second", "ttft_median_ms", "ttft_p95_ms")
    require(all(type(row[k]) in (float, int) and 0 < row[k] < math.inf for k in fields)
            and row["ttft_median_ms"] <= row["ttft_p95_ms"] <= wall * 1000
            and type(row["completion_tokens"]) is int and row["completion_tokens"] == total
            and row["tokens_per_second"] == total / wall and row["requests_per_second"] == n / wall,
            "inconsistent rate or latency")
    if native:
        require(row["request_id_prefix"] == f'qwen3-{PARAMETERS["seed"]}-{rep}-{width}'
                and len(row["prompt_ids_sha256"]) == n + 18
                and all(compare._sha256(s) for s in row["prompt_ids_sha256"]), "invalid deployment trace")
    else:
        require(compare._valid_measurement(row, PARAMETERS), "invalid GGUF row")
        for span, first, longest in zip(row["visible_span_ms"], row["first_gap_ms"], row["max_gap_ms"], strict=True):
            require((span is first is longest is None) or (
                all(type(t) in (float, int) for t in (span, first, longest))
                and 0 < first <= longest <= span <= wall * 1000
                and (first == longest or first + longest <= span or math.isclose(first + longest, span))),
                "impossible streaming interval")
        for expected in (compare._tpot_metrics(row["visible_span_ms"], gen),
                         compare._gap_metrics(row["first_gap_ms"], row["max_gap_ms"], row["visible_span_ms"])):
            require(all(_same(row[k], v) for k, v in expected.items()), "inconsistent streaming metric")
        require(all(len(row[k]) == n for k in ("visible_span_ms", "first_gap_ms", "max_gap_ms")),
                "incomplete streaming arrays")


def _metrics(rows):
    result = {k: median(r[k] for r in rows) for k in (
        "tokens_per_second", "requests_per_second", "ttft_median_ms", "ttft_p95_ms")}
    rates = [r["tokens_per_second"] for r in rows]
    return dict(result, min_tps=min(rates), max_tps=max(rates),
                correct=sum(r["quality"]["passed"] for r in rows),
                graded=sum(r["quality"]["total"] for r in rows))


def _paired(a, b):
    matched = a["generation"] == b["generation"]
    ours, theirs = (r["quality"]["answers"] for r in (a, b))
    return dict(equal_work=matched, paired_tps=a["tokens_per_second"] / b["tokens_per_second"],
                lost=sum(theirs[k] and not ours[k] for k in ours),
                gained=sum(ours[k] and not theirs[k] for k in ours))


def _normalized(obj):
    # Serialized mappings may reorder answer keys. Compare identities, keeping every occurrence.
    if isinstance(obj, dict):
        return {k: sorted(v) if k in ("lost_answers", "gained_answers") and isinstance(v, list) else _normalized(v)
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalized(v) for v in obj]
    return obj


def audit(report):
    """Raise for broken evidence. An accurately reported slowdown is a valid observation."""
    native = report["schema"] == production_compare.SCHEMA
    _check_protocol(report, native)
    actors, key = (DEPLOYMENTS, "deployment") if native else (ENGINES, "engine")
    order = [[name, rep] for rep in range(3) for name in actors[::1 if rep % 2 == 0 else -1]]
    identity = _arms(report, native, key, order)
    rows = report["measurements" if native else "runs"]
    require(_same([[r[key], r["repeat"], r["concurrency"]] for r in rows],
                  [[*arm, w] for arm in order for w in WIDTHS]), "missing, reordered or duplicate timings")
    for row in rows:
        _row(row, native, row["repeat"], row["concurrency"])
    _check_inputs(rows, actors, key, native)
    require(sum(r["wall_s"] for r in rows) <= report["elapsed_seconds"] + .001, "impossible wall time")
    if native:
        pairs = production_compare.summarize(report)
        require(len(pairs) == 18 and _same(_normalized(pairs), _normalized(report["pairs"])),
                "unverified deployment pair")
        require(set(report["by_concurrency"]) == set(map(str, WIDTHS)), "missing deployment summary")
    else:
        verdict = compare.evaluate(report)
        require(len(verdict["comparisons"]) == 18 and _same(_normalized(verdict), _normalized(report["verdict"])),
                "inconsistent GGUF verdict")
    loads = {}
    for w in WIDTHS:
        left, right = ([r for r in rows if r[key] == name and r["concurrency"] == w] for name in actors)
        pairs = []
        for a, b in zip(left, right, strict=True):
            require(a["performance_prompt_tokens"] == b["performance_prompt_tokens"]
                    and (a["prompt_ids_sha256"] == b["prompt_ids_sha256"] if native else
                         a["quality"]["prompt_tokens"] == b["quality"]["prompt_tokens"]),
                    "unmatched prompts")
            pairs.append(_paired(a, b))
        equal = sum(p["equal_work"] for p in pairs)
        if native:
            digest = report["by_concurrency"][str(w)]
            ratios = {k + "_ratio": median(a[k] / b[k] for a, b in zip(left, right, strict=True))
                      for k in ("requests_per_second", "tokens_per_second", "ttft_p95_ms")}
            ratios["ttft_p95_ratio"] = ratios.pop("ttft_p95_ms_ratio")
            require(_same(digest, dict(paired_repeats=3, equal_output_work_repeats=equal,
                                      median_pair_ratios=ratios, quality_total=54, quality_correct={
                                          name: _metrics(group)["correct"]
                                          for name, group in zip(actors, (left, right), strict=True)})),
                    "wrong deployment medians")
        loads[str(w)] = dict(ironmule=_metrics(left), vllm=_metrics(right), equal_work_repeats=equal,
                             median_paired_tps_ratio=median(p["paired_tps"] for p in pairs) if equal == 3 else None,
                             lost=sum(p["lost"] for p in pairs), gained=sum(p["gained"] for p in pairs))
    return dict(identity=identity, scope="different-weights" if native else "same-gguf", loads=loads,
                verdict=None if native else verdict["status"], admission=False)


def together(gguf, awq):
    a, b = audit(gguf), audit(awq)
    require(a["scope"] == "same-gguf" and b["scope"] == "different-weights"
            and gguf["device"] == awq["device"] and all(
                a["identity"][k] == b["identity"][k] for k in ("device", "implementation", "machine_digest", "prompt_digests")),
            "the two studies used different hardware, builds or prompts")
    for row, other in zip(gguf["runs"], awq["measurements"], strict=True):
        require(row["performance_prompt_tokens"] == other["performance_prompt_tokens"],
                "the studies served different prompt lengths")
    return {"gguf": a, "awq": b}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Single report or same-GGUF file for a two-study replay")
    parser.add_argument("--awq", type=Path, help="Additionally check the native deployment in the same session")
    parser.add_argument("--tokenizer", type=Path, help="Recompute the workload contract from local Qwen tokenizer files")
    args = parser.parse_args()
    if args.tokenizer:
        regenerate(args.tokenizer)
    report = read(args.report)
    result = together(report, read(args.awq)) if args.awq else audit(report)
    print(json.dumps(result, indent=2, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
