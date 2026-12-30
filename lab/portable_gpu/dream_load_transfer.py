"""Cross-device forecasting on complete archived IronMule HTTP sweeps.

There is no GPU launcher or serving decision here. The estimator accepts
two rates. The reviewer binds those anchors to a complete, paired report
only after a separate run has frozen the forecasts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

from lab.portable_gpu import paired_audit, paired_memory

ROOT = Path(__file__).resolve().parents[2]
TRAIN = {
    "evidence/comparison/qwen3-32b-l40s-20261118.json": "0bfffc7afb473c014028531bb02255d098efcf0f240304f2e5f6003fad34a380",
    "evidence/comparison/qwen3-32b-l40s-native-awq-20261118.json": "f67d1b64d9890436345ed09632ee8ae540aef1ed229d120c08c6e71a773865c7",
    "lab/pk1/results/a100-ironmule-http-20261211-base.jsonl": "09feb9d7dee7b224880039c2fbce06248130902a48350e69429ddd6c752f2db4",
    "lab/pk1/results/a100-ironmule-http-20261211-fast.jsonl": "d1795fe25ec27e5a09b53583f88a2fe9b35a243311e65dc29fc0450aa3176c4d",
    "lab/pk1/results/a100-ironmule-http-20261211-steady.jsonl": "473a9fa0a573aa24c53b0e6bba66af2d7baede6dad84b19cf376b573c7425558",
    "lab/pk1/results/a100-ironmule-http-20261211-tuned.jsonl": "12c66a9c741df1973d7e45f93cc1c013b9e2980b66450857828592796c715694",
    "lab/pk1/results/a100-ironmule-http-20261212-balanced.jsonl": "0ead22d3dda3b80716179d2fa97bce150ec3cce10beba5fa08d6a53dbb6de09c",
    "lab/pk1/results/a100-ironmule-http-20261212-base.jsonl": "71dc6a18801420efb569ab62d0b9b7800343fe30544637fbef243302bcbc18b9",
    "lab/pk1/results/a100-ironmule-http-20261212-chat.jsonl": "62dfd17dd21ad549e5f08a934c36ea21a4e8feabd86c38f3deedaf90b8efcd90",
    "lab/pk1/results/a100-ironmule-http-20261212-full.jsonl": "33b07b13d4616704ab4b81006e37757f187ce246d4547f735107516fbecfe4fa",
    "lab/pk1/results/a100-ironmule-http-20261212-mix.jsonl": "3191149bbf94ce21a3b8f4a270cb55d38a5f7abba0e942997873798506615433",
    "lab/pk1/results/a100-ironmule-http-20261212-rotate.jsonl": "5d8372b616f29488b7335cc73afed3560685dfb13a9cc472387ebd80818944f0",
    "lab/pk1/results/a100-ironmule-http-20261212-short.jsonl": "0bc03b9a938944517665882446cea6d62a6a92cdc4fa0f4082cac6ef93cc4fa7",
    "lab/pk1/results/a100-ironmule-http-20261212-swift.jsonl": "a4da938adcfe4073e5957235052896ed38412e5b41c9cf71efeb0dd4e677829d",
}
TARGETS = (2, 4, 8, 16)
SIMPLE = ("nearest", "capped", "geometric", "amdahl")
LEARNED = ("a100", "l40s", "transfer")
PLAN = "66ec7cf71d6931d4c4a6c900817b85f1be341f416c5f6913294bfd86b35b62fe"


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _positive(x):
    return type(x) in (float, int) and 1e-12 <= x <= 1e9


def _digest(obj):
    raw = json.dumps(
        obj, sort_keys=True, allow_nan=False, ensure_ascii=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def _same_size(row, w):
    n = max(8, w)
    _require(
        row["generation"] == [[32, "length"]] * n, "unequal or truncated output work"
    )
    return n * 32


def _history(source):
    raw = (ROOT / source).read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == TRAIN[source], "history changed")
    old = source.endswith(".jsonl")
    if old:
        rows = [json.loads(line) for line in raw.splitlines()]
    else:
        study = json.loads(raw)
        a = study["artifacts"]
        native = study["status"] == "measured"
        _require(
            study["status"] in ("complete", "measured")
            and (a["gguf"]["sha256"] if native else a["gguf_sha256"])
            == paired_audit.GGUF[4]
            and (a["tokenizer"]["sha256"] if native else a["tokenizer_sha256"])
            == paired_audit.TOKEN_HASH,
            "source weights or tokenizer",
        )
        rows = [
            r
            for r in study["measurements" if native else "runs"]
            if r["deployment" if native else "engine"]
            == ("ironmule_gguf" if native else "ironmule")
        ]
    schedule = [(i, w) for i in range(3) for w in (1, 8, 32)]
    curves = [{} for _ in range(3)]
    missed = 0
    for row, (i, w) in zip(rows, schedule, strict=True):
        _require(
            row["repeat"] == i and row["width" if old else "concurrency"] == w,
            "source order",
        )
        n = _same_size(row, w)
        rate = row["tok_s" if old else "tokens_per_second"]
        wall = row["wall_s"]
        _require(_positive(rate) and _positive(wall), "invalid observation")
        if old:
            # PK1 rounded wall to three decimals, rate to two. Their
            # rounding intervals must admit the same exact token count.
            _require(
                row["engine"] == "ironmule"
                and row["tokens"] == n
                and (rate - 0.005) * (wall - 0.0005)
                <= n
                <= (rate + 0.005) * (wall + 0.0005)
                and len(row["prompt_lengths"]) == n // 32
                and sum(row["prompt_lengths"]) == row["prompt_tokens"]
                and row["quality"] == f"{18 - len(row['missed'])}/18",
                "PK1 observations disagree",
            )
            missed += len(row["missed"])
        else:
            q = row["quality"]
            _require(
                row["completion_tokens"] == n
                and rate == n / wall
                and q["total"] == len(q["answers"]) == 18
                and q["passed"] == sum(q["answers"].values()),
                "L40S observations disagree",
            )
            missed += 18 - q["passed"]
        curves[i][w] = rate
    return curves, missed


def fit():
    """Equal class weight even with more profiles from one card family."""
    per_class = {"a100": [], "l40s": []}
    missed = {"a100": 0, "l40s": 0}
    panels = {}
    for source in sorted(TRAIN):
        family = "a100" if source.endswith(".jsonl") else "l40s"
        curves, lost = _history(source)
        missed[family] += lost
        _require(all(c[1] < c[32] for c in curves), "degenerate anchor")
        fraction = statistics.median(
            math.log(c[8] / c[1]) / math.log(c[32] / c[1]) for c in curves
        )
        fraction = round(fraction, 12)
        per_class[family].append(fraction)
        panels[source] = fraction
    baselines = {
        family: statistics.median(values) for family, values in per_class.items()
    }
    baselines["transfer"] = statistics.median(baselines.values())
    return {
        "panels": panels,
        "fractions": baselines,
        "missed": missed,
        "graded": {name: len(vals) * 9 * 18 for name, vals in per_class.items()},
        "inputs_sha256": _digest(TRAIN),
    }


def _rates(method, low, high, fractions):
    # Amdahl is a separate two-point approximation to concurrency scaling,
    # never evidence of a physical limit or a serialized request fraction.
    serial = max(0, min(1, (32 * low / high - 1) / 31))
    estimates = {}
    for w in TARGETS:
        level = math.log2(w)
        if method == "nearest":
            guess = low if level < 2.5 else high
        elif method == "capped":
            guess = min(w * low, high)
        elif method == "amdahl":
            guess = low * w / (1 + serial * (w - 1))
        else:
            hinge = 0.6 if method == "geometric" else fractions[method]
            progress = (
                hinge * level / 3
                if level <= 3
                else hinge + (1 - hinge) * (level - 3) / 2
            )
            guess = low * math.exp(progress * math.log(high / low))
        _require(_positive(guess), "invalid forecast")
        estimates[str(w)] = round(guess, 10)
    return estimates


def forecast(inputs, history):
    """The target interface admits exactly two scalars, without access to the report."""
    _require(
        type(inputs) is dict
        and set(inputs) == {"1", "32"}
        and all(_positive(v) for v in inputs.values()),
        "expected two endpoint rates only",
    )
    forecasts = {}
    for method in SIMPLE + LEARNED:
        start = time.process_time()
        forecasts[method] = _rates(
            method, inputs["1"], inputs["32"], history["fractions"]
        )
        _require(time.process_time() - start < 1.0, "forecast exceeded CPU budget")
    return {
        "schema": "ironmule.load-transfer.prediction/1",
        "study": PLAN,
        "history": history,
        "anchors": dict(inputs),
        "forecasts": forecasts,
        "admission": False,
        "g2": False,
    }


def _loss(errors):
    values = [e["absolute_log_ratio"] for e in errors]
    percentages = [abs(e["signed_percent"]) for e in errors]
    return {
        "n": len(values),
        "mean_abs_log": statistics.fmean(values),
        "mean_abs_pct": statistics.fmean(percentages),
        "max_abs_pct": max(percentages),
    }


def anchors(report, calibration):
    """Allow only the complete original A40 protocol and the specified work."""
    paired_memory.verify(calibration, report, require_repeatable=True)
    _require(calibration["device"] == "NVIDIA A40", "unexpected target hardware")
    rows = [r for r in report["runs"] if r["engine"] == "ironmule"]
    for row in rows:
        _same_size(row, row["concurrency"])
    return {
        str(r["concurrency"]): r["tokens_per_second"]
        for r in rows
        if r["repeat"] == 0 and r["concurrency"] in (1, 32)
    }


def evaluate(report, calibration, prediction, digest):
    """Rebuild the frozen forecast, then and only then score all twelve cells."""
    _require(_digest(prediction) == digest, "changed prediction")
    source = anchors(report, calibration)
    _require(_digest(forecast(source, fit())) == digest, "prediction mismatch")
    rows = [
        r
        for r in report["runs"]
        if r["engine"] == "ironmule" and r["concurrency"] in TARGETS
    ]
    _require(
        [(r["repeat"], r["concurrency"]) for r in rows]
        == [(i, w) for i in range(3) for w in TARGETS],
        "missing target",
    )
    trials = {}
    for method, expected in prediction["forecasts"].items():
        errors = []
        for r in rows:
            w = r["concurrency"]
            actual = r["tokens_per_second"]
            guess = expected[str(w)]
            errors.append(
                {
                    "repeat": r["repeat"],
                    "width": w,
                    "measured": actual,
                    "predicted": guess,
                    "signed_percent": 100 * (guess / actual - 1),
                    "absolute_log_ratio": abs(math.log(guess / actual)),
                }
            )
        trials[method] = {
            "all": _loss(errors),
            "later": _loss(errors[4:]),
            "unseen_widths": _loss([e for e in errors if e["width"] != 8]),
            "observations": errors,
        }
    controls = {
        p: min(SIMPLE, key=lambda m: trials[m][p]["mean_abs_log"])
        for p in ("all", "later")
    }
    wins = all(
        trials["transfer"][p]["mean_abs_log"] < trials[m][p]["mean_abs_log"]
        for p, m in controls.items()
    )
    return {
        "schema": "ironmule.load-transfer.assessment/1",
        "prediction": digest,
        "records": _digest([calibration, report]),
        "trials": trials,
        "best_simple_in_hindsight": controls,
        "beats_controls": wins,
        "admission": False,
        "g2": False,
        "recommendation": "test_on_another_device" if wins else "reject_transfer",
        "evidence": "offline, one target GPU, two local anchor batches per method",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("fit")
    for mode in ("anchors", "forecast", "score"):
        current = sub.add_parser(mode)
        if mode in ("anchors", "score"):
            current.add_argument("calibration", type=Path)
            current.add_argument("gguf", type=Path)
        if mode == "forecast":
            current.add_argument("inputs", type=Path)
        if mode == "score":
            current.add_argument("sealed", type=Path)
            current.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.action == "fit":
        result = fit()
    elif args.action == "forecast":
        result = forecast(paired_audit.read(args.inputs), fit())
    else:
        calibration, gguf = map(paired_audit.read, (args.calibration, args.gguf))
        if args.action == "anchors":
            result = anchors(gguf, calibration)
        else:
            result = evaluate(
                gguf, calibration, paired_audit.read(args.sealed), args.sha256
            )
    print(
        json.dumps(
            result,
            allow_nan=False,
            sort_keys=True,
            ensure_ascii=True,
            separators=(",", ":"),
        ),
        end="",
    )


if __name__ == "__main__":
    main()
