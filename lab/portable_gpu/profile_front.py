"""Attribute mixed HTTP losses to the 16-request wave and the final two.

Comparisons stay within one trial and request order. Keep the same faster
mixed control for both time differences. The resulting proposal only
chooses which decode geometries to screen against the local parent.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import zipfile
from pathlib import Path

from ironmule import experience
from ironmule._experience_store import encode, sha

from . import generation_bundle, paired_35b, paired_watch, profile_overlap

KIND = "dream.mixed-waves.v1"
WAVES = (
    "685472ab55f137ea7e600deb6b90c594622bbeaa3a1d0755fcf62b3b35bd097a",
    "c6cd068ec3402f5c32cda7286a4184751399b681ab0cf0ee05f424e069e37ec4",
    "a5e524528f4d2c5c33b16057951f2d40ccf12a6188b74f3db9a12d6ce92cb3f6",
)
ARMS = ("A", "B", "AA")


def _need(condition, reason):
    if not condition:
        raise ValueError(f"unverified mixed history ({reason})")


def _time(value):
    _need(
        type(value) in (float, int) and math.isfinite(value) and 0 < value < 1e6,
        "timing",
    )
    return value


def _match(raw, service):
    """Check all three releases and nine vetoes from the original observations."""
    _need(sha(raw) == service["artifact"], "archive")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = sorted(p for p in z.namelist() if p.endswith("/archive.json"))
        _need(len(set(names)) == len(names) == 4, "trials")
        for name, trial in zip(names, service["trials"], strict=True):
            obj = json.loads(z.read(name), object_pairs_hook=paired_watch._unique_pairs)
            verdict = paired_watch.judge(obj)
            _need(
                verdict["status"] == trial["status"]
                and (
                    trial["status"] == "passed"
                    or (
                        verdict["reasons"] == trial["reasons"]
                        and encode(obj["scope"]["strategy"])
                        == encode(trial["strategy"])
                    )
                ),
                "watcher",
            )
            for rnd, expected, order in zip(
                obj["rounds"], trial["measurements"], paired_watch.ORDERS, strict=True
            ):
                _need(tuple(a["name"] for a in rnd["arms"]) == order, "arm order")
                for arm in rnd["arms"]:
                    i = ARMS.index(arm["name"])
                    front, tail = arm["result"]["quality_waves"]
                    for key, subset in (
                        ("mixed", [front, tail]),
                        ("first16", [front]),
                        ("last2", [tail]),
                    ):
                        actual = paired_35b._metrics(subset)
                        _need(
                            actual["accuracy"] == 1
                            and all(
                                actual[k] == expected[key][k][i]
                                for k in actual
                                if k != "accuracy"
                            ),
                            "HTTP metrics",
                        )
                    for request, tokens in zip(tail["requests"], (55, 26), strict=True):
                        _need(
                            request["prompt_tokens"] == tokens
                            and all(
                                request[k] == expected["last2"][f"{tokens}_{k}"][i]
                                for k in ("ttft_ms", "latency_ms")
                            ),
                            "tail identity",
                        )


def _period(period, observations):
    arms = []
    _need(set(observations) == set(ARMS), "arms")
    for i, arm in enumerate(ARMS):
        waves = observations[arm]
        _need(len(waves) == 16, "wave count")
        for key, row, width, tokens in (
            ("first16", waves[-2], 16, 62),
            ("last2", waves[-1], 2, 9),
        ):
            metrics = period[key]
            _need(
                row[0] == width
                and 0 < _time(row[6]) <= _time(row[7]) <= _time(row[8])
                and [row[6], row[7], row[8]]
                == [
                    metrics[k][i]
                    for k in ("ttft_p50_ms", "ttft_p95_ms", "latency_p95_ms")
                ]
                and math.isclose(
                    _time(metrics["output_tps"][i]) * row[8],
                    1000 * tokens,
                    rel_tol=1e-12,
                ),
                "wave metrics",
            )
        front, tail = waves[-2:]
        total = front[8] + tail[8]
        _need(
            math.isclose(
                _time(period["mixed"]["output_tps"][i]) * total, 71000, rel_tol=1e-12
            ),
            "pooled throughput",
        )
        arms.append((front[8], tail[8], front[7], total))
    a, b, aa = arms
    idx = 0 if a[-1] <= aa[-1] else 2
    control = arms[idx]
    first, last, ttft, total = (x - y for x, y in zip(b, control, strict=True))
    _need(math.isclose(first + last, total, abs_tol=1e-9), "unbalanced times")
    t = period["last2"]
    median = [
        (_time(x) + _time(y)) / 2
        for x, y in zip(t["55_ttft_ms"], t["26_ttft_ms"], strict=True)
    ]
    maximum = [max(x, y) for x, y in zip(t["55_ttft_ms"], t["26_ttft_ms"], strict=True)]
    return {
        "control": ARMS[idx],
        "mixed_ms": total,
        "first16_ms": first,
        "last2_ms": last,
        "last_first_token_ms": ttft,
        "after_last_first_token_ms": first - ttft,
        "first16_slower": b[0] > min(a[0], aa[0]),
        "first16_strict": b[0] < min(a[0], aa[0]),
        "tail_median_improved": median[1] < min(median[0], median[2]),
        "tail_max_regressed": maximum[1] > min(maximum[0], maximum[2]),
    }


def _decision(rows):
    losses = [row for row in rows if row["mixed_ms"] > 0]
    dominant = sum(r["first16_ms"] > r["last2_ms"] for r in losses)
    net = math.fsum(r["mixed_ms"] for r in losses)
    front = math.fsum(r["first16_ms"] for r in losses)
    tail = math.fsum(r["last2_ms"] for r in losses)
    # Use only the zero-wait pre-send protocol that is retained by prefix-v1.
    # Earlier hardware contributes diagnostics, never a service setting.
    anchors = []
    for index in range(1, 4):
        repeated = [r for r in rows if r["study"] == "before" and r["trial"] == index]
        if len(repeated) == 2 and all(
            r["first16_strict"] and r["mixed_ms"] < 0 for r in repeated
        ):
            anchors.append(repeated[0]["plan"])
    proposal = None
    if dominant * 2 > len(losses) and front > tail and len(anchors) == 1:
        plan = anchors[0]
        if (
            plan["rows"] == 2
            and plan["burst"] == 1
            and plan["stripe"] in (8, 32)
            and not any(
                plan[k] for k in ("graph", "gather", "ordered", "tile", "triple")
            )
        ):
            proposal = {
                "stripe": plan["stripe"],
                "packed": plan["packed"],
                "rows": [1, 4],
            }
    return {
        "losses": len(losses),
        "front_dominant": dominant,
        "net_ms": net,
        "first16_ms": front,
        "last2_ms": tail,
        "tail_max_losses": sum(r["tail_max_regressed"] for r in rows),
        "proposal": proposal,
    }


def analyze(folder=profile_overlap.RESULTS, *, archives=None):
    rows = []
    history = []
    if archives is not None:
        _need(len(archives) == 3, "archive count")
    for at, ((label, pin), wave_pin) in enumerate(
        zip(profile_overlap.HISTORY, WAVES, strict=True)
    ):
        raw = []
        for kind, digest in (("35b", pin), ("waves", wave_pin)):
            file = folder / f"rtx-a6000-{label}-{kind}-20261222.json"
            data = generation_bundle._read(file, 1 << 20)
            _need(sha(data) == digest, "history digest")
            raw.append(json.loads(data, object_pairs_hook=paired_watch._unique_pairs))
        service, waves = raw
        _need(
            service["artifact"] == waves["source"]
            and tuple(waves["arms"]) == ARMS
            and len(waves["trials"]) == len(service["trials"]) == 4
            and waves["columns"][6:9] == ["median_ms", "last_ms", "elapsed_ms"],
            "provenance",
        )
        history.append(service)
        if archives is not None:
            _match(generation_bundle._read(archives[at], 8 << 20), service)
        for index, (trial, frames) in enumerate(
            zip(service["trials"], waves["trials"], strict=True)
        ):
            _need(
                trial["correct"] == 636
                and len(frames) == len(trial["measurements"]) == 2,
                "completeness",
            )
            for order, period, observations in zip(
                service["orders"], trial["measurements"], frames, strict=True
            ):
                if not index:
                    continue
                rows.append(
                    dict(
                        study=label,
                        trial=index,
                        order=order,
                        plan=trial["strategy"],
                        **_period(period, observations),
                    )
                )
    _need(
        profile_overlap._diagnose(history) and len(rows) == 18, "short-prompt tradeoff"
    )
    return {
        "kind": KIND,
        "archives": [h["artifact"] for h in history],
        "comparisons": rows,
        "summary": _decision(rows),
        "serving_authorized": False,
        "g2": False,
    }


def nomination():
    """Only an instruction to measure two more plans, never to assign a worker."""
    from ironmule import ttft_policy

    report = analyze()
    advice = {"report": sha(encode(report)), "proposal": report["summary"]["proposal"]}
    _need(sha(encode(advice)) == ttft_policy.MIXED_DECODE_SHA, "unknown nomination")
    return advice


def require_search(scope, champion, screen, history):
    """Fail before the isolated run if any added probe was absent or the parent changed."""
    from ironmule import ttft_policy

    from . import mmvq_check, profile_watch

    runtime = scope["runtime"]
    _need(
        runtime.get("paired_prefix") == ttft_policy.PREFIX
        and runtime.get("mmvq_oracle") == mmvq_check.VERSION
        and encode(runtime["mixed_decode"]) == encode(nomination())
        and champion
        and "strategy" not in champion
        and encode(runtime) == encode(champion["runtime"])
        and encode(scope["hardware"]) == encode(champion["hardware"])
        and profile_watch.assigned(scope)
        and not mmvq_check.required(scope),
        "qualified parent or profile",
    )
    ttft_policy.validate_screen(screen, scope["strategy"], champion, history=history)
    advice = runtime["mixed_decode"]["proposal"]
    _need(
        encode(screen["feedback"]["mixed_decode"]) == encode(runtime["mixed_decode"]),
        "screen binding",
    )
    reference = screen["rows"][0]["sample"]
    for width in advice["rows"]:
        probes = [row for row in screen["rows"] if row["plan"]["rows"] == width]
        _need(
            probes
            and all(
                row["plan"]["stripe"] == advice["stripe"]
                and row["plan"]["packed"] == advice["packed"]
                and ttft_policy._matching(row, reference)
                for row in probes
            ),
            "missing or unmatched decode probe",
        )


def verify(archive, origin):
    """The journal rechecks both isolation and in-service execution."""
    from . import profile_scalar

    check_receipt(archive, origin)
    if "mixed_decode" in archive["scope"].get("runtime", {}):
        profile_scalar.audit(archive)


def check_receipt(archive, origin):
    """Additional admission guard, also replayed on restart. Never upgrades a veto."""
    from . import mmvq_check, mmvq_oracle

    scope = archive["scope"]
    runtime = scope.get("runtime")
    assigned = isinstance(runtime, dict) and "mixed_decode" in runtime
    needed = assigned and "strategy" in scope
    _need(
        needed == ("mixed_decode_test" in archive), "unexpected or missing MMVQ proof"
    )
    if not needed:
        _need(not assigned or archive["champion"] is None, "missing decode search")
        return
    champion = archive["champion"]
    require_search(scope, champion, archive["screen"], archive["watch_history"])
    receipt = archive["mixed_decode_test"]
    _need(type(receipt) is dict and receipt.get("device") is True, "MMVQ device proof")
    encoded = receipt.get("values")
    _need(
        type(encoded) is str
        and len(encoded) == 4 * ((mmvq_oracle.VALUES * 4 + 2) // 3),
        "MMVQ length",
    )
    # Use the journal's original, never the candidate's copy of its hash.
    expected = mmvq_check._report(
        scope,
        champion,
        origin,
        receipt["build"],
        True,
        base64.b64decode(encoded, validate=True),
    )
    _need(
        len({arm["image"] for arm in expected["arms"]}) == 3
        and encode(receipt) == encode(expected),
        "MMVQ proof binding",
    )


def replay(archives, store, *, restart=False):
    """Keep immutable local audit evidence, without adding GPU wins to Dream."""
    report = analyze(archives=archives)
    root = Path(store) / "mixed-waves"
    _need(not restart or root.is_dir(), "missing journal")
    memory = experience.Memory(root)
    memory.verify()
    scope = {"archives": report["archives"], "model": paired_watch.MODEL_SHA256}
    payload = {"report": sha(encode(report)), "serving_authorized": False}
    if not restart and not list(memory.entries(kind=KIND, scope=scope)):
        memory.append(KIND, scope, payload, artifacts={"report.json": encode(report)})
    memory.verify()
    (record,) = memory.entries(kind=KIND, scope=scope)
    _need(
        not record["imported"]
        and encode(record["payload"]) == encode(payload)
        and memory.read_artifact(record["id"], "report.json") == encode(report),
        "journal",
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archives",
        type=Path,
        nargs=3,
        help="V28, V29 and V30 last.zip in chronological order",
    )
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()
    print(encode(replay(args.archives, args.store, restart=args.restart)).decode())
