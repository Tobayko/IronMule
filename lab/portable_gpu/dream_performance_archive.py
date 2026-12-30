"""CPU-only retrospective export. Never restore a serving pointer or touch a GPU."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_noise_archive as clocks
from . import dream_noise_bound as details
from . import generation_bundle as bundle
from . import performance_observation as obs

SPLIT = {
    "fit": (
        "cuda",
        "pair",
        "dual",
        "adaptive",
        "stagger-retry",
        "retained",
        "join",
        "fifo",
    ),
    "later": ("tail", "early", "odd", "width", "adapt", "twin", "short28", "before30"),
    "overlap": ("35b", "wake29"),
    "older": ("a6000-retest", "burst-35b"),
}
LOCK = "be309c21c6444bc134c2991acf31a0a255907de69ac52613cfbbf321e17e7a9d"
SOURCES = "0cbfe733d87a7ff59d0a057dc858459122d678ab5b8ef96e06866bbdd1fd8625"
REFERENCE = "e6825a6bfd5e7e728a74c28cbbecc20e3fee413fedb9360d08c71600017eeb0e"


def _check(rule):
    if not rule:
        raise ValueError("unverified HTTP archive population")


def _old(stem, pin):
    filename = f"rtx-a6000-noise{stem}-20261226.json"
    raw = (Path(__file__).with_name("results") / filename).read_bytes()
    _check(sha(raw) == pin)
    return json.loads(raw, object_pairs_hook=obs.observer._unique_pairs)


def population(scratch):
    pins, data = _old("-sources", SOURCES), _old("", REFERENCE)
    seen = set()
    for part, names in SPLIT.items():
        group = "separate" if part == "older" else "main"
        for name in names:
            key = name if part == "older" else f"mixed-{name}"
            digest = pins[group][key]
            directory = (
                scratch / key / ("analysis" if part == "older" else "pilot/observation")
            )
            path = directory / (
                "g2.zip" if key in ("mixed-35b", "a6000-retest") else "last.zip"
            )
            (prior,) = [r for r in data[group] if r["bundle"] == digest]
            _check(digest not in seen and path.resolve(strict=True) == path)
            seen.add(digest)
            yield part, name, path, digest, prior
    _check(seen == {k for d in pins.values() for k in d.values()} and len(seen) == 20)


def _before(model, grid):
    # Store only information available at proposal time. In particular no
    # confirmation, timing credit, canary, final cost, order B, or trial ID.
    fields = (
        "shape",
        "strategy",
        "parent",
        "watcher",
        "calibration",
        "predictions",
        "training_rows",
    )
    features = {key: model[key] for key in fields if key in model}
    features["grid"] = grid["timings"]
    if "screen" in model:
        screen = model["screen"]
        features["screen"] = {
            k: screen[k] for k in ("baseline", "feedback", "protocol") if k in screen
        }
        pairs = []
        for row in screen["rows"]:
            if row["plan"] in (screen["baseline"], model["strategy"]):
                sample = row["sample"]
                x = {
                    k: sample[k]
                    for k in ("first_ms", "prefill", "p95", "elapsed", "decode")
                    if k in sample
                }
                if "mixed" in sample:
                    x["mixed"] = {
                        k: sample["mixed"][k]
                        for k in ("first_ms", "elapsed")
                        if k in sample["mixed"]
                    }
                pairs.append({"plan": row["plan"], "sample": x})
        _check(len(pairs) == 4)
        features["screen"]["rows"] = pairs
    return features


def extract(path, digest, prior):
    """Use the unmodified independent journal replay before reading any labels."""
    with tempfile.TemporaryDirectory() as work:
        root = Path(work) / "read"
        verified = bundle.unpack(path, root, digest)
        folders = bundle._folders(root)
        _check(
            verified["import_authorized"] is False
            and verified["promotions"] == 1
            and len(folders) == len(prior["attempts"]) + 1
            and verified["answers"] == 636 * len(folders)
        )
        with ZipFile(folders[-1] / "experience.zip") as z:
            journal = json.loads(
                z.read("manifest.json"), object_pairs_hook=obs.observer._unique_pairs
            )
        payloads = {r["id"]: r["payload"] for r in journal["entries"]}
        chain = []
        for i, folder in enumerate(folders):
            archive, verdict, model, grid, after = (
                bundle._json(folder / (k + ".json"))
                for k in ("archive", "verdict", "model", "calibration", "after")
            )
            receipt = payloads[after["event"]]
            reading = obs.replay(archive, verdict)
            scope = archive["scope"]
            device = scope["hardware"]["device_sha256"]
            _check(
                device == prior["device"]
                and scope["hardware"]["gpu"] == "NVIDIA RTX A6000"
                and receipt["verdict_sha256"] == reading["watcher"]
                and receipt["seconds"] > 0
            )
            if not i:
                _check(
                    prior["parent"] == reading["trial"]
                    and verdict["passed"]
                    and archive["champion"] is None
                )
                base = scope
            else:
                projected = [
                    {**clocks.period(*z), "mixed_requests": details.detail(z[0])}
                    for z in zip(
                        archive["rounds"],
                        verdict["rounds"],
                        obs.protocol.SEEDS,
                        obs.observer.ORDERS,
                        strict=True,
                    )
                ]
                _check(
                    encode(archive["champion"]) == encode(base)
                    and encode(
                        {
                            "trial": reading["trial"],
                            "status": reading["status"],
                            "rounds": projected,
                        }
                    )
                    == encode(prior["attempts"][i - 1])
                )
            chain.append(
                {
                    "proposal": _before(model, grid),
                    "model_sha256": sha(encode(model)),
                    "started": int(folder.name),
                    "decision": after["event"],
                    "seconds": receipt["seconds"],
                    "evidence": reading,
                }
            )
        return {
            "hardware": base["hardware"],
            "base": sha(encode(obs._canonical(base))),
            "source": digest,
            "chain": chain,
            "replay": sha(encode(verified)),
        }


def validate(groups):
    _check(set(groups) == set(SPLIT))
    identity = {}
    trials = set()
    for k, names in SPLIT.items():
        _check(set(groups[k]) == set(names))
        devs = set()
        for name in names:
            host = groups[k][name]
            device = host["hardware"]["device_sha256"]
            devs.add(device)
            parent = None
            for i, record in enumerate(host["chain"]):
                row = record["evidence"]
                _check(
                    row["trial"] not in trials
                    and row["answers"] == 636
                    and row["permission"] is False
                    and row["axes"] == sha(encode(obs.AXES))
                    and len(row["gain"])
                    == len(row["noise"])
                    == len(row["tested"])
                    == 84
                )
                _check(
                    record["proposal"]["parent"] == parent
                    and (row["status"] == "passed") == (i == 0)
                )
                if not i:
                    parent = record["decision"]
                trials.add(row["trial"])
        _check(len(devs) == (1 if k == "overlap" else len(names)))
        identity[k] = devs
    _check(
        len(trials) == 76
        and len(identity["fit"] | identity["later"] | identity["older"]) == 18
        and identity["overlap"] < identity["fit"]
    )

    def period(k):
        return [r["started"] for name in SPLIT[k] for r in groups[k][name]["chain"]]

    _check(
        max(period("older")) < min(period("fit"))
        and max(period("fit")) < min(period("later"))
        and period("fit") == sorted(period("fit"))
        and period("later") == sorted(period("later"))
    )
    return {
        "studies": 20,
        "devices": 18,
        "trials": len(trials),
        "answers": len(trials) * 636,
        "all_axes": len(trials) * 84,
        "permissions": 0,
    }
