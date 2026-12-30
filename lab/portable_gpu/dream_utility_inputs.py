"""Rebind incumbent brackets to actual direct probes. No champion import or GPU access."""

from io import BytesIO
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_clock as clock
from . import dream_noise_http as http
from . import dream_replay as origin
from . import training_history as history
from . import width_oracle

read = history.generation_bundle._read
need = clock.require
mirror = history.repeat_learning
WIDTH = "9bb4e3d6f3cf84803c137cbd0333af40e49371fd1d1051db69daf8be8e25b609"
ORDER = (*history.DIRECT, "width")


def _pinned(path, pin, maximum=2 << 20):
    raw = read(path, maximum)
    need(sha(raw) == pin, "receipt changed")
    return raw


def _width(folder, study):
    """The eighth card also includes an independently bound width microbenchmark."""
    device = history._identity(study)
    bundles = history.load_advice._BUNDLES
    pins = study["transfers"]
    need(set(pins) == {*bundles, "audit.json", "width.json"}, "width transfers")
    audit = history._json(_pinned(folder / "audit.json", pins["audit.json"]))
    raw = _pinned(folder / "width.json", pins["width.json"])
    extra = width_oracle.verify(history._json(raw), hardware=study["scope"]["hardware"])
    need(
        audit["original_unchanged"] is True
        and encode(extra) == encode(study["width_oracle"]),
        "width audit",
    )
    previous, grids, probes, stamps = {}, [], [], []
    for i, name in enumerate(bundles):
        path = folder / name
        archive = history.load_advice._receipt(
            path, pins[name], previous, study["trials"][i]
        )
        stamp = int(next(reversed(previous)).split("/")[0])
        stamps.append(stamp)
        with ZipFile(
            BytesIO(_pinned(path, pins[name], history.generation_bundle._MAX_TOTAL))
        ) as z:

            def part(key, packet=z, root=stamp):
                return history._json(packet.read(f"{root}/{key}.json"))

            model = part("model")
            history._verify_trial(
                study, i, archive, part("after"), part("verdict"), model
            )
            calibration = part("calibration")
            need(
                encode(calibration["oracle"])
                == encode({"matched": 720, "fallback_batches": 54})
                and encode(part("verification")["oracle"])
                == encode(history.generation_history.ORACLE),
                "width oracle",
            )
            grids.append(calibration["timings"])
            history._fit_matches(model, grids)
            if i:
                screen = part("screen")
                need(encode(screen) == encode(model["screen"]), "screen mismatch")
                probes.append(mirror.extract(screen, study["scope"]))
    return device, stamps, grids, probes


def _binding(screen, pair, trial):
    rows = screen["rows"]
    strategy = trial["strategy"]
    # Plan identity is a necessary, never sufficient, condition for transfer.
    same = [
        mirror.ACTIONS.index((r["plan"]["stripe_map"][0], r["plan"]["packed"]))
        for r in rows[1:7]
        if encode(r["plan"]) == encode(strategy)
    ]
    need(len(same) <= 1, "ambiguous plan")
    return {
        "first": pair[0],
        "reverse": pair[1],
        "ms": list(map(str, clock._costs(screen))),
        "open": mirror._cost(rows[0]["sample"]),
        "close": mirror._cost(rows[13]["sample"]),
    }, same


def extract(root):
    index = history._json(_pinned(root / "mixed-training/inputs.json", clock.INDEX))
    known = history._json(_pinned(origin.DATA, origin.DIGEST))
    earlier = known["training"] + known["test"]
    links = {r["bundle"]: r for r in http.history()["main"]}
    pins = http.inputs()["main"]
    cards, devices, stamps, service = [], set(), [], []
    for i, name in enumerate(ORDER):
        folder = root / ("mixed-" + name) / "analysis"
        digest = WIDTH if name == "width" else index[name]
        study = history._json(_pinned(folder / "measurement.json", digest))
        device, times, _, pairs = (
            _width(folder, study)
            if name == "width"
            else history._read_study(folder, digest, direct=True)
        )
        need(
            device not in devices and len(times) == 4 and len(pairs) == 3,
            "card overlap",
        )
        devices.add(device)
        stamps.extend(times)
        if i < len(earlier):
            need(encode(pairs) == encode(earlier[i]), "prior direct evidence")
        pin = pins["mixed-" + name]
        receipt = links[pin]
        need(
            pin == study["transfers"]["last.zip"] and receipt["device"] == device,
            "HTTP provenance",
        )
        raw = _pinned(folder / "last.zip", pin, history.generation_bundle._MAX_TOTAL)
        blocks = []
        with ZipFile(BytesIO(raw)) as z:
            for j, (stamp, pair, attempt) in enumerate(
                zip(times[1:], pairs, receipt["attempts"], strict=True), 1
            ):
                archive = history._json(z.read(f"{stamp}/archive.json"))
                need(
                    sha(encode(archive)) == attempt["trial"]
                    and attempt["status"] == "veto",
                    "HTTP decision",
                )
                screen = history._json(z.read(f"{stamp}/screen.json"))
                need(
                    encode(mirror.extract(screen, study["scope"])) == encode(pair),
                    "repeat binding",
                )
                block, same = _binding(screen, pair, study["trials"][j])
                blocks.append(block)
                service.append({"trial": attempt["trial"], "identical_settings": same})
        if 4 <= i < len(earlier):
            need([b["ms"] for b in blocks] == known["cost_ms"][i - 4], "clock changed")
        cards.append(blocks)
    need(stamps == sorted(set(stamps)) and len(stamps) == 32, "study chronology")
    return {
        "cards": cards,
        "http": service,
        "sources": [clock.INDEX, WIDTH, http.HISTORY, origin.DIGEST],
    }
