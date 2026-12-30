"""Verify the finite CPU experiment and portable decisions using sealed bytes.

No extracted binary is ever loaded. Reconstruct the translation units from
the two original, pinned sources. Keep measurement gates separate from the
learning score and from any eligibility to deploy.
"""

import json
import lzma

from ironmule import trial_book
from ironmule._experience_store import encode, sha

from . import dream_compact_archive as arch
from . import dream_compact_assembly as assembly
from . import dream_compact_book as book
from . import dream_compact_diagnosis as diagnostic
from . import dream_compact_forecast as extra
from . import dream_serving330 as last
from .dream_match import need

learn = book.contest
study = learn.study
load = arch.load
same = arch.same
META = "b088dae71d46ddaccd394edbb77c7b4aabf7f4391b771367d7a4b212d3974243"
FIRST = "e0ad42e4087788e5b35743d287ca0f19bd55b76cffe5d4701764b96cf502e1b8"


def native(raw):
    need(sha(raw["native454.json"]) == META, "unbound native archive")
    meta = load(raw, "native454")
    parts = []
    for row in meta["pieces"]:
        piece = raw[row["file"]]
        need(
            0 < len(piece) <= 1 << 20 and sha(piece) == row["sha256"],
            "bad native piece",
        )
        parts.append(piece)
    xz = b"".join(parts)
    need(
        len(xz) == meta["compressed"] and sha(xz) == meta["sha256"],
        "wrong native archive",
    )
    stream = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=32 << 20)
    blob = stream.decompress(xz, max_length=meta["expanded"] + 1)
    need(
        stream.eof and not stream.unused_data and len(blob) == meta["expanded"],
        "unbounded native archive",
    )
    data = {}
    at = 0
    for name, file in sorted(meta["files"].items()):
        need(at == file["start"], "gap or overlap")
        data[name] = blob[at : at + file["size"]]
        need(sha(data[name]) == file["sha256"], "object changed")
        at += file["size"]
    need(at == len(blob) and len(data) == 8, "wrong source set")
    cpu = arch.cpu
    proposal = load(raw, "programs454")
    family = tuple(cpu.ir.Program(**v) for v in proposal["programs"])
    need(
        cpu.generate(data["base-sgemm.cpp"], family) == data["sgemm.cpp"]
        and last.generate(data["base-repack.cpp"], load(raw, "packet"))
        == data["repack.cpp"]
        and sha(data["sgemm.cpp"]) == arch.UNIT
        and sha(data["repack.cpp"]) == cpu.base.base.PARENT,
        "not a lowering of the pinned parent",
    )
    for mode in ("checked", "release"):
        receipt = load(raw, "build454-" + mode)["receipt"]
        same(
            [sha(data[key]) for key in ("parent.o", "parent.so", mode + ".so")],
            [receipt["linked"], receipt["parent"]["binary"], receipt["binary"]],
        )
    need(
        sha(raw["objects454.json"])
        == "e38621da24af7cbc35c6b8615a8a06879e93321de3f79b9c74d861cf7c81a2dc",
        "unbound native objects",
    )
    descriptor = load(raw, "objects454")
    archive = raw["objects454.xz"]
    need(
        sha(archive) == descriptor["sha256"] and not descriptor["executed"],
        "changed native objects",
    )
    objects = lzma.decompress(archive, format=lzma.FORMAT_XZ, memlimit=32 << 20)
    end = 0
    for mode in ("checked", "release"):
        row = descriptor["records"][mode]
        start = end
        end += row["length"]
        same(
            [row["source"], row["binary"], row["sha256"]],
            [arch.UNIT, sha(data[mode + ".so"]), sha(objects[start:end])],
        )
    need(end == len(objects) == descriptor["expanded"], "unbounded objects")
    layout = assembly.verify(raw["assembly454.z"])
    same(layout, load(raw, "static454"))
    return {
        "text_bytes": layout["text_bytes"],
        "two_worker_storage": layout["two_worker_storage"],
        "unique_tiles": layout["unique_tiles"],
        "shared_tails": layout["shared_dispatch_entries"],
        "stack_readers": layout["kernels_loading_stack"],
        "builds": 2,
        "evidence_bytes": meta["expanded"] + end,
        "archived_files": len(data) + 2,
        "release": arch.BINS[1],
        "checked": arch.BINS[0],
        "parent": cpu.base.base.PARENT_DSO,
        "archive_executed": False,
    }


def _screen(raw, revision, pin, ref=None):
    qualification, original, data, resources = arch.evidence(
        raw, revision, pin, True, trained=ref
    )
    same(
        {"criteria": qualification, "resources": resources},
        load(raw, f"receipts{revision}"),
    )
    report, series = study.screen(data, forward=ref is not None)
    same(report, load(raw, f"attest{revision}"))
    same(series, arch.audit.unpack(raw[f"series{revision}.z"]))
    trials = load(raw, f"mutate{revision}")
    keys = {f"worker_{i}" for i in range(19)} | {
        "missing_call",
        "duplicate_call",
        "missing_interval",
        "missing_witness",
        "changed_graph_arm",
    }
    expected = dict.fromkeys(keys, 48) | {"different_matrix": 8, "reused_prompt": 1}
    same(
        trials,
        {"observed": sum(expected.values()), "rejected": expected, "adopt": False},
    )
    need(
        report["windows"] == 2688
        and report["acquisition_ns"]
        <= resources["process_wall_ns"] - resources["preflight_ns"]
        and not any(report[k] for k in ("adopt", "g2", "usd", "cause_confirmed")),
        "invalid screen",
    )
    return original, data, report, qualification["checked"], resources


def _commands(raw, dataset, training, report):
    reg = load(raw, "supplement457")
    need(
        sha(raw["supplement457.json"])
        == "c5f16dcc91013a4e89d2ed137a4f7e13b6ea68cf494701ace417abde7b1ceaa9"
        and load(raw, "plan457")["stamp"]
        < reg["stamp"]
        < load(raw, "qualified457")["stamp"]
        and reg["registration"] == sha(raw["forecast457.py"])
        and reg["preflight_excluded"]
        and not reg["measurement"]
        and not reg["adopt"],
        "unbound premeasurement forecasts",
    )
    for path, pin in reg["frozen"].items():
        same(sha((arch.ROOT.parents[1] / path).read_bytes()), pin)
    earlier = {k: raw[k] for k in reg["inputs"]}
    same({k: sha(v) for k, v in earlier.items()}, reg["inputs"])
    need(not any("457" in k or "458" in k for k in earlier), "leaked validation input")
    plan, noise = extra.predict(earlier, training)
    same([plan, noise], [load(raw, "factor457"), load(raw, "risk457")])
    same([sha(encode(plan)), sha(encode(noise))], [reg["factor"], reg["risk"]])
    effects, errors = extra.evaluate(dataset, plan, noise)
    same(effects, load(raw, "factors458"))
    same(errors, load(raw, "control458"))
    data = raw["cpu456.json"]
    pin = sha(data)
    common = {"input_sha256": pin, "stored": False}
    expected = {
        "ablations": common | effects,
        "control-risk": common
        | {
            "source": "offline_cpu_control_replay",
            "forecast_sha256": reg["risk"],
            "weights": noise["weights"],
            "observations": errors,
            "votes": 0,
            "activation_allowed": False,
            "g2": False,
            "measurement": False,
        },
        "learning-curve": common | report,
        "replay-cpu": trial_book.evaluate(data, pin),
    }
    cli = load(raw, "cli458")
    calls = cli["commands"]
    same(
        cli,
        {
            "commands": calls,
            "input": pin,
            "verified": True,
            "state_created": False,
            "invalid_refused": True,
            "script": sha(raw["command458.py"]),
        },
    )
    for cmd, (mode, body) in zip(calls, expected.items(), strict=True):
        code = (
            json.dumps(body, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode()
        same((cmd["mode"], cmd["payload"]), (mode, sha(code)))
        need(
            arch.audit.check.number(cmd["elapsed_ns"]) and not body["stored"],
            "unverified CLI",
        )
    return effects, errors, cli


def _secondary(raw, values, stamp):
    reg = load(raw, "registration456")
    need(
        reg["spec"] == sha(raw["strict456.md"])
        and reg["program"] == sha(raw["register456.py"])
        and reg["analysis"] == sha(raw["curve456.py"])
        and reg["file"] == sha(raw["forecast456.json"])
        and reg["plan"] == FIRST
        and reg["results"] == sha(raw["attest455.json"])
        and stamp < reg["stamp"] < load(raw, "frozen456")["stamp"]
        and not reg["adopt"]
        and not reg["g2"],
        "unbound learning commitment",
    )
    for path, pin in reg["pinned"].items():
        need(
            sha((arch.ROOT.parents[1] / path).read_bytes()) == pin, "changed evaluation"
        )
    plan = book.commit(raw, values[455])
    same(plan, load(raw, "forecast456"))
    need(sha(encode(plan)) == reg["sha256"], "late arm choice")
    study_data, info = book.dataset(raw, values)
    same(info, load(raw, "stricter456"))
    need(study_data.dump() == raw["cpu456.json"], "different portable observations")
    report, paths = book.compare(study_data, plan, reg["sha256"])
    same(report, load(raw, "attest456"))
    same(paths, arch.audit.unpack(raw["explain456.z"]))
    clock = load(raw, "clock456")
    need(
        clock["usd"] == 0 and not clock["adopt"] and clock["offline_wall_ns"] > 0,
        "invalid cost",
    )
    return (
        info,
        report,
        clock,
        _commands(raw, dataset=study_data, training=values[455], report=report),
    )


def replay(raw, second):
    built = native(raw)
    hw, design = arch.identities(raw)
    ref, data, train, before, resources = _screen(raw, 455, FIRST)
    frozen = load(raw, "frozen456")
    prediction = load(raw, "prediction456")
    state = load(raw, "state456")
    need(
        resources["end_ns"] < frozen["stamp"]
        and not frozen["adopt"]
        and sha(raw["plan457.json"]) == second,
        "unbound experiment",
    )
    again, held, forward, after, acquired = _screen(raw, 457, second, ref)
    need(
        before["weights"] == after["weights"]
        and before["operands"] != after["operands"]
        and len(again) == len(ref) == 8
        and before["stress"]
        and after["stress"] is None,
        "unmatched operands",
    )
    need(
        (prediction["hardware"], prediction["design"]) == (hw, design),
        "different device",
    )
    result, events = learn.replay(train, forward, prediction, state)
    same(result, load(raw, "attest458"))
    same(events, arch.audit.unpack(raw["paths458.z"]))
    checks = _secondary(raw, {455: data, 457: held}, resources["end_ns"])
    readings = {}
    for version in (455, 457):
        view = diagnostic.analyze(raw, version, prediction["nominated"])
        same(view, load(raw, f"diagnosis{version}"))
        readings[version] = view
    return (
        built,
        hw,
        design,
        (resources, acquired),
        (before, after),
        prediction,
        result,
        checks,
        readings,
    )
