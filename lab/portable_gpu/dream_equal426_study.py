"""Replay a complete crossover with an independently bound numerical gate."""

import json
from pathlib import Path

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_equal424_study as survey
from . import dream_equal425_cpu as gen
from . import dream_equal426_verify as probe
from .dream_match import need

matrix = probe.matrix
check = probe.check
same = check.same
vector = probe.vector
load = survey.frozen.load
unpack = matrix.delivery.unpack
MODULE = "lab.portable_gpu.dream_equal426_worker"
ROOT = Path(__file__).parent
SURVEY = "b747978965a3605b2e47cedbcc9f9cccf7b742b937ee681c6a65135ad5dca566"
SOURCE = "2349d49be6e309591a09385598e84d105d5e7e3238e81803961706559f6c0cc8"
DESIGN = "1a0596340212cdaae8b817a8cdb03f1b31422348b0f0d73919745b77d878ae46"
PRIOR = "58bc7f38e1f40bd00ba7935e07e9af70fdbc9ca177a22f55c91ef0575aa43d00"


def builds(raw):
    need(
        sha(raw["source425.json"]) == SOURCE and sha(raw["attest424.json"]) == SURVEY,
        "unknown lineage",
    )
    info = load(raw, "source425")
    study = load(raw, "attest424")
    same(study, survey.score(raw))
    route = gen.ir.propose(study, SURVEY, gen.ir.dense.REQUIRES)
    same(route, load(raw, "route425"))
    driver = gen.compiler()
    need(
        info["source"] == sha(raw["route425.json"])
        and info["compiler"] == sha(driver.encode())
        and info["generator"] == sha(Path(gen.__file__).read_bytes())
        and info["ir"] == sha(Path(gen.ir.__file__).read_bytes())
        and info["runner"] == sha(raw["build425.py"])
        and info["guard"] == sha(raw["record425.py"])
        and info["staged"] == sha(raw["staged424.json"])
        and info["inputs"]["sgemm.cpp"] == gen.joint.DENSE,
        "unbound build",
    )
    parent = load(raw, "plan426")
    need(sha(raw["plan426.json"]) == DESIGN, "unknown screening design")
    stop = info["stamp"]
    wall = 0
    for stage in ("checked", "release"):
        tag = "build425-" + stage
        doc = load(raw, tag)
        key = "build354-" + stage
        baseline = load(raw, key)["receipt"]
        need(
            sha(raw[tag + ".json"]) == parent["builds"][stage]
            and sha(raw[key + ".json"]) == survey.frozen.RECEIPTS[stage],
            "foreign build",
        )
        ctl = doc["control"]
        survey.processes._process(
            ctl, tag, ["-c", driver, stage], raw[tag + ".monitor"].decode(), b""
        )
        receipt = doc["receipt"]
        same(doc["sanitizer"], stage == "checked")
        need(
            doc["source"] == SOURCE
            and stop < doc["start"] < doc["end"]
            and ctl["elapsed_ns"] <= doc["end"] - doc["start"],
            "build clock",
        )
        same(receipt["reference"], baseline)
        same(receipt["linked"], [baseline["linked"][0], baseline["object"]])
        need(
            receipt["unit"] == "llamafile/sgemm.cpp"
            and receipt["objects"] == baseline["objects"]
            and receipt["source"] == info["inputs"]["equal.cpp"]
            and receipt["binary"]
            == probe.BINARY["checked" if stage == "checked" else "exact"]
            and receipt["object"] != baseline["linked"][2],
            "matrix substitution",
        )

        def ordered(v, fields):
            return {k: v[k] for k in fields}

        fields = ("unit", "source", "binary", "objects")
        prior = ordered(baseline, fields)
        for k in ("parent", "matrix"):
            prior[k] = ordered(baseline[k], fields)
        prior.update(ordered(baseline, ("linked", "object")))
        response = ordered(receipt, fields)
        response["reference"] = prior
        response.update(ordered(receipt, ("linked", "object")))
        need(
            sha((json.dumps(response) + "\n").encode()) == ctl["stdout"],
            "unbound compilation record",
        )
        stop = doc["end"]
        wall += ctl["elapsed_ns"]
    return stop, wall


def sequence(fold, timed):
    return [
        (f"{fold}_{stage}", index)
        for stage in ("stock", "checked", "exact", "timed")
        if timed or stage != "timed"
        for index in range(6 if stage == "timed" else 2)
    ]


def design(raw, fold, pin):
    need(type(fold) is int and fold in (0, 1), "unknown fold")
    number = 426 + fold
    plan = load(raw, "plan" + str(number))
    need(
        sha(raw[f"plan{number}.json"]) == pin and (fold or pin == DESIGN), "plan drift"
    )
    need(
        plan["rule"] == sha(raw["record425.py"])
        and plan["previous"] == SOURCE
        and plan["source"] == sha(raw["staged426.json"])
        and plan["worker"]
        == sha((ROOT / "dream_equal426_worker.py").read_bytes())
        == load(raw, "staged426")[MODULE.replace(".", "/") + ".py"]
        and plan["runner"] == sha(raw["launch426.py"])
        and plan["protocol"] == sha(raw["protocol426.md"])
        and plan["model"] == check.MODEL
        and plan["adopt"] is plan["retry"] is False,
        "different worker",
    )
    same(plan["panels"], probe.CASES[fold])
    same(plan["sequence"], sequence(fold, True))
    same(plan["binaries"], probe.BINARY)
    same(plan["stress"], probe.SYNTH)
    same(plan["schedule"], [[probe.order(i, r) for i in range(8)] for r in range(3)])
    if fold:
        need(
            plan["forecast"] == sha(raw["forecast427.json"])
            and load(raw, "attest426")["samples"] == 1152
            and load(raw, "forecast427")["attest426"] == sha(raw["attest426.json"])
            and load(raw, "attest426")["finished"]
            < load(raw, "forecast427")["stamp"]
            < plan["stamp"],
            "missing preregistered predictions",
        )
    else:
        need(plan["forecast"] is None, "lookahead")
    return plan


def _check_inputs(rows, sizes, used):
    vector(rows, len(sizes))
    for row, n in zip(rows, sizes, strict=True):
        same(sorted(row), ["length", "prompt"])
        need(
            DIGEST.fullmatch(row["prompt"]) and row["prompt"] not in used,
            "overlapping prompt",
        )
        same(row["length"], n)
        used.add(row["prompt"])


def _fixture(doc, stage, index, cursor):
    tests = doc["synthetic"]
    vector(
        tests, len(probe.SYNTH) if stage in ("checked", "exact") and index == 0 else 0
    )
    cases = []
    for trial, (kind, n, g) in zip(tests, probe.SYNTH):
        _, cursor = probe.replay(
            trial, (n // g,) * g, list(range(17)), cursor, kind=kind
        )
        cases.append(trial["identity"])
    return cases, cursor


def _validate(doc, phase, index, reference, inputs, *, begin):
    fold, stage = phase.split("_")
    same(sorted(doc), ["identity", "index", "panels", "rss_kib", "stage", "synthetic"])
    identity = check.identity("stock")
    identity["native"]["libggml-cpu"] = probe.BINARY[stage]
    same([doc["stage"], doc["index"], doc["identity"]], [phase, index, identity])
    need(
        check.number(doc["rss_kib"]) and doc["rss_kib"] <= 12 * 1024 * 1024, "footprint"
    )
    synthetic, cursor = _fixture(doc, stage, index, begin)
    cycle, part = divmod(index, 2)
    vector(doc["panels"], 4)
    results = {}
    for i, entry in zip(probe.PARTS[part], doc["panels"], strict=True):
        sizes = probe.CASES[int(fold)][i]
        same(sorted(entry), ["case", "inputs", "live", "operations", "probe"])
        same(entry["case"], i)
        if stage == "stock":
            _check_inputs(entry["inputs"], sizes, inputs)
        else:
            same(entry["inputs"], reference[i]["inputs"])
        live = entry["live"]
        analysis = matrix.delivery.measure(live, sizes, stage != "stock", 0)
        need(len(live["calls"]) == 2 and cursor < live["run"][0], "batch boundary")
        cursor = live["run"][1]
        answer = [live[k] for k in check.KEYS]
        row = {"inputs": entry["inputs"], "answer": answer}
        if stage == "stock":
            same(entry["operations"], [])
            need(entry["probe"] is None, "original instrumented")
        else:
            same(answer, reference[i]["answer"])
            matrix.capture(entry["operations"], live, sum(sizes))
            schedule = probe.order(i, cycle) if stage == "timed" else list(range(17))
            records, cursor = probe.replay(entry["probe"], sizes, schedule, cursor)
            stamp = entry["probe"]["identity"]
            if stage != "checked":
                same(stamp, reference[i]["snapshot"])
                same(analysis["packets"], reference[i]["packets"])
            row.update(snapshot=stamp, packets=analysis["packets"], values=records)
        results[i] = row
    return results, synthetic, cursor


def replay(raw, fold, pin, *, timed):
    number = 426 + fold
    plan = design(raw, fold, pin)
    ending, build_time = builds(raw)
    need(
        ending < plan["stamp"] and sha(raw["prior425.json"]) == PRIOR,
        "clock or exposure",
    )
    seen = set(load(raw, "prior425")["excluded"])
    if fold:
        seen.update(load(raw, "qualified426")["prompts"])
    metadata = unpack(raw[f"monitor{number}-" + ("timed" if timed else "pre") + ".z"])
    names = [f"wave{number}-{p}-{i}" for p, i in sequence(fold, timed)]
    same(sorted(metadata), sorted(names))
    if timed:
        earlier = unpack(raw[f"monitor{number}-pre.z"])
        same(earlier, {k: metadata[k] for k in names[:6]})
    last = plan["stamp"], 0
    monitors = set()
    gold = {}
    qualification = {}
    signatures = []
    output = {}
    wall = peak = 0
    for phase, index in sequence(fold, timed):
        name = f"wave{number}-{phase}-{index}"
        stage = phase.split("_")[1]
        record = metadata[name]
        doc = unpack(raw[name + ".z"])
        binary = probe.BINARY[stage]
        if stage == "timed" and index == 0:
            previous = load(raw, "qualified" + str(number))
            same(previous, qualification | {"stamp": previous["stamp"]})
            need(
                last[0] < previous["stamp"] < record["start"]["start"],
                "missing correctness gate",
            )
        groups, synthetic, stop = _validate(
            doc, phase, index, gold, seen, begin=record["start"]["start"]
        )
        first = doc["panels"][0]["live"]["run"][0]
        if synthetic:
            first = doc["synthetic"][0]["samples"][0][0][0]
            signatures.append(synthetic)
        last = survey.process(
            doc,
            record,
            name=name,
            args=["-m", MODULE, binary, phase, str(index)],
            protocol=pin,
            source=plan["source"],
            stage=phase,
            position=index,
            binary=binary,
            previous=last,
            first=first,
            last=stop,
        )
        control = record["end"]["receipt"]
        need(control["monitor"] not in monitors, "duplicate worker")
        monitors.add(control["monitor"])
        wall += control["elapsed_ns"]
        peak = max(peak, doc["rss_kib"])
        if stage in ("stock", "checked"):
            gold.update(groups)
        elif stage == "timed":
            for k, entry in groups.items():
                output.setdefault(k, []).append(entry["values"])
        elif index == 1:
            same(signatures[0], signatures[1])
            same(sorted(gold), list(range(8)))
            width = sum(sum(n) for n in probe.CASES[fold])
            sizes = sum(map(len, probe.CASES[fold]))
            need(
                len({row["snapshot"]["witness"][0] for row in gold.values()}) == 1
                and len({row["snapshot"]["witness"][1] for row in gold.values()}) == 8,
                "weight or activation mismatch",
            )
            qualification = {
                "plan": pin,
                "prompts": sorted(
                    j["prompt"] for row in gold.values() for j in row["inputs"]
                ),
                "preflight": sha(encode({k: metadata[k] for k in names[:6]})),
                "snapshot": sha(encode(list(gold.values()))),
                "synthetic": sha(encode(signatures)),
                "input_rows": width,
                "logits_per_wave_set": sizes * 2 * 248320,
                "synthetic_outputs": 2 * 17 * 8192 * sum(n for _, n, _ in probe.SYNTH),
                "projection_outputs": 2 * 17 * 8192 * width,
                "timing_only": True,
                "adopt": False,
                "full_correctness": True,
                "workers": len(monitors),
                "finished": last[0],
            }
    if timed:
        need(
            len(output) == 8 and all(len(v) == 3 for v in output.values()),
            "missing timing cycle",
        )
    resources = {
        "wall_ns": wall,
        "workers": len(monitors),
        "peak_rss_kib": peak,
        "build_ns": build_time,
        "finished": last[0],
    }
    return qualification, gold, output, resources
