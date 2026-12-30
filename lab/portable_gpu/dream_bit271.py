"""Portable replay of two finite CPU studies. Verification never executes native code."""

import json
import zlib
from pathlib import Path
from statistics import median

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_bit267 as derived
from . import dream_bit268 as second
from . import dream_bit270 as follow
from . import dream_tail262_memory as previous
from . import dream_tiles264 as original
from . import dream_tiles265 as first
from . import dream_tiles266 as study
from .dream_match import need

BOOK_KEYS = {
    "banks",
    "bytes",
    "device_invoked",
    "geometry",
    "model",
    "model_invoked",
    "panels",
    "parent",
    "permit",
    "rows_per_projection",
    "source",
    "study",
    "synthetic_activations",
    "vectors",
}


def parse(raw, name):
    data = raw[name + ".json"]
    obj = json.loads(data)
    need(data == encode(obj) + b"\n", "noncanonical or duplicate fields")
    return obj


def assessment_matches(raw, name, rows):
    # This is a regenerated JSON report, with an exact expected byte length.
    # The independent ceiling on native output packets is unaffected.
    expected = encode(rows)
    stream = zlib.decompressobj()
    data = stream.decompress(raw[name + ".z"], len(expected) + 1)
    return (
        stream.eof
        and not stream.unused_data
        and not stream.unconsumed_tail
        and data == expected
    )


def bindings(raw):
    """Regenerate the two source programs, assembler fingerprint, calls and challenge sets."""
    prior = previous.PINS | previous.INPUTS
    need(
        all(
            sha(raw[f]) == prior[f]
            for f in ("begin261.json", "direct251.py", "ranks201.bin", "source201.json")
        ),
        "incorrect inherited inputs",
    )
    previous_plan = parse(raw, "begin261")
    options = {
        k: original.commands(previous_plan["args"], k == "check")
        for k in ("native", "check")
    }
    first_book = parse(raw, "panels263")
    second_book = parse(raw, "panels267")
    need(set(first_book) == set(second_book) == BOOK_KEYS, "unrecognized input fields")
    original.panels.validate(first_book, raw)
    second.validate(second_book, first_book)
    a = parse(raw, "plan264")
    b = parse(raw, "plan268")
    discovery = parse(raw, "discovery267")
    hardware = a["machine"]
    need(
        hardware["cpu"] in hardware["allowed"]
        and hardware["cpu"] == 2
        and hardware["model"] == "AMD EPYC 9V74 80-Core Processor"
        and hardware == b["machine"]
        and DIGEST.fullmatch(hardware["flags"])
        and a["commands"] == b["commands"] == options
        and a["prior"] == b["prior"] == sha(raw["begin261.json"])
        and a["supervisor"] == b["supervisor"] == sha(raw["direct251.py"])
        and a["manifest"] == sha(raw["panels263.json"])
        and b["manifest"] == sha(raw["panels267.json"])
        and a["precommit"] == sha(raw["pre263.md"])
        and b["precommit"] == sha(raw["pre267.md"]) == discovery["study"]
        and a["source"] == original.provenance()
        and a["design"] == original.lower()
        and b["source"] == discovery["program"] == sha(derived.generate())
        and b["design"] == sha(raw["discovery267.json"])
        and discovery["parent"] == sha(raw["decision266.json"]) == derived.ROOT
        and discovery["probes"] == derived.derive(),
        "unknown design or host",
    )
    assembly = first.unseal(raw["native264.s.z"])
    fast = first.unseal(raw["native268.s.z"])
    head = fast.split(b"_ZL8gatheredPKhPKS0_iPfi:\n")
    need(len(head) == 2, "missing synthesized path")
    kernel = head[-1].split(b"\t.cfi_endproc", 1)[0]
    need(
        discovery["evidence"] == derived.evidence(parse(raw, "decision266"), assembly)
        and kernel.count(b"\tvpmovzxbd") == 2
        and kernel.count(b"\tvcvtps2ph\t$0, %ymm") == 2
        and kernel.count(b"\tvpmaddubsw") == 8
        and kernel.count(b"\tvphaddd") == 6
        and b"\tvcvtsi2ssl" not in kernel,
        "different generated arithmetic",
    )
    return hardware, options


def image(raw, unit, name, controls, monitors, prefix, elapsed):
    obj = parse(raw, f"image{unit}{name}")
    need(
        obj["plan"] == sha(raw[f"plan{unit}.json"])
        and len(obj["steps"]) == 3
        and all(DIGEST.fullmatch(obj[k]) for k in ("binary", "obj", "assembly")),
        "incomplete build",
    )
    if name == "native":
        asm = first.unseal(raw[f"native{unit}.s.z"])
        ops = obj["ops"]
        need(
            sha(asm) == obj["assembly"]
            and all(
                ops[k] == asm.count(b"\t" + k.encode()) > 0
                for k in ("vpmaddubsw", "vpmaddwd", "vphaddd", "vpshufb", "vcvtph2ps")
            )
            and not any(
                asm.count(b"\t" + k)
                for k in (b"vfmadd", b"vfnmadd", b"vfmsub", b"vfnmsub")
            ),
            "changed executable path",
        )
    for j, record in enumerate(obj["steps"]):
        tag = prefix + name + str(j)
        first.monitor_step(
            record, monitors.pop(tag).encode(), controls[name][j], tag, b""
        )
        elapsed[tag] = record["elapsed_ns"]
    return obj["binary"]


def read_series(raw, unit, hardware, controls, monitors, elapsed):
    need(unit in (264, 268), "unknown series")
    tag = unit + 1
    parser, prefix, analysis = (
        (first, "", study) if unit == 264 else (second, "bit", follow)
    )
    cpu = hardware["cpu"]
    book = parse(raw, "panels" + str(unit - 1))
    marker = parse(raw, f"scheduled{tag}")
    session = sha(raw[f"plan{unit}.json"])
    need(
        marker["plan"] == session
        and marker["cpu"] == cpu
        and marker["rounds"] == list(parser.ROUNDS)
        and marker["verification"] == sha(Path(parser.__file__).read_bytes())
        and marker["runner"] == sha(raw[f"run{tag}.py"])
        and marker["check"] == sha(raw[f"round{tag}0.json"]),
        "foreign or reordered measurement",
    )
    binaries = {
        name: image(raw, unit, name, controls, monitors, prefix, elapsed)
        for name in ("check", "native")
    }
    need(binaries["check"] != binaries["native"], "missing sanitizer path")
    runs = {}
    for i in (0, *parser.ROUNDS):
        name = "native" if i else "check"
        rec = parse(raw, f"round{tag}{i}")
        start = parse(raw, f"spent{tag}{i}")
        step = rec.pop("stage")
        need(
            encode(start) == encode(rec)
            and start["trial"] == i
            and start["binary"] == binaries[name]
            and start["book"] == sha(raw[f"panels{unit - 1}.json"])
            and start["schedule"] == sha(encode(list(parser.schedule(i)))),
            "changed round or input",
        )
        out = first.unseal(raw[f"cpu{tag}{i}.z"])
        key = prefix + "run" + str(i)
        first.monitor_step(
            step, monitors.pop(key).encode(), controls[name][-1] + [str(i)], key, out
        )
        elapsed[key] = step["elapsed_ns"]
        values = parser.parse(out, book, i, cpu)
        if i:
            need(
                sum(w for w, _ in values.values()) < elapsed[key],
                "impossible worker duration",
            )
            runs[i] = values
        else:
            need(not values, "sanitizer timing")
    rows, result = analysis.analyze(book, runs)
    need(
        assessment_matches(raw, f"panels{unit + 2}", rows)
        and encode(result) == encode(parse(raw, f"decision{unit + 2}")),
        "different assessment",
    )
    return rows, result


def arm_summary(rows, arm):
    values = [row["arms"][arm] for row in rows]
    return {
        "cases": len(rows),
        "strict": sum(v["strict"] for v in values),
        "every_round": sum(v["all_rounds"] for v in values),
        "clear_of_gap": sum(v["clear_of_gap"] for v in values),
        "any_loss": sum(v["any_loss"] for v in values),
        "order_conflict": sum(v["order_conflict"] for v in values),
        "worst_ppm": min(v["worst_ppm"] for v in values),
        "median_ppm": round(median(v["worst_ppm"] for v in values)),
    }


def transcript(raw):
    hardware, controls = bindings(raw)
    monitors = parse(raw, "monitors271")
    elapsed = {}
    need(len(monitors) == len(set(monitors.values())) == 22, "worker reuse")
    rows, base = read_series(raw, 264, hardware, controls, monitors, elapsed)
    more, followup = read_series(raw, 268, hardware, controls, monitors, elapsed)
    need(not monitors and len(elapsed) == 22, "incomplete inventory")
    clocks = base["timing"] + followup["timing"]
    return {
        "hardware": hardware,
        "trials": [base["counts"], followup["counts"]],
        "processes": len(elapsed),
        "process_lifetime_ns": sum(elapsed.values()),
        "timed_wall_ns": sum(c["wall_ns"] for c in clocks),
        "timed_thread_ns": sum(c["thread_ns"] for c in clocks),
        "negative_clock_differences": sum(
            c["negative_clock_differences"] for c in clocks
        ),
        "first": {k: arm_summary(rows, k) for k in first.ARMS[1:]},
        "followup": {k: arm_summary(more, k) for k in derived.LABELS},
        "forecast": followup["forecast"],
        "gpu_ns": None,
        "ttft_ns": None,
        "model_answers": None,
        "new_usd": 0,
        "adoption": False,
        "service_qualification": False,
    }


def private_replay(raw, excerpt):
    payload, book = original.panels.prepare(raw, excerpt)
    need(
        encode(book) == encode(parse(raw, "panels263")),
        "different model or first numerical oracle",
    )
    _, linked = second.extend(book, payload)
    need(
        encode(linked) == encode(parse(raw, "panels267")),
        "different second numerical oracle",
    )
    return sum(row["tokens"] * 8 * original.panels.WIDTH for row in linked["panels"])
