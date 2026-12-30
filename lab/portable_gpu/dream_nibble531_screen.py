"""Rebuild two frozen panels from the SM86 streams, one row at a time."""

import json
from collections import Counter

from ironmule import expert_race as race
from ironmule import expert_study as study
from ironmule._experience_store import encode, sha

from . import dream_lanes495_cuda as g
from . import dream_nibble517_gate as gate
from . import dream_nibble517_image as elf
from . import dream_nibble519_interventions as effects
from . import dream_nibble522_census as cert
from .dream_match import need
from .dream_nibble515_history import historical
from .dream_pairs494_counters import get, same, unpack

TOOLCHAIN = "55332dfd69b2a83a18ee8fb3e6272f8357c0e0e7800b9db79e2939341d407204"


def actions():
    return {
        a.key: a
        for group in g.channels.panel()
        for k in ("x", "y")
        for p in group
        for a in [study.Action(p, k)]
    }


def controls(raw):
    observed = get(raw, "census497")["observed"]
    original = get(raw, "decision502")
    ec = get(raw, "result503")["detail"]
    receipts = get(raw, "final504")["receipts"]
    refs = {
        "sgc": {"body": observed["sgc"], "schedule": original["all"]["sgc"]},
        "ec": {"body": ec["observed"], "schedule": ec["timing"]},
    }
    for key, tag in (("sgc", "497sgc"), ("ec", "503")):
        body = refs[key]["body"]
        receipt = get(raw, "run" + tag)
        meta = receipt["image"]
        sample = unpack(raw["declaration" + tag + ".z"])
        complete = unpack(raw["declaration504-" + key + ".z"])
        stream = unpack(raw["listing" + tag + ".z"])
        need(
            meta["entry"] == sha(sample)
            and receipts[key]["entry"] == sha(complete)
            and sample.count(b"$L__BB1_") == (54 if key == "sgc" else 0)
            and (sample.replace(b"$L__BB1_", b"$L__BB0_") if key == "sgc" else sample)
            == complete
            and all(
                meta[v] == receipts[key][v]
                for v in (
                    "code",
                    "name",
                    "extent",
                    "parameters",
                    "bytes",
                    "registers",
                    "stack",
                    "frame",
                )
            )
            and sha(stream) == receipt["step"]["stdout"]
            and sha(encode(receipt["step"])) == receipt["seal"],
            "unmatched original",
        )
        code = elf.listing(meta, stream)
        need(
            meta["code"] == body["code"]
            and body["sites"] == len(code)
            and body["all_ops"] == Counter(x[1] for x in code),
            "wrong original",
        )
        same(gate.order.audit(code, body), refs[key]["schedule"])
        for path, loc in body["loops"].items():
            rows = code[loc["start"] : loc["end"] + 1]
            need(
                len(rows) == loc["sites"]
                and Counter(x[1] for x in rows) == loc["counts"]
                and (loc["sites"], refs[key]["schedule"][path]["lead"])
                == gate.BASES[path],
                "original schedule",
            )
    same(refs, get(raw, "rule517")["controls"])
    return refs


def receipt(raw, workers, menu, stage):
    lifted = stage == "522"
    build, prefix, first, worker, run = (
        ("521", "lift521", "before-sass522", "522", "522")
        if lifted
        else ("516", "mask516", "before518", "518", "518")
    )
    lock = get(raw, "lock" + build)
    draft = get(raw, "begin" + build)
    link = get(raw, "linked" + stage)
    begin = get(raw, first)
    end = get(raw, "complete" + stage)
    elapsed = lock["t"]
    need(
        sha(encode(draft)) == lock["draft"] == link["previous"]
        and len(draft["units"]) == 16
        and not draft["device"]
        and not draft["grant"]
        and draft["toolchain"] == TOOLCHAIN
        and sha(encode(link)) == begin["proof"]
        and begin["script"] == sha(raw["trace" + run + ".py"])
        and not begin["device"]
        and not link["device"]
        and link["order"] == begin["order"] == list(menu)
        and len(set(link["actual"].values())) == end["count"] == len(menu) == 128
        and set(menu) == set(end["receipts"])
        and begin["start"] == end["start"] > link["end"],
        "broken compiler sequence",
    )
    same(
        link["controls"],
        {k: v["code"] for k, v in get(raw, "final504")["receipts"].items()},
    )
    durations = {}
    arms = []
    for unit in (p + str(i) for i in range(8) for p in ("x", "y")):
        info = draft["units"][unit]
        name = prefix + unit
        window = get(raw, "window-" + name)
        built = get(raw, "built-" + name + "a")
        cost = workers["compilation"][name]
        need(
            len(info["arms"]) == 8
            and window["end"] > window["start"] > elapsed
            and cost == link["cost"][unit]
            and 0 < cost < window["end"] - window["start"]
            and all(
                get(raw, "member" + stage + k)["image"] == built["cubin"]
                for k in info["arms"]
            ),
            "invalid compilation interval",
        )
        elapsed = window["end"]
        durations[unit] = window["end"] - window["start"]
        arms.extend(info["arms"])
    need(set(arms) == set(menu) and elapsed == link["end"], "wrong batch")
    previous = begin["start"]
    ticks = {}
    sources = {}
    cmd = [
        "/usr/bin/python3",
        "-I",
        "-B",
        "-c",
        raw["launch254.txt"].decode(),
        json.dumps(["/kit/nvdisasm", *link["args"]]),
    ]
    for k in menu:
        key = link["actual"][k]
        tag = stage + k
        result = get(raw, "run" + tag)
        meta = get(raw, "member" + tag)
        ticket = get(raw, "spent-asm" + worker + k)
        step = result["step"]
        same(ticket, result["ticket"])
        same(meta, result["image"])
        need(
            sha(raw["run" + tag + ".json"]) == end["receipts"][k]
            and key == meta["code"] == ticket["source"]
            and ticket["proof"] == sha(encode(meta))
            and previous < ticket["start"]
            and 0 < step["elapsed_ns"] < result["end"] - ticket["start"]
            and step["argv"] == sha(encode(cmd)),
            "inspection receipt",
        )
        previous = result["end"]
        ticks[k] = previous - ticket["start"]
        sources[k if lifted else key] = tag if lifted else k
    need(end["end"] > previous, "broken supervision")
    return {
        "build_ns": durations,
        "disassembly_ns": ticks,
        "source": sources,
        "slot_ns": max(durations.values()) + max(ticks.values()),
    }


def inspect(raw, stage, menu, refs, work):
    now = stage == "522"
    detail = {}
    rows = {}
    count = Counter()
    for k, a in menu.items():
        name = stage + k
        meta = get(raw, "member" + name)
        rec = get(raw, "run" + name)
        stream = unpack(raw["listing" + name + ".z"])
        ptx = unpack(raw["declaration" + name + ".z"])
        need(
            sha(ptx) == meta["entry"] and sha(stream) == rec["step"]["stdout"],
            "changed source",
        )
        dec = cert.instructions(a, stream, meta, rec, not now)
        body = gate.inspect(a, meta, dec, ptx)
        order = cert.ptx_order(a, ptx, now)
        if now:
            body.update(emitted=order, scheduled=cert.placement(a, dec, body))
        row = gate.classify(a, body, refs[gate.CONTROL[int(a.program.paired)]])
        detail[k] = body
        rows[k] = row
        count.update(row.veto)
    census = {
        "details": detail,
        "labels": {k: x.record() for k, x in rows.items()},
        "work": work,
        "selected": gate.choose(list(rows.values())),
        "veto": dict(count),
        "source": sha(encode(get(raw, "before522" if now else "rule517"))),
        "device": False,
        "grant": False,
    }
    same(census, get(raw, "census" + stage))
    return census, rows


def panels(raw, workers):
    menu = actions()
    refs = controls(raw)
    books = {}
    labels = {}
    for t in ("517", "522"):
        work = receipt(raw, workers, menu, t)
        books[t], labels[t] = inspect(raw, t, menu, refs, work)
    need(
        len({x.record()["code"] for rows in labels.values() for x in rows.values()})
        == 256,
        "repeated compiler output",
    )
    base = get(raw, "census497")["observed"]
    flags = get(raw, "decision502")
    interventions = effects.analyze(base, flags["all"], books["517"]["details"])
    same(interventions, get(raw, "ablate519"))
    lifted = cert.compare(books["517"], books["522"]["details"], menu)
    same(lifted, get(raw, "intervention522"))
    old = historical(base, get(raw, "judge497"), flags, get(raw, "report512")["screen"])
    race.validate(old)
    same([v.record() for v in old], get(raw, "pre515")["training"])
    return books, labels, old
