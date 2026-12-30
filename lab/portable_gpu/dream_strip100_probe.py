"""One untimed native exposure and equality screen on real cold prompts."""

import argparse
import ctypes as C
import os
import sys
import time
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_strip100_plan as plan

need, p = plan.need, plan.p
native = plan.native
SERIAL = "63e8223b2721719fa88955b31667a4c966dde4529420487cc46d10d685e3a71c"
COUNTS = ("nodes", "tickets", "pieces", "checked", "ns", "bad")
WIDTH = {"A": 448, "X": 448, "B": 112, "C": 32, "Q": -1}


class Stats(C.Structure):
    _fields_ = [(s, C.c_int64) for s in COUNTS] + [("masks", C.c_int64 * 64)]


def library(pin):
    path = Path(os.environ["LLAMA_CPP_LIB_PATH"]) / "libggml-cpu.so.1"
    need(sha(path.read_bytes()) == pin, "modified native library")
    lib = C.CDLL(str(path))
    lib.im100_begin.argtypes = [C.c_int, C.c_int]
    lib.im100_begin.restype = C.c_int
    lib.im100_end.argtypes = [C.c_int]
    lib.im100_end.restype = C.POINTER(Stats)
    return lib


def invoke(lib, arm):
    def call(e, rows):
        need(lib.im100_begin(WIDTH[arm], len(rows)) == 1, "native state")
        try:
            a = time.monotonic_ns()
            picks = e._decode(rows)
            b = time.monotonic_ns()
        finally:
            parts = []
            for thread in (0, 1):
                result = lib.im100_end(thread).contents
                parts.append(
                    [
                        *[getattr(result, k) for k in COUNTS],
                        list(result.masks[: result.nodes]),
                    ]
                )
        return picks, [b - a, parts]

    return call


def verify_cost(cost, n, arm):
    ns, parts = cost
    need(
        type(ns) is int
        and 0 < ns < 30_000_000_000
        and len(parts) == 2
        and all(
            len(v) == 7 and all(type(t) is int and t >= 0 for t in v[:6]) for v in parts
        ),
        "missing CPU clocks",
    )
    if n in (1, 2):
        need(
            encode(parts) == encode([[0, 0, 0, 0, 0, 0, []]] * 2),
            "unexpected decode change",
        )
        return 0
    need(n in plan.ROWS and arm in WIDTH, "unknown shape")
    width = WIDTH[arm]
    factor = 448 // width if width > 0 else 1 + 4 + 14
    for i, (nodes, tickets, pieces, checked, elapsed, bad, masks) in enumerate(parts):
        need(
            nodes == len(masks) == 46
            and not bad
            and all(type(v) is int and 0 < v < 256 and v & (1 << i) for v in masks)
            and tickets == sum(v.bit_count() for v in masks)
            and pieces == factor * tickets,
            "missing or overlapping tickets",
        )
        if arm == "Q":
            need(elapsed == 0 and checked == tickets * n * 448 * 2, "missing bit check")
        else:
            need(checked == 0 and 0 < elapsed <= ns, "untimed or shadowed run")
    for a, b in zip(parts[0][6], parts[1][6], strict=True):
        need(a & b == 0 and a | b == 255, "ticket overlap or gap")
    return sum(v[4] for v in parts)


def validate(serial, panel, n, arm, rows):
    stock = serial["paths"][f"{panel}-{n}"]
    need(len(rows) == len(stock) == 6, "truncated sequence")
    for i, (r, base) in enumerate(zip(rows, stock, strict=True)):
        need(
            encode(r[:3]) == encode(base[:3]) and len(r) == 4,
            "row, token or full logit drift",
        )
        verify_cost(r[3], n if not i else len(base[1]), arm)


def verify_serial(d):
    jobs = [j for panel in range(5) for j in plan.tasks(panel)]
    need(
        set(d) == {"ids", "expect", "stops", "paths", "cpu", "scope"}
        and d["scope"] == sha(encode(plan.mandate()))
        and d["ids"].keys() == d["expect"].keys() == {j.key for j in jobs}
        and len(d["paths"]) == 20
        and encode(d["stops"]) == encode([248044, 248046, 248063, 248064, 248065])
        and len({sha(encode(v)) for v in d["ids"].values()}) == 25,
        "wrong preflight",
    )
    for j in jobs:
        ids = d["ids"][j.key]
        out = d["expect"][j.key]
        need(
            len(ids) == int(j.key.split(".")[1])
            and len(out) == 5
            and all(type(t) is int and 0 <= t < 248320 for t in ids + out)
            and not set(out) & set(d["stops"]),
            "invalid job",
        )
    for panel in range(5):
        for n in plan.ROWS:
            keys = [t.key for t in plan.group(panel, n)]
            rows = d["paths"][f"{panel}-{n}"]
            need(len(rows) == 6, "incomplete stock sequence")
            picks = []
            for step, (digest, values, logits, cost) in enumerate(rows):
                expected = plan.rows_for(d, keys, step, picks)
                need(
                    cost is None
                    and digest == sha(encode(expected))
                    and len(logits) == len(keys) == len(values)
                    and all(
                        type(t) is int
                        and (t == d["expect"][k][step] if step < 5 else t in d["stops"])
                        for k, t in zip(keys, values, strict=True)
                    )
                    and all(
                        type(h) is str and len(h) == 64 and len(bytes.fromhex(h)) == 32
                        for h in logits
                    ),
                    "untrusted stock prompt",
                )
                picks = values


def bind(db, folder, *, restore=False):
    blobs, kernel = plan.load(folder)
    blobs["serial.json"] = plan.proof.pinned(folder, "serial.json", SERIAL)
    d = plan.proof.training_history._json(blobs["serial.json"])
    verify_serial(d)
    need(
        sha(encode(d["cpu"])) == p.plan.record(db, "pipe99_lesson")["payload"]["cpu"],
        "foreign stock",
    )
    fixed = plan.mandate()
    need(restore or p.plan.record(db, "strip100_reference_claim"), "no reference")
    sid = p.plan.save(
        db, "strip100_reference_claim", fixed["scope"], fixed, plan.deps(db)
    )
    rid = p.plan.save(
        db,
        "strip100_enrollment",
        fixed["scope"],
        {"pins": {k: sha(v) for k, v in blobs.items()}, **p.plan.DENY},
        [sid],
        blobs,
    )
    return rid, d, kernel


def mandate():
    return {
        "scope": p.scope(
            "strip100_native",
            "strip100_probe",
            "strip100_plan",
            "native_profile",
            "stream_reference",
        ),
        "stock": SERIAL,
        "parent": sha(encode(plan.mandate())),
        **p.plan.DENY,
    }


def environment(model, kernel, serial):
    cpu = native.history.trace.cpu(model, kernel["binary"])
    need(
        encode(cpu)
        == encode(
            {
                **serial["cpu"],
                "native": {**serial["cpu"]["native"], "backend/CPU": kernel["binary"]},
            }
        ),
        "unexpected environment",
    )
    return cpu


def run(model, store, folder, receipts):
    fixed = mandate()
    with p.locked(store) as db:
        rid, serial, kernel = bind(db, folder)
        cpu = environment(model, kernel, serial)
        need(not any(receipts.iterdir()), "foreign preflight")
        p.claim(db, "strip100_probe_claim", fixed["scope"], fixed, [rid])
    lib = library(kernel["binary"])
    samples = {}
    with plan.base.ref.backend(model) as (bridge, _):
        for n in plan.ROWS:
            rows = plan.execute(bridge._engine, serial, 0, n, invoke(lib, "Q"))
            with (receipts / f"{n}.json").open("xb") as f:
                f.write(encode(rows) + b"\n")
            samples[str(n)] = rows
            print(
                "native",
                n,
                rows[0][-1][1][0][:6],
                rows[0][-1][1][1][:6],
                file=sys.stderr,
                flush=True,
            )
    for n in plan.ROWS:
        validate(serial, 0, n, "Q", samples[str(n)])
    need(
        fixed == mandate() and cpu == environment(model, kernel, serial), "probe drift"
    )
    return {"scope": sha(encode(fixed)), "cpu": cpu, "samples": samples, **p.plan.DENY}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("model", "store", "folder", "receipts"):
        cli.add_argument("--" + arg, type=Path, required=True)
    print(encode(run(**vars(cli.parse_args()))).decode())
