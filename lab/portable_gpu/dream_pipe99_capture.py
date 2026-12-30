"""One external writer. Persist individual responses before any learning."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_pipe99_worker as worker

plan, need = worker.plan, worker.need
p = plan.p
SERIAL = "8a52999cb24a51a01acd76c9da9b19a1fda26da79317060935895249c2a7e081"
DESIGN = "432cff026e5bfba7d918ffc7e8a05ea3c43853c813de8be53e3879fd60dda4cc"


def bind(db, folder, *, restore=False):
    blobs = {
        k: plan.proof.pinned(folder, k, v)
        for k, v in (
            ("serial.json", SERIAL),
            ("protocol.md", plan.PIN),
            ("design.md", DESIGN),
        )
    }
    serial = plan.proof.training_history._json(blobs["serial.json"])
    plan.verify(serial)
    fixed = plan.mandate()
    need(restore or p.plan.record(db, "pipe99_serial_claim"), "not enrolled")
    sid = p.plan.save(db, "pipe99_serial_claim", fixed["scope"], fixed, plan.deps(db))
    rid = p.plan.save(
        db,
        "pipe99_enrollment",
        fixed["scope"],
        {"pins": {k: sha(v) for k, v in blobs.items()}, **p.plan.DENY},
        [sid],
        blobs,
    )
    return rid, serial


def mandate():
    return {
        "scope": p.scope(
            "pipe99_capture",
            "pipe99_worker",
            "pipe99_plan",
            "match_worker",
            "ready_transport",
        ),
        "serial": SERIAL,
        "parent": sha(encode(plan.mandate())),
        "design": DESIGN,
        "waves": 80,
        **p.plan.DENY,
    }


def exposed(r):
    _, case, _ = r["spec"]
    return case in ("R", "E", "S") and not r["polls"][0][2]


def fit(train):
    need(
        [[r["spec"] for r in b] for b in train]
        == [
            [[panel, case, k] for k in order] for panel, case, order in plan.specs(True)
        ],
        "changed training",
    )
    rows = {
        k: [
            r
            for b in train
            for r in b
            if r["spec"][-1] == k and r["spec"][1] in ("R", "E") and exposed(r)
        ]
        for k in "BC"
    }
    count = {k: len(v) for k, v in rows.items()}
    catches = {k: sum(r["counts"]["calls"] for r in v) for k, v in rows.items()}
    probs = {k: (catches[k] + 0.5) / (count[k] + 1) for k in rows}
    seconds = {
        k: sum(max(t for t, h in r["done"].values()) - r["sent"][0] for r in v)
        / len(v)
        / 1e9
        if v
        else None
        for k, v in rows.items()
    }
    return {
        "source": sha(encode(train)),
        "count": count,
        "paired": catches,
        "prob": probs,
        "pooled": (sum(catches.values()) + 0.5) / (sum(count.values()) + 1),
        "seconds": seconds,
        "choice": max(probs, key=probs.get) if all(count.values()) else None,
        "fastest": min(seconds, key=seconds.get) if all(count.values()) else None,
        **p.plan.DENY,
    }


def exchange(child, spec):
    initial, join = worker.packets(*spec)

    def write(raw):
        start = time.monotonic_ns()
        need(os.write(child.stdin.fileno(), raw) == len(raw), "short write")
        return [start, time.monotonic_ns()]

    packet = encode(initial) + b"\n"
    extra = encode(join) + b"\n"
    need(
        max(len(packet), len(extra))
        <= os.fpathconf(child.stdin.fileno(), "PC_PIPE_BUF"),
        "packet exceeds atomic bound",
    )
    need(child.stdout.readline(1024) == b"READY\n", "worker not ready")
    start = write(packet)
    more = None
    if join is not None:
        need(child.stdout.readline(1024) == b"JOIN\n", "missing release")
        more = write(extra)
    response = plan.proof.training_history._json(child.stdout.readline(65536))
    return {**response, "sent": start, "joined": more}


def check(r, spec, serial):
    need(
        r["spec"] == list(spec) and r["end"] - r["sent"][0] < 30_000_000_000,
        "worker identity or overrun",
    )
    for t in plan.group(*spec[:2]):
        key = t.key
        frames = r["frames"][key]
        need(
            [v for _, v, _ in frames] == serial["reference"][key][2]
            and "".join(v for _, _, v in frames) == t.expected
            and r["done"][key][1] == serial["reference"][key][1],
            "worker answer drift",
        )
    need(
        r["counts"]["calls"] == sum(c[2] == 298 for c in r["calls"])
        and r["counts"]["calls"] in (0, 1),
        "paired path drift",
    )


def run(model_path, store, folder, receipts):
    fixed = mandate()
    with p.locked(store) as db:
        rid, serial = bind(db, folder)
        need(
            not any(receipts.iterdir())
            and serial["cpu"] == plan.base.ref.environment(model_path),
            "foreign run",
        )
        cid = p.claim(db, "pipe99_claim", fixed["scope"], fixed, [rid])

    def save(name, row):
        with (receipts / (name + ".json")).open("xb") as f:
            f.write(encode(row) + b"\n")

    with subprocess.Popen(
        [sys.executable, "-B", "-u", "-m", worker.__name__, str(model_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as child:
        try:

            def stage(first):
                blocks = []
                for panel, case, order in plan.specs(first):
                    block = []
                    for arm in order:
                        spec = (panel, case, arm)
                        print("begin", *spec, file=sys.stderr, flush=True)
                        r = exchange(child, spec)
                        save(f"{panel}-{case}-{arm}", r)
                        check(r, spec, serial)
                        block.append(r)
                        print("verified", *spec, file=sys.stderr, flush=True)
                    blocks.append(block)
                return blocks

            train = stage(True)
            weights = fit(train)
            with p.locked(store) as db:
                p.plan.save(db, "pipe99_fit", fixed["scope"], weights, [cid, rid])
            save("fit", weights)
            print("committed", sha(encode(weights)), file=sys.stderr, flush=True)
            held = stage(False)
            child.stdin.close()
            need(
                child.wait(timeout=30) == 0 and not child.stdout.read(1),
                "unexpected child exit",
            )
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    need(
        fixed == mandate()
        and weights == fit(train)
        and serial["cpu"] == plan.base.ref.environment(model_path),
        "changed capture",
    )
    return {
        "scope": sha(encode(fixed)),
        "train": train,
        "fit": weights,
        "held": held,
        **p.plan.DENY,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("model_path", "store", "folder", "receipts"):
        cli.add_argument("--" + arg, type=Path, required=True)
    print(encode(run(**vars(cli.parse_args()))).decode())
