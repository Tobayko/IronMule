"""CPU-only, single claim, two disjoint panels and two negative controls."""

import fcntl
import os
import sys
from contextlib import closing, contextmanager
from pathlib import Path
from unittest.mock import patch

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_cross as plan
from . import dream_cross_transport as transport
from . import dream_ready_study as parent
from . import dream_ready_trial as trial

p, need = plan.p, plan.need


@contextmanager
def fixture(model):
    digest = p.trace.build.LIBS["ggml-cpu"]
    header = p.trace.cpu(model, digest)
    from ironmule.gguf_tokenizer import GgufTokenizer
    from ironmule_product import worker
    from ironmule_product.ggml_bridge import GgmlBridge

    need(
        os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1"
        and not any(k.startswith("IRONMULE_MOE_") for k in os.environ)
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1",
        "lab process",
    )
    libs = Path(os.environ["LLAMA_CPP_LIB_PATH"])
    need(
        all(
            sha((libs / ("lib" + k + s)).read_bytes()) == h
            for k, h in p.trace.build.LIBS.items()
            for s in (".so", ".so.1")
        ),
        "unrecognized native library",
    )
    config = {
        "sequences": {"sequences": 16},
        "settings": {"flash_attn": True, "kv_unified": False},
    }
    with (
        closing(GgufTokenizer(str(model))) as tok,
        patch.object(worker, "THINKING", False),
        closing(GgmlBridge(str(model), tok, speculate=False, gate=config)) as bridge,
    ):
        trial.prev.check(bridge._engine)
        need(
            not bridge._engine.prefill_batch
            and not bridge._idle_thread
            and bridge.gguf_sha256 == p.trace.probe.MODEL,
            "fixture",
        )
        yield header, bridge, tok
    need(p.trace.cpu(model, digest) == header, "platform drift")


def checkpoint(folder, name, payload):
    with (folder / name).open("xb") as f:
        f.write(encode(payload) + b"\n")
        f.flush()
        os.fsync(f.fileno())


def measure(model, bridge, tok, design, folder):
    tasks = plan.enrollment()
    need(p.identity(tasks) == design["reference"], "reference drift")
    rows = trial.reference(bridge._engine, tok, tasks)
    checkpoint(folder, "reference.json", rows)
    raw = {"reference": rows, "waves": [], "stopped": None}
    if not all(row[-1] == "correct" for row in rows):
        raw["stopped"] = "reference"
        return raw
    ref = {row[0]: row[2] for row in rows}
    bridge._engine.prefill_batch = True
    for name, direction, arms, identity in design["schedule"]:
        tasks = plan.panel(name, direction)
        need(identity == p.identity(tasks), "schedule drift")
        for arm in arms:
            print(name, direction, arm, file=sys.stderr, flush=True)
            wave, poll = transport.measure(model, bridge, tok, tasks, arm)
            wave.update(load=name, direction=direction, arm=arm)
            raw["waves"].append([wave, poll])
            checkpoint(folder, f"wave-{len(raw['waves']):02}.json", [wave, poll])
            need(wave["elapsed"] <= design["max_block_ns"], "deadline")
            if any(
                wave["clients"][t.key]["answer"] != t.expected
                or wave["jobs"][t.key]["tokens"] != ref[t.key]
                or wave["jobs"][t.key]["reason"] != "eos"
                for t in tasks
            ):
                raw["stopped"] = "quality"
                return raw
    return raw


def collect(model, store):
    parent.review(model, store)
    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        db.verify()
        plan.history(db)
        anchor, design = plan.design(db)
        need(
            not any(plan.record(db, k) for k in ("bound", "result", "decision")),
            "spent claim",
        )
        plan.save(db, "bound", design["trial"], design, [anchor])
        folder = store / "cross-wave"
        folder.mkdir(mode=0o700)
        with fixture(model) as (header, bridge, tok):
            raw = measure(model, bridge, tok, design, folder)
        need(plan.design(db) == (anchor, design), "source drift")
        return {**header, "plan": sha(encode(design)), **raw}
    finally:
        os.close(fd)
