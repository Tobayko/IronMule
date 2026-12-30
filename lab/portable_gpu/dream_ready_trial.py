"""One CPU-only HTTP diagnostic with fresh tasks and a strict serial precheck."""

import argparse
import fcntl
import os
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_ready as p
from . import dream_ready_plan as plan
from . import dream_wave_study as parent
from . import dream_wave_worker as prev

need = p.need


def reference(e, tok, tasks):
    from ironmule.ggml_engine import Job

    rows = []
    for t in tasks:
        ids = p.render(tok, t)
        job = Job(ids, t.limit)
        prev.check(e)
        result = e.run([job], admit=None)
        prev.check(e)
        need(result == [job] and not job.reused, "reference")
        rows.append(
            [
                t.key,
                sha(encode(ids)),
                job.tokens,
                job.reason,
                p.quality(tok, t, job.tokens, job.reason),
            ]
        )
    return rows


def split(groups):
    def singles(fresh):
        for group in groups(fresh):
            for item in group:
                yield [item]

    return singles


def measure(model, bridge, tok, design):
    from . import dream_ready_http as http

    e = bridge._engine
    family = design["family"]
    holdout = plan.tasks(family, "all", 0) + plan.tasks(family, "pair", 0)
    need(
        p.identity(holdout) == design["reference"]
        and not e.prefill_batch
        and not bridge._idle_thread
        and bridge.gguf_sha256 == p.trace.probe.MODEL,
        "private CPU fixture",
    )
    rows = reference(e, tok, holdout)
    waves = []
    result = {"reference": rows, "waves": waves, "stopped": None}
    if not all(row[-1] == "correct" for row in rows):
        result["stopped"] = "reference"
        return result
    e.prefill_batch = True
    for load, direction, order, lead in plan.schedule():
        tasks = plan.tasks(family, load, direction)
        for arm in order:
            print(load, direction, arm, file=sys.stderr, flush=True)
            route = e._prefill_groups
            with patch.object(
                e, "_prefill_groups", split(route) if arm == "S" else route
            ):
                before = p.trace.probe._counts(e)
                wave = http.wave(model, bridge, tok, tasks, lead, arm in "FS")
                counts = {k: v - before[k] for k, v in p.trace.probe._counts(e).items()}
            need(wave["elapsed"] <= design["max_block_ns"], "diagnostic deadline")
            waves.append(
                {
                    "load": load,
                    "direction": direction,
                    "arm": arm,
                    "counts": counts,
                    **wave,
                }
            )
            if any(
                wave["clients"][t.key]["answer"] != t.expected
                or wave["jobs"][t.key]["tokens"] != r[2]
                for t in tasks
                for r in rows
                if r[0] == t.key
            ):
                result["stopped"] = "quality"
                return result
    return result


def run(model, db):
    digest = p.trace.build.LIBS["ggml-cpu"]
    header = p.trace.cpu(model, digest)
    from ironmule.gguf_tokenizer import GgufTokenizer
    from ironmule_product import worker
    from ironmule_product.ggml_bridge import GgmlBridge

    need(
        os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1"
        and not any(k.startswith("IRONMULE_MOE_") for k in os.environ),
        "process settings",
    )
    libs = Path(os.environ["LLAMA_CPP_LIB_PATH"])
    for k, h in p.trace.build.LIBS.items():
        need(
            all(
                sha((libs / ("lib" + k + s)).read_bytes()) == h
                for s in (".so", ".so.1")
            ),
            "native library",
        )
    scope = plan.scope()
    with closing(GgufTokenizer(str(model))) as tok:
        receipt, gate = plan.enroll(db, tok)
        design = plan.proposal(gate)
        need(
            not any(p.record(db, s) for s in ("dispatch", "http", "decision")),
            "spent diagnostic",
        )
        db.append("ready.dispatch", scope, design, dependencies=[receipt])
        config = {
            "sequences": {"sequences": 16},
            "settings": {"flash_attn": True, "kv_unified": False},
        }
        with (
            patch.object(worker, "THINKING", False),
            closing(
                GgmlBridge(str(model), tok, speculate=False, gate=config)
            ) as bridge,
        ):
            result = measure(model, bridge, tok, design)
    need(plan.scope() == scope and p.trace.cpu(model, digest) == header, "source drift")
    return {**header, "plan": sha(encode(design)), **result}


def collect(model, store):
    parent.review(model, store)
    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(model.resolve(strict=True), Memory(store / "experience"))
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--collect", action="store_true", required=True)
    opts = parser.parse_args()
    print(encode(collect(opts.model, opts.store)).decode())
