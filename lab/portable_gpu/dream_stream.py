"""One diagnostic budget linked to the preceding endpoint analysis."""

import fcntl
import os
from contextlib import contextmanager
from pathlib import Path

from ironmule._experience_store import encode, sha
from ironmule.experience import Memory

from . import dream_cold as plan
from . import dream_ready as ready
from . import paired_35b as http

PARENT = "b619a8c95cf6ba4ebe67aa72911c6784e092042876b7ce208578ccce242085b6"
need = ready.need
ROOT = Path(__file__).parent
ORDERS = ("ACXF", "CFAX", "FXCA", "XAFC")
CASES = ("copy1", "long", "copy14", "short")


def panels():
    # Four cyclically balanced positions separately for the two workloads.
    for i, case in enumerate(CASES):
        for j, seed in enumerate(http.SEEDS):
            yield seed, case, ORDERS[((i // 2) * 2 + j + (i % 2)) % 4]


def tasks(seed, case):
    need(seed in http.SEEDS and case in CASES, "outside stream panel")
    copy, quality = http._workload(seed)
    if case.startswith("copy"):
        return copy[0 if case == "copy1" else 13]
    return quality[-1][:: 1 if case == "long" else -1]


def identity(task):
    return sha(encode([task.key, task.prompt, task.expected, task.limit]))


def unique():
    return {identity(t): t for seed, case, _ in panels() for t in tasks(seed, case)}


def decode(tok, t, ids):
    eos = set(tok.eos_token_ids)
    need(
        type(ids) is list
        and 2 <= len(ids) <= t.limit
        and all(type(x) is int and 0 <= x < tok.n_vocab for x in ids)
        and not eos.intersection(ids[:-1]),
        "bad serial or stream tokens",
    )
    stop = ids[-1] in eos
    need(stop or len(ids) == t.limit, "unfinished")
    text = tok.decode(ids[:-1] if stop else ids)
    return text, bool(stop and t.grade(text))


def design(db):
    last = plan.record(db, "slack")
    need(
        last
        and sha(encode(last["payload"])) == PARENT
        and last["payload"]["decision"]["next"] == "trace_both_streams",
        "wrong endpoint lesson",
    )
    return last["id"], {
        "parent": PARENT,
        "proposal": last["payload"]["decision"]["proposal"],
        "panels": [
            [s, k, o, [identity(t) for t in tasks(s, k)]] for s, k, o in panels()
        ],
        "max_wave_ns": 65_000_000_000,
        "require_same_route": True,
        "forecast": [
            "short_prompt_processed_second_when_ready_together",
            "peer_prefill_overlap",
            "copy_after_both_first_majority",
        ],
        "causal_proof": False,
        "gpu": False,
        **plan.DENY,
    }


def scope(*names):
    paths = [
        Path(__file__),
        Path(http.__file__),
        Path(ready.__file__),
        Path(ready.trace.__file__),
        Path(ready.trace.probe.__file__),
    ]
    paths.extend(ROOT / ("dream_" + name + ".py") for name in names)
    base = ROOT.parent.parent
    paths.extend(
        base / k
        for k in (
            "ironmule/ggml_engine.py",
            "ironmule_product/worker.py",
            "ironmule_product/ggml_bridge.py",
            "ironmule_product/service.py",
            "ironmule_product/http_server.py",
            "ironmule_product/queue_arrivals.py",
        )
    )
    return {str(p.relative_to(base)): sha(p.read_bytes()) for p in paths}


@contextmanager
def locked(store):
    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        db.verify()
        yield db
        db.verify()
    finally:
        os.close(fd)


def claim(db, name, code, fixed, deps):
    need(plan.record(db, name) is None, "diagnostic already consumed")
    return plan.save(db, name, code, fixed, deps)
