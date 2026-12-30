"""V352 preflight. Compare all warm reference digests to the separate intervention."""

from ironmule._experience_store import encode, sha

from . import dream_sparse_archive as prior
from . import dream_sparse_fault as fault
from .dream_match import need

PLAN = "1eb7713d6d415813baad93f8d0ea2fb15209da4630bd00ab5fac9b69d18e0876"
MODULE = "lab.portable_gpu.dream_sparse_ready"
same = prior.same
panel = prior.panel
load = prior.load


def sequence(timed):
    return prior.sequence(timed, 352)


def preamble(raw):
    need(sha(raw["plan352.json"]) == PLAN, "unrecognized sparse correction")
    old, staged, build_ns = prior.preamble(raw)
    verified = fault.intervention(raw, old, staged)
    same(load(raw, "fault351"), verified)
    plan = load(raw, "plan352")
    worker = sha((prior.ROOT / "dream_sparse_ready.py").read_bytes())
    same(
        plan,
        old
        | {
            "sequence": [n for s, i, n in sequence(True)],
            "worker": worker,
            "sandbox": sha(raw["record352.py"]),
            "runner": sha(raw["launch352.py"]),
            "watcher": sha(raw["gate352.py"]),
            "spec": sha(raw["pre352.md"]),
            "parent": prior.PLAN,
            "intervention": sha(raw["fault351.json"]),
            "diagnosis": sha((prior.ROOT / "dream_sparse_fault.py").read_bytes()),
            "stamp": plan["stamp"],
        },
    )
    need(
        panel.check.number(plan["stamp"])
        and plan["stamp"] > verified["end"]
        and raw["record352.py"]
        == raw["record350.py"].replace(b"dream_sparse_worker", b"dream_sparse_ready")
        and raw["pre352.md"].endswith(raw["pre350.md"]),
        "changed sandbox, criteria or chronology",
    )
    manifest = load(raw, "staged350")
    manifest[prior.MODULE.replace(".", "/") + ".py"] = old["worker"]
    manifest[MODULE.replace(".", "/") + ".py"] = worker
    return plan, sha(encode(manifest)), build_ns


def known_answer(sessions, frames):
    for stage in ("checked", "exact"):
        edge = sessions[stage, 0]["synthetic"]
        panel.vector(edge, 7)
        for probe, frame in zip(edge, frames, strict=True):
            group = probe["witness"]
            same(group["output"], frame["output"])
            same(
                sha(encode({k: v for k, v in group.items() if k != "output"})),
                frame["inputs"],
            )


def evidence(raw, timed):
    q, sessions, held, resources = prior._sessions(
        raw, timed, 352, *preamble(raw), MODULE, PLAN
    )
    known_answer(sessions, load(raw, "fault351")["frames"])
    results = panel.evaluate(sessions, *held) if timed else {}
    return q, results, resources
