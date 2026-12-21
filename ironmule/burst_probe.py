"""One optional, paired burst ablation nominated from an earlier mixed screen.

Only the execution settings travel. All timings, digests, controls and approvals
must be produced anew on the locally qualified reduction and local CUDA images.
"""

from __future__ import annotations

from . import arrival_policy, evolution
from ._experience_store import DIGEST

VERSION = "paired-burst-v1"


def validate(seed):
    hashes = ("header", "routing", "source", "gguf_sha256")
    if (
        type(seed) is not dict
        or set(seed) != {"version", "plan", "shape", *hashes}
        or seed["version"] != VERSION
        or any(type(seed[k]) is not str or not DIGEST.fullmatch(seed[k]) for k in hashes)
        or type(seed["shape"]) is not list
        or len(seed["shape"]) != 2
        or any(type(n) is not int for n in seed["shape"])
        or seed["shape"][0] not in (128, 256, 512)
        or seed["shape"][1] not in (4, 8, 16, 32, 64, 128)
    ):
        raise ValueError("invalid burst counterprobe binding")
    plan = seed["plan"]
    if (
        type(plan) is not dict
        or set(plan) != set(evolution.BASE) | {"burst", "triple", "gather", "gather_map"}
        or plan["burst"] != 1
        or plan["triple"] != 0
        or plan["tile"] != 0
        or plan["gather"] != 0
    ):
        raise ValueError("expected an untimed, paired burst control")
    arrival_policy.validate(plan["gather_map"], plan["gather"])
    evolution.validate({k: v for k, v in plan.items() if k != "gather_map"})


def bind(screen, champion, history, seed):
    validate(seed)
    if (
        screen["layout"]["sha256"] != seed["header"]
        or screen["layout"]["routing"] != seed["routing"]
        or champion.get("gguf_sha256") != seed["gguf_sha256"]
        or champion.get("shape") != seed["shape"]
        or champion.get("strategy") is not None
        or history[0]["status"] != "passed"
        or history[0]["active"] != screen["layout"]["parent"]
    ):
        raise ValueError("counterprobe needs the matching locally verified reduction")
    screen["wave"]["counterprobe"] = seed


def expand(screen, check_sample):
    """Bracket two fresh observations each. Only burst-off enters the HTTP trial."""
    base, rows = screen["baseline"], screen["rows"]
    on = dict(screen["wave"]["counterprobe"]["plan"], layout=screen["layout"])
    off = dict(on, burst=0)
    order = (base, on, off, off, on, base)
    if screen["tried"] or len(rows) > len(order):
        raise ValueError("not a fresh burst comparison")
    if len(rows) < len(order):
        return order[len(rows)], None
    for row in rows[1:]:
        check_sample(row["sample"], rows[0]["sample"])
    return None, off
