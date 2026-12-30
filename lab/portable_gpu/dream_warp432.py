"""Derive a pair of producer programs and four gather paths per predecessor.

This is a plan for the offline toolchain. A conditional row, a performance
suggestion or an unverified predecessor cannot turn into a code fragment.
"""

import json

from ironmule import warp_exchange as exchange
from ironmule._experience_store import encode, sha

from . import dream_matrix418 as old
from . import dream_matrix423_memory as parent
from .dream_match import need

PROTOCOL = "95ac0f37b3c31dbad53c20ea082e34321922c658d4dd87d51c099d99b53cf3d9"
LINKS = {
    k: parent.PINS[k] for k in ("begin418.json", "attest421.json", "policy417.json")
}
PARENTS = ("lxm", "xm")
ACTIONS = ("s1", "f0", "f1", "h0", "h1")
ARMS = tuple(x + u for x in PARENTS for u in ACTIONS)
TRANSPORT = {"s": "shared_float2", "f": "warp_float2", "h": "warp_half2"}


def _verify(doc):
    schedule = old.planner.plan(doc)
    need(encode(schedule) + b"\n" == doc["policy417.json"], "different writer search")
    records = json.loads(doc["attest421.json"])["study"]
    frontier = records["second"]
    controls = json.loads(doc["begin418.json"])["sources"]
    images = {}
    for name in PARENTS:
        row = frontier["images"][name]
        model = row["bank_model"]
        cfg = schedule["cases"][name]
        need(
            name in records["address_models"]
            and name in frontier["consistent"]
            and not row["rejection"]
            and not row["qualified"]
            and not row["dynamic_execution"]
            and row["coordinates_verified"]
            and row["producer_audited"]
            and row["sum_order"] == list(range(8))
            and row["extra_bank_rounds"] == 0
            and row["shared_waves"] == 850
            and model["read_D"]["waves"] == 256
            and model["write_D"]["waves"] == 64
            and cfg["x"]
            and not cfg["y"]
            and cfg["row"] == 52
            and cfg["bounds"] is None
            and row["shared_bytes"] == cfg["shared_bytes"] == 28960,
            "unsupported coefficient transport",
        )
        images[name] = {
            "code": row["code"],
            "loop_sites": row["loop_sites"],
            "registers": row["registers"],
            "shared_bytes": row["shared_bytes"],
            "shared_waves": row["shared_waves"],
            "source": controls[name]["header"],
            "rows": cfg["row_order"],
            "right_operand": cfg["rhs"],
            "conversions": [row["producer_half"], row["consumer_half"]],
        }
    need(
        images[PARENTS[0]]["rows"] == images[PARENTS[1]]["rows"],
        "different header assignments",
    )
    return images


def plan(doc):
    for k, v in {**LINKS, "protocol432.md": PROTOCOL}.items():
        need(sha(doc[k]) == v, "changed transport protocol")
    inputs = _verify(doc)
    schedules = exchange.synthesize(inputs[PARENTS[0]]["rows"])
    want = schedules["chosen"]
    previous = schedules["previous"]
    need(
        want["bits"] != previous["bits"]
        and want["request_cost"] < previous["request_cost"],
        "no new exchange",
    )
    cases = {}
    for key in ARMS:
        base = key[:-2]
        route = key[-2]
        changed = key[-1] == "1"
        spec = inputs[base]
        order = want if changed else previous
        cases[key] = {
            "base": base,
            "mode": TRANSPORT[route],
            "updated": changed,
            "owner": order["bits"],
            "other_owner": base + route + "0" if changed and route != "s" else None,
            "pitch": 52,
            "rhs": spec["right_operand"],
            "prediction": {
                "shared_bytes": spec["shared_bytes"],
                "shared_waves": spec["shared_waves"]
                if route == "s"
                else spec["shared_waves"] - 320,
                "shuffle_sites": {"s": 0, "f": 32, "h": 16}[route],
                "producer_conversions": 0 if route == "h" else spec["conversions"][0],
                "consumer_conversions": spec["conversions"][1]
                + (32 if route == "h" else 0),
                "fewer_index_ops": True if changed and route != "s" else None,
                "nanoseconds": None,
            },
        }
    return {
        "schema": "ironmule.warp-exchange/1",
        "protocol": PROTOCOL,
        "parents": inputs,
        "schedule": schedules,
        "cases": cases,
        "order": list(ARMS),
        "trials": len(ARMS),
        "compilation_only": True,
        "adopt": False,
        "activation_allowed": False,
        "device_execution": False,
        "launch_authorized": False,
        "g2": False,
    }
