"""Read-only replay of one isolated device panel. No release or adoption.

The operator authenticates transport and attribution separately. Even an
all-positive screen is not a service, task, accuracy or token comparison.
"""

import json
from statistics import median

from . import dream_device284 as d
from . import dream_device285_work as work

need = d.need
FIRST = "fe181ebe8434c279dd7b87371333671c0045327d3c49df4a02208fd0a1acd3a8"
FINAL = "d9b7a5449e60169d205ce654ba1d1573d9154ec50cd58215d92c93ed33fa7d09"
MODULES = "fb8aea7063aaf752c726c9bd3d775a26c5961420647944dbb5ae23e3b0365ef8"
TIMED = len(d.LENGTHS) * len(d.ORDERS) * (len(d.ARMS) - 1) * d.ROUNDS * 3
LAUNCHES = TIMED * d.INNER + len(d.LENGTHS) * (2 + len(d.ARMS))


def integer(i):
    need(type(i) is int and i >= 0, "unexpected number")
    return i


def sha(s):
    need(
        type(s) is str
        and len(s) == 64
        and bytes.fromhex(s).hex() == s
        and s != "0" * 64,
        "unexpected digest",
    )
    return s


def strict(raw):
    need(type(raw) is bytes and 0 < len(raw) < 2 << 20, "unbounded output")
    result = json.loads(raw)
    need(d.encode(result) + b"\n" == raw, "noncanonical or duplicate field")
    return result


def bytes_used(spec):
    """Include input padding, oracle, destinations and both guard regions."""
    amount = 2 * (d.BANK + 8192)
    for record in spec["panels"]:
        n = record["n"]
        amount += n * 8 * (16 * 144 + 4 + 512 * 4) + 144 * 8 + 32 + (256 + n) * 16
        amount += len(record["slots"]) * 512 * 12 + 6 * 8192
    return amount


def _device(doc, info, spec):
    isolation = doc["isolation"]
    need(
        d.encode(isolation)
        == d.encode(
            {
                "start": FIRST,
                "seal": FINAL,
                "uid": 65534,
                "gid": 65534,
                "limits": {
                    "CORE": 0,
                    "CPU": 150,
                    "FSIZE": 0,
                    "NOFILE": 256,
                    "NPROC": 64,
                },
            }
        ),
        "wrong worker privileges",
    )
    device = doc["device"]
    a = device["attributes"]
    need(
        set(device) == {"attributes", "driver", "name", "total", "free_before"}
        and device["name"] == "NVIDIA RTX A6000"
        and integer(device["driver"]) >= 12080
        and integer(device["total"]) >= 46 << 30
        and type(a) is list
        and len(a) == 6
        and a[:4] == [8, 6, 84, 32]
        and all(integer(v) > 0 for v in a)
        and a[4] >= 41248
        and a[5] >= 256,
        "unverified device",
    )
    free = [
        integer(device["free_before"]),
        integer(doc["free_ready"]),
        integer(doc["free_end"]),
    ]
    need(
        44 << 30 <= min(free) <= max(free) <= device["total"] <= 50 << 30
        and integer(doc["allocated_bytes"]) == bytes_used(spec)
        and abs(free[2] - free[1]) <= 128 << 20,
        "memory telemetry",
    )
    need(
        set(info) == set(doc["modules"]) == {*d.ARMS, "oracle"}, "incomplete inventory"
    )
    for arm, entry in info.items():
        module = doc["modules"][arm]
        need(
            set(module)
            == {
                "threads",
                "shared",
                "constant",
                "local",
                "registers",
                "ptx",
                "sm",
                "active",
                "dynamic",
                "image",
                "symbol",
            }
            and module["image"] == entry["image"]
            and module["symbol"] == entry["name"]
            and integer(module["dynamic"]) == d.SMEM.get(arm, 0)
            and integer(module["registers"]) == entry["registers"]
            and integer(module["threads"]) == 256
            and integer(module["sm"]) == 86
            and 1 <= integer(module["active"]) <= 6
            and integer(module["constant"]) <= 65536
            and integer(module["shared"]) + module["dynamic"] <= 49152
            and integer(module["local"]) == 0
            and 0 <= integer(module["ptx"]) < 200,
            "wrong function or spill",
        )


def _header(doc, nonce):
    fixed = {
        "schema": "ironmule.sm86-windows/1",
        "nonce": sha(nonce),
        "policy": d.POLICY,
        "spec": work.SPEC,
        "steps": d.INNER,
        "rounds": d.ROUNDS,
        "qualified": False,
        "service": False,
        "accepted": False,
        "step": "closed",
        "order": d.rank(range(len(d.LENGTHS)), "panels"),
        "launches": LAUNCHES,
    }
    need(
        set(doc)
        == {
            *fixed,
            "isolation",
            "device",
            "free_ready",
            "free_end",
            "allocated_bytes",
            "wall_ns",
            "modules",
            "panels",
        }
        and d.encode({k: doc[k] for k in fixed}) == d.encode(fixed)
        and 0 < integer(doc["wall_ns"]) <= 180 * 10**9,
        "incomplete device run",
    )


def replay(raw, nonce, spec_bytes, info):
    need(
        d.digest(d.encode(info)) == MODULES and d.digest(spec_bytes) == work.SPEC,
        "unbound study",
    )
    spec = strict(spec_bytes)
    doc = strict(raw)
    _header(doc, nonce)
    _device(doc, info, spec)
    seen = set()
    records = {}
    elapsed = 0
    witnesses = 0
    need(
        type(doc["panels"]) is list and len(doc["panels"]) == len(d.LENGTHS),
        "incomplete shapes",
    )
    for i, record in enumerate(doc["panels"]):
        need(
            set(record) == {"i", "position", "reference", "warm", "windows"}
            and integer(record["i"]) == i
            and record["position"] == "finished",
            "incomplete panel",
        )
        original = sha(record["warm"][0][1])
        oracle = sha(record["reference"])
        need(
            original not in seen
            and oracle not in seen
            and original != oracle
            and record["warm"] == [[arm, original] for arm in (*d.ARMS, "routed")],
            "numeric or coverage failure",
        )
        seen.update((original, oracle))
        witnesses += len(spec["panels"][i]["slots"]) * 512
        need(type(record["windows"]) is list, "missing windows")
        for (r, arm, order), window in zip(d.blocks(i), record["windows"], strict=True):
            need(
                type(window) is list
                and len(window) == 4
                and integer(window[0]) == r
                and window[1:3] == [arm, order]
                and type(window[3]) is list
                and len(window[3]) == 3,
                "wrong order",
            )
            control = []
            candidate = None
            for letter, row in zip(order, window[3], strict=True):
                name, ns, wall, identity = row
                need(
                    identity == original
                    and name == (arm if letter == "B" else "routed")
                    and 0 < integer(ns) <= 1_000_000_000
                    and 0 < integer(wall)
                    and ns <= wall + 100_000,
                    "output or clock",
                )
                elapsed += wall
                if letter == "B":
                    candidate = ns
                else:
                    control.append(ns)
            records.setdefault((i, arm, order), []).append((candidate, *control))
    need(
        0 < elapsed <= doc["wall_ns"] and witnesses == 64512, "clock or shape conflict"
    )
    return doc, records


def comparison(observed, baseline):
    # Nearest-rank p95 of eleven equals the worst. Keep both fields explicit.
    need(
        len(observed) == len(baseline) == d.ROUNDS
        and all(type(x) is int and x > 0 for x in (*observed, *baseline)),
        "incomplete measurements",
    )

    def stats(x):
        values = sorted(x)
        return [
            values[len(values) // 2],
            values[(95 * len(values) + 99) // 100 - 1],
            values[-1],
        ]

    b, a = stats(observed), stats(baseline)
    return {
        "candidate_ns": b,
        "control_ns": a,
        "faster_pairs": sum(x < y for x, y in zip(observed, baseline, strict=True)),
        "pass": b[0] < a[0] and b[1] <= a[1] and b[2] <= a[2],
        "median_delta_ppm": round((b[0] - a[0]) * 1_000_000 / a[0]),
    }


def summarize(doc, records):
    arms = {}
    for arm in d.ARMS[1:]:
        outcomes = []
        for i, n in enumerate(d.LENGTHS):
            for order in d.ORDERS:
                b, a, aa = zip(*records[i, arm, order], strict=True)
                for k, values in enumerate((a, aa)):
                    outcomes.append(
                        {
                            "i": i,
                            "n": n,
                            "order": order,
                            "control": k,
                            **comparison(b, values),
                        }
                    )
        groups = {}
        for tag, group in (
            ("joint52", range(4)),
            ("joint110", range(4, 8)),
            ("reserve", range(8, 16)),
        ):
            selected = [v for v in outcomes if v["i"] in group]
            groups[tag] = {
                "comparisons": len(selected),
                "pass": sum(v["pass"] for v in selected),
                "median_faster": sum(
                    v["candidate_ns"][0] < v["control_ns"][0] for v in selected
                ),
                "median_delta_ppm": median(v["median_delta_ppm"] for v in selected),
                "worst_median_delta_ppm": max(v["median_delta_ppm"] for v in selected),
                "wins": sum(v["faster_pairs"] for v in selected),
            }
        arms[arm] = {
            "isolated_screen": all(v["pass"] for v in outcomes),
            "groups": groups,
            "outcomes": outcomes,
        }
    return {
        "schema": "ironmule.sm86-descriptive/1",
        "source": d.digest(d.encode(doc) + b"\n"),
        "arms": arms,
        "timed_windows": TIMED,
        "launches": LAUNCHES,
        "inner": d.INNER,
        "qualified": False,
        "service": False,
        "eligible_for_adoption": False,
    }
