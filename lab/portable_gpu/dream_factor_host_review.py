"""Rebuild every host observation and veto from the packed Q4_K intervention."""

from __future__ import annotations

from functools import lru_cache

from . import dream_factor_host as host

program, d, need = host.program, host.d, host.need
old = program.old
strict = old.strict
GUARDS = {"advisory_only": True, "fresh_holdout": False, **old.NOT_RUN}


def assigned(i, part):
    need(
        type(i) is int
        and i in range(16)
        and (part is None or type(part) is int and part in (0, 1)),
        "unknown panel",
    )
    if part is not None:
        for turn in range(5) if part == 0 else range(5, 11):
            choices = [(j, order) for j in range(1, 5) for order in ("ABA", "BAA")]
            for k, order in d.rank(choices, ["q4-header", i, turn]):
                yield turn, k, order


@lru_cache(maxsize=1)
def _tiles():
    # The signed dispatch census gives the original number of W8 visits.
    return tuple(r["counts"][0][1] for r in old.designs())


def fixed(i, part, pin):
    expected = bytearray(range(5))
    for _, k, sequence in assigned(i, part):
        expected.extend(0 if ch == "A" else k for ch in sequence)
    return {
        "panel": i,
        "part": part,
        "tiles": _tiles()[i],
        "order": d.digest(bytes(expected)),
        "calls": len(expected),
        "input": old.sha(pin),
        "output": old.oracle.PANELS[i],
    }


def transcript(row, times, elapsed):
    """Check time ordering, actual arm markers and all output commitments."""
    n = row["tiles"]
    labels = list(range(5))
    for _, arm, order in assigned(row["panel"], row["part"]):
        labels.extend(arm if c == "B" else 0 for c in order)
    need(
        type(times) is list
        and len(times) == len(labels) == row["calls"]
        and d.digest(bytes(labels)) == row["order"],
        "wrong number or order of calls",
    )
    output = bytearray()
    wall_sum = 0
    for j, (k, point) in enumerate(zip(labels, times, strict=True)):
        need(type(point) is list and len(point) == 2, "bad reading")
        wall, cpu = map(old.integer, point)
        need(
            0 < wall <= 30 * 10**9 and 0 < cpu <= wall + 100_000,
            "impossible worker time",
        )
        wall_sum += wall
        output += old.race.REPLY.pack(
            j,
            k,
            k,
            k,
            n,
            n if k in (2, 4) else 0,
            n if k >= 3 else 0,
            wall,
            cpu,
            bytes.fromhex(row["output"]),
        )
    need(wall_sum <= old.integer(elapsed) < 240 * 10**9, "incomplete parent clock")
    return bytes(output)


def verify_build(image, checked):
    expected = {
        "source": host.SOURCE,
        "binary": old.sha(image["binary"]),
        "flags": [
            *host.host.FLAGS,
            *(host.host.CHECKED if checked else ()),
            "-DINDEPENDENT=0",
            "/probe.cpp",
            "-lcrypto",
            "-o",
            "/out/cpu",
        ],
    }
    need(
        d.encode(expected) == d.encode(image)
        and d.digest(program.source()) == host.SOURCE,
        "unrecognized compiler input",
    )


def verify_preflight(proof):
    need(
        type(proof) is dict
        and set(proof) == {"build", "plans", "preflight", "control"}
        and proof["plans"] == {"plan789.md": program.PLAN},
        "wrong receipt",
    )
    verify_build(proof["build"], True)
    items = proof["preflight"]
    order = tuple(d.rank(range(16), ["factors", "all"]))
    need(
        type(items) is list
        and len(items) == 16
        and len({p["input"] for p in items}) == 16,
        "missing basis input",
    )
    for row, i in zip(items, order, strict=True):
        need(
            d.encode(row) == d.encode(fixed(i, None, row["input"])), "invalid preflight"
        )
    fault = proof["control"]
    need(
        d.encode(fault)
        == d.encode(
            {"panel": order[0], "input": old.sha(fault["input"]), "rejected": True}
        )
        and fault["input"] not in {r["input"] for r in items},
        "missing fault",
    )


def decode(row, i, part):
    need(type(row) is dict and type(part) is int and part in (0, 1), "bad timer")
    reference = fixed(i, part, row["input"])
    need(
        set(row) == {*reference, "windows", "elapsed_ns", "raw"}
        and d.encode({k: row[k] for k in reference}) == d.encode(reference),
        "unknown input or execution",
    )
    times = row["windows"]
    need(
        d.digest(transcript(row, times, row["elapsed_ns"])) == old.sha(row["raw"]),
        "changed transcript",
    )
    return [
        (turn, k, order, times[5 + 3 * j : 8 + 3 * j])
        for j, (turn, k, order) in enumerate(assigned(i, part))
    ]


def analyze(i, parts):
    """Retain every tail failure on both clocks and all control positions."""
    out = []
    values = [item for part in range(2) for item in decode(parts[part], i, part)]
    for k in range(1, 5):
        seq = [(turn, order, times) for turn, arm, order, times in values if arm == k]
        need(
            sorted((turn, order) for turn, order, _ in seq)
            == [(turn, order) for turn in range(11) for order in ("ABA", "BAA")],
            "wrong countertrial",
        )
        comparisons, ratio = old.compare(seq)
        out.append(
            {
                "arm": program.ACTIONS[k],
                "checks": comparisons,
                "strict": all(r["pass"] for r in comparisons),
                "worst_ppm": max(r["median_delta_ppm"] for r in comparisons),
                "ratio": [ratio.numerator, ratio.denominator],
            }
        )
    return {"panel": i, "trials": out}


def replay(study):
    """Only a complete single CPU observation can enter this analysis."""
    proof = study["preflight"]
    verify_preflight(proof)
    verify_build(study["build"], False)
    order = tuple(d.rank(range(16), ["factors", "all"]))
    fixed_fields = {
        "schema": "ironmule.q4-factors/1",
        "manifest": old.binding.MANIFEST,
        "evidence": old.oracle.EVIDENCE,
        "cpu": 2,
        "threads": 1,
        "order": list(order),
        "processor": "EPYC 9V74",
        "compiler": "GCC 14.2.0",
        "weights": "Qwen3.5-35B-A3B Q4_K_M",
        "synthetic_inputs": True,
        "synthetic_routes": True,
        **GUARDS,
    }
    need(
        study["build"]["binary"] != proof["build"]["binary"]
        and set(study) == {*fixed_fields, "rows", "elapsed_ns", "preflight", "build"}
        and d.encode({k: study[k] for k in fixed_fields}) == d.encode(fixed_fields),
        "unknown run",
    )
    rows = study["rows"]
    need(
        type(rows) is list
        and len(rows)
        == len({r["input"] for r in rows})
        == len({r["raw"] for r in rows})
        == 32,
        "incomplete or reused inputs",
    )
    results = [analyze(i, rows[2 * j : 2 * j + 2]) for j, i in enumerate(order)]
    need(
        sum(old.integer(r["elapsed_ns"]) for r in rows)
        <= old.integer(study["elapsed_ns"])
        <= 4200 * 10**9,
        "impossible duration",
    )
    return results
