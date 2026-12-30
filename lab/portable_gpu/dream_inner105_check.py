"""Read-only CPU evidence gate. No optimizer, compiler or controller imports."""

from math import ceil

from ironmule._experience_store import DIGEST, encode


def need(ok):
    if not ok:
        raise ValueError("unverified inner prefill evidence")


def _number(x):
    need(type(x) is int and 0 < x < 120_000_000_000)
    return x


def _validate_pair(pair, arm, n, ordinal):
    need(
        set(pair) == {"ns", "process_ns", "workers", "ordinal"}
        and type(pair["ordinal"]) is int
        and pair["ordinal"] == ordinal
    )
    _number(pair["ns"])
    _number(pair["process_ns"])
    workers = pair["workers"]
    need(type(workers) is list and len(workers) == (0 if arm == "stock" else 2))
    # One half of the 22 projections in each of two workers.
    expected = (2048 * 3 + 512 * 8 + 4096 * 3 + 8192 * 4 + 2048 * 4) * n // 2
    for report in workers:
        duration = _number(report["ns"])
        need(
            duration < pair["ns"]
            and encode(report)
            == encode(
                {
                    "calls": 22,
                    "changed": 22 if arm in ("verify", "B") else 0,
                    "verified": expected if arm == "verify" else 0,
                    "mismatch": 0,
                    "fallback": 0,
                    "ns": duration,
                    "values": expected,
                    "nonfinite": 0,
                }
            )
        )


def validate(payload, stage, identity, binary, reference=None):
    need(stage == payload["stage"] and stage in ("stock", "checked", "exact", "timed"))
    need(
        encode(payload["identity"])
        == encode({**identity, "native": {**identity["native"], "libggml-cpu": binary}})
    )
    need(_number(payload["rss_kib"]) <= 12 * 1024 * 1024)
    cases = [[10561, 55, 0], [10567, 53, 0], [10571, 61, 0], [10573, 55, 10]]
    order = {
        "stock": ["stock"],
        "checked": ["verify"],
        "exact": ["A", "B"],
        "timed": ["A", "B", "AA", "B", "A", "AA"],
    }[stage]
    rows = payload["records"]
    need(len(rows) == len(cases) * len(order))
    need((reference is None) == (stage == "stock"))
    need(len({row["inputs"] for row in rows}) == 4)
    clocks = set()
    for i, row in enumerate(rows):
        idx, j = divmod(i, len(order))
        arm = order[j]
        case = cases[idx]
        need(row["arm"] == arm and encode(row["case"]) == encode(case))
        for key in ("inputs", "events", "sequences", "logits"):
            if key == "logits" and stage == "timed":
                need(row[key] is None)
                continue
            need(type(row[key]) is str and DIGEST.fullmatch(row[key]))
            if reference is not None:
                need(row[key] == reference["records"][idx][key])
        mixed = case[2] > 0
        _validate_pair(row["pair"], arm, case[1] * 2, 7 if mixed else 0)
        end = _number(row["wave_ns"])
        release = row["release_ns"]
        if mixed:
            need(_number(release) < end)
        else:
            need(release is None)
        need(len(row["requests"]) == (16 if mixed else 2))
        for job, (first, finish) in enumerate(row["requests"]):
            late = mixed and job >= 10
            need(_number(first) < _number(finish) < end - (release if late else 0))
            if mixed and not late:
                need(first < release < finish)
            if not mixed or job in (13, 15):
                need(row["pair"]["ns"] < first)
        stamp = (end, row["pair"]["ns"])
        need(stamp not in clocks)
        clocks.add(stamp)


def _values(row):
    values = {"pair": row["pair"]["ns"], "wave": row["wave_ns"]}
    for k, name in enumerate(("first", "last")):
        ordered = sorted(x[k] for x in row["requests"])
        n = len(ordered)
        values[name + "_median"] = (ordered[(n - 1) // 2] + ordered[n // 2]) / 2
        values[name + "_p95"] = ordered[ceil(n * 0.95) - 1]
        values[name + "_max"] = ordered[-1]
        for j, r in enumerate(row["requests"]):
            values[f"{name}_{j}"] = r[k]
    return values


def compare(rows):
    need(len(rows) == 24)
    result = []
    for i in range(0, len(rows), 3):
        triple = rows[i : i + 3]
        order = ["A", "B", "AA"] if i % 6 == 0 else ["B", "A", "AA"]
        need(
            [r["arm"] for r in triple] == order
            and len({r["inputs"] for r in triple}) == 1
        )
        vals = {r["arm"]: _values(r) for r in triple}
        ratios = {
            name: {k: vals["B"][k] / v for k, v in vals[name].items()}
            for name in ("A", "AA")
        }
        losses = sorted(
            {k for control in ratios.values() for k, v in control.items() if v > 1}
        )
        result.append(
            {
                "case": triple[0]["case"],
                "order": order,
                "values": vals,
                "ratios": ratios,
                "losses": losses,
                "pair_faster": all(c["pair"] < 1 for c in ratios.values()),
                "wave_faster": all(c["wave"] < 1 for c in ratios.values()),
            }
        )
    return {
        "orders": result,
        "veto": any(
            x["losses"] or not x["pair_faster"] or not x["wave_faster"] for x in result
        ),
        "adopt": False,
        "g2": False,
        "gpu_effect": None,
        "performance_evidence": False,
        "launch_authorized": False,
    }
