"""Read-only guard for the four hoisted projections in each new case. No optimizer, compiler or controller imports."""


from ironmule._experience_store import DIGEST, encode, sha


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
    # One half of the four 8192-wide projections in each of two workers.
    expected = (8192 * 4) * n // 2
    for report in workers:
        duration = _number(report["ns"])
        need(
            duration < pair["ns"]
            and encode(report)
            == encode(
                {
                    "calls": 4,
                    "changed": 4 if arm in ("verify", "B") else 0,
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
    cases = [[10613, 55, 0], [10627, 55, 10], [10631, 55, 7], [10639, 57, 2]]
    order = {
        "stock": ["stock"],
        "checked": ["verify"],
        "exact": ["A", "B"],
        "timed": ["A", "B", "AA", "B", "A", "AA"],
    }[stage]
    lengths = [31, 55, 26, 30, 55, 31, 27, 30, 31, 55, 26, 35, 30, 55, 31, 55]
    expected = [[55, 55], lengths, lengths.copy(), lengths.copy()]
    expected[2][8:10] = [32, 46]
    expected[3][2] = 28
    expected[3][13] = expected[3][15] = 57
    need([[i["length"] for i in v] for v in payload["inputs"]] == expected)
    need(
        len(
            {
                i["prompt"]
                for v in payload["inputs"]
                for i in v
                if DIGEST.fullmatch(i["prompt"])
            }
        )
        == 50
    )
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
        need(sha(encode(payload["inputs"][idx])) == row["inputs"])
        mixed = case[2] > 0
        _validate_pair(
            row["pair"], arm, case[1] * 2, {0: 0, 10: 7, 7: 6, 2: 5}[case[2]]
        )
        end = _number(row["wave_ns"])
        release = row["release_ns"]
        if mixed:
            need(_number(release) < end)
        else:
            need(release is None)
        need(len(row["requests"]) == (16 if mixed else 2))
        for job, (first, finish) in enumerate(row["requests"]):
            late = mixed and job >= case[2]
            need(_number(first) < _number(finish) < end - (release if late else 0))
            if mixed and not late:
                need(first < release < finish)
            if not mixed or job in (13, 15):
                need(row["pair"]["ns"] < first)
        stamp = (end, row["pair"]["ns"])
        need(stamp not in clocks)
        clocks.add(stamp)
