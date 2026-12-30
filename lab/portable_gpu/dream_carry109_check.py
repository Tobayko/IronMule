"""Offline inspection of crossed prior/target masks. No serving path."""

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_inner105_check as watch

need = watch.need
num = watch._number
CASES = [[10911, 55, 7, 16], [10913, 57, 7, 16]]
BINS = {
    "stock": "639ca2fdabdfa57088a4bd0f3cd23f1ad1e2be864142ae53c979b7b4a2bda72a",
    "checked": "bbb1d99506399c7165a5a8b8f91d964d96cdec5b617aa4d960e8a0b267d1bba4",
    "exact": "8848f67667de8457305979881143dc00ac4e30e256d69493f81cf2ab83ecfad6",
}
BINS["timed"] = BINS["exact"]
WIDTHS = [2, 2, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 7] + [16] * 10 + [9]


def schedule(stage, i):
    if stage == "timed":
        group = ["10", "01", "11", "11", "01", "10"]
        if i:
            group = ["11", "01", "10", "10", "01", "11"]
        return [
            (m, a)
            for j, m in enumerate(group)
            for a in (["A", "B", "AA"] if j < 3 else ["B", "A", "AA"])
        ]
    return {
        "stock": [("00", "stock")],
        "checked": [("11", "verify")],
        "exact": [("00", "A"), ("10", "B"), ("01", "B"), ("11", "B")],
    }[stage]


def validate_calls(row):
    mask, arm = row["mask"], row["arm"]
    need(
        mask in ("00", "01", "10", "11") and arm in ("stock", "verify", "A", "B", "AA")
    )
    calls = row["calls"]
    need(len(calls) == len(WIDTHS))
    for i, ((prefill, n, elapsed, receipt), width) in enumerate(
        zip(calls, WIDTHS, strict=True)
    ):
        need(prefill is (i < 12) and type(n) is int and n == width and num(elapsed))
        if i not in (0, 1, 5, 6, 12) or arm == "stock":
            need(receipt == [])
            continue
        need(type(receipt) is list and len(receipt) == 6 and num(receipt[1]) < elapsed)
        enabled = (i in (0, 1, 5) and mask[0] == "1") or (i == 6 and mask[1] == "1")
        mode = 2 if arm == "verify" or (arm == "B" and enabled) else 1
        size = width * 248320
        need(
            encode(receipt)
            == encode([mode, receipt[1], size, size if arm == "verify" else 0, 0, 0])
        )
    p = row["pair"]
    need(num(p["ordinal"]) == 6 and p["workers"] == [] and num(p["ns"]) == calls[6][2])
    num(p["process_ns"])
    end = num(row["wave_ns"])
    release = num(row["release_ns"])
    need(sum(c[2] for c in calls[:5]) < release < end - sum(c[2] for c in calls[5:]))
    need(len(row["requests"]) == 16)
    for i, (first, last) in enumerate(row["requests"]):
        need(num(first) < num(last) < end - (release if i >= 7 else 0))
        if i < 7:
            need(first < release < last)
        if i in (13, 15):
            need(
                first >= calls[5][2] + calls[6][2]
                and last - first >= sum(c[2] for c in calls[7:])
            )


def validate(panel, stage, identity, census, stock=None):
    if stage == "stock":
        need(stock is None)
    else:
        need(type(stock) is dict)
        validate(stock, "stock", identity, census)
    need(panel["stage"] == stage and num(panel["rss_kib"]) <= 12 * 1024 * 1024)
    want = {**identity, "native": {**identity["native"], "libggml-cpu": BINS[stage]}}
    need(
        want["gpu"] is False
        and want["threads"] == 2
        and want["affinity"] == [0, 1]
        and encode(panel["identity"]) == encode(want)
    )
    need(encode(census) == encode(panel["inputs"]) and len(census) == 2)
    need(
        len(
            {
                p["prompt"]
                for row in census
                for p in row
                if DIGEST.fullmatch(p["prompt"])
            }
        )
        == 32
    )
    plan = [(i, m, a) for i in range(2) for m, a in schedule(stage, i)]
    need(len(panel["records"]) == len(plan))
    seen = set()
    for (i, m, a), row in zip(plan, panel["records"], strict=True):
        need(
            (row["mask"], row["arm"]) == (m, a)
            and encode(row["case"]) == encode(CASES[i])
        )
        n = CASES[i][1]
        need(
            encode([v["length"] for v in census[i]])
            == encode([31, 55, 26, 30, 55, 31, 27, 30, 34, 48, 26, 35, 30, n, 31, n])
        )
        need(row["inputs"] == sha(encode(census[i])))
        for key in ("inputs", "sequences", "logits", "events"):
            if key == "logits" and stage == "timed":
                need(row[key] is None)
            else:
                need(
                    DIGEST.fullmatch(row[key])
                    and (stock is None or stock["records"][i][key] == row[key])
                )
        validate_calls(row)
        stamp = (row["wave_ns"], row["pair"]["ns"])
        need(stamp not in seen)
        seen.add(stamp)


def metrics(row):
    c = row["calls"]
    head = c[6][3][1]
    values = watch._values(row)
    return {
        **values,
        "head": head,
        "pair_rest": values["pair"] - head,
        "prior": sum(x[2] for x in c[:6]),
        "queue": c[5][2],
        "prior_head": sum(c[i][3][1] for i in (0, 1, 5)),
        "untouched": sum(x[2] for x in c[7:]),
    }


def compare(records):
    plan = [(i, m, a) for i in range(2) for m, a in schedule("timed", i)]
    need(len(records) == len(plan))
    for (i, m, a), row in zip(plan, records, strict=True):
        need(row["case"] == CASES[i] and (row["mask"], row["arm"]) == (m, a))
        validate_calls(row)
    out = []
    for j in range(0, len(records), 3):
        triple = records[j : j + 3]
        need(len({r["inputs"] for r in triple}) == 1)
        vals = {r["arm"]: metrics(r) for r in triple}
        deltas = {
            k: [vals["B"][k] - vals[a][k] for a in ("A", "AA")] for k in vals["B"]
        }
        clocks = watch._values(triple[0])
        out.append(
            {
                "case": triple[0]["case"],
                "mask": triple[0]["mask"],
                "order": [t["arm"] for t in triple],
                "values": vals,
                "delta": deltas,
                "wave_faster": max(deltas["wave"]) < 0,
                "pair_faster": max(deltas["pair"]) < 0,
                "losses": sorted(k for k in clocks if max(deltas[k]) > 0),
            }
        )
    return out


def bounds(block, key):
    by_mask = {r["mask"]: r["delta"][key] for r in block}
    need(set(by_mask) == {"10", "01", "11"} and len(block) == 3)
    a, b, c = (by_mask[m] for m in ("10", "01", "11"))
    return {
        "earlier": [min(a), max(a)],
        "target": [min(b), max(b)],
        "both": [min(c), max(c)],
        "interaction": [min(c) - max(a) - max(b), max(c) - min(a) - min(b)],
    }


def inspect(rows):
    need(len(rows) == 12)
    factors = {}
    for key in (
        "pair_rest",
        "head",
        "prior",
        "prior_head",
        "queue",
        "pair",
        "first_13",
        "first_15",
        "wave",
        "untouched",
    ):
        blocks = [bounds(rows[j : j + 3], key) for j in range(0, 12, 3)]
        signs = {}
        for factor in blocks[0]:
            signs[factor] = (
                "slower"
                if all(b[factor][0] > 0 for b in blocks)
                else "faster"
                if all(b[factor][1] < 0 for b in blocks)
                else "unresolved"
            )
        factors[key] = {"blocks": blocks, "directions": signs}
    eligible = [
        m
        for m in ("10", "01", "11")
        if all(
            r["pair_faster"] and r["wave_faster"] and not r["losses"]
            for r in rows
            if r["mask"] == m
        )
    ]
    trend = factors["prior"]["directions"]["target"]
    strict = factors["pair_rest"]["directions"]
    if trend != "unresolved":
        step = "audit_pre_intervention_time_trend"
    elif strict["earlier"] != "unresolved" or strict["interaction"] != "unresolved":
        step = "instrument_context_before_target"
    elif strict["target"] != "unresolved":
        step = "instrument_target_boundaries"
    else:
        step = "isolate_expert_matrix_cost"
    return {
        "factors": factors,
        "clock_pass_masks": eligible,
        "next": step,
        "cause_confirmed": False,
        "adopt": False,
        "g2": False,
        "repeat": False,
        "evidence": "cpu_crossover_only",
    }
