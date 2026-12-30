"""Offline gate for the narrow-only CPU integration. No serving permit."""

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_inner105_check as watch

need = watch.need
number = watch._number
STOCK = "639ca2fdabdfa57088a4bd0f3cd23f1ad1e2be864142ae53c979b7b4a2bda72a"
CASES = [
    [10811, 55, 0, 2],
    [10813, 49, 0, 4],
    [10817, 51, 0, 8],
    [10819, 55, 10, 16],
    [10823, 55, 7, 16],
    [10829, 58, 2, 16],
]
MIXED = {
    10: [2, 2, 2, 1, 1, 1, 1, 2, 1, 1, 1, 1],
    7: [2, 2, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1],
    2: [1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1],
}


def validate_calls(row):
    arm = row["arm"]
    _, _, initial, n = row["case"]
    prompts = MIXED[initial] if initial else [2] * (n // 2)
    decode = [initial] + [16] * 10 + [16 - initial] if initial else [n] * 11
    expected = [(True, x) for x in prompts] + [(False, x) for x in decode]
    calls = row["calls"]
    need(len(calls) == len(expected))
    for (prompt, width, ns, receipt), (is_prompt, count) in zip(
        calls, expected, strict=True
    ):
        need(
            prompt is is_prompt and type(width) is int and width == count and number(ns)
        )
        if arm == "stock" or not 2 <= width <= 7:
            need(receipt == [])
        else:
            need(len(receipt) == 6 and number(receipt[1]) < ns)
            size = count * 248320
            mode = 2 if arm in ("B", "verify") else 1
            need(
                encode(receipt)
                == encode(
                    [mode, receipt[1], size, size if arm == "verify" else 0, 0, 0]
                )
            )
    idx = {0: 0, 10: 7, 7: 6, 2: 5}[initial]
    pair = row["pair"]
    need(
        type(pair["ordinal"]) is int
        and pair["ordinal"] == idx
        and pair["workers"] == []
    )
    need(number(pair["process_ns"]) and number(pair["ns"]) == calls[idx][2])
    end = number(row["wave_ns"])
    need(sum(c[2] for c in calls) < end)
    release = row["release_ns"]
    if initial:
        k = {10: 7, 7: 5, 2: 2}[initial]
        need(
            sum(c[2] for c in calls[:k])
            < number(release)
            < end - sum(c[2] for c in calls[k:])
        )
    else:
        need(release is None)
    need(len(row["requests"]) == n)
    for i, (first, last) in enumerate(row["requests"]):
        late = initial and i >= initial
        need(number(first) < number(last) < end - (release if late else 0))
        if initial and not late:
            need(first < release < last)
        if not initial or i in (13, 15):
            need(pair["ns"] < first)


def validate(panel, stage, identity, binary, census, stock=None):
    need(panel["stage"] == stage)
    if stage == "stock":
        need(stock is None and binary == STOCK)
    else:
        need(type(stock) is dict and stock.get("stage") == "stock")
        validate(stock, "stock", identity, STOCK, census)
    need(DIGEST.fullmatch(binary) and not identity["gpu"] and identity["threads"] == 2)
    need(
        encode(panel["identity"])
        == encode({**identity, "native": {**identity["native"], "libggml-cpu": binary}})
    )
    need(number(panel["rss_kib"]) <= 12 * 1024 * 1024)
    need(encode(panel["inputs"]) == encode(census) and len(census) == 6)
    need(
        len({p["prompt"] for v in census for p in v if DIGEST.fullmatch(p["prompt"])})
        == 62
    )
    arms = {
        "stock": ["stock"],
        "checked": ["verify"],
        "exact": ["A", "B"],
        "timed": ["A", "B", "AA", "B", "A", "AA"],
    }[stage]
    need(len(panel["records"]) == 6 * len(arms))
    stamps = set()
    for i, row in enumerate(panel["records"]):
        q, arm = divmod(i, len(arms))
        need(encode(row["case"]) == encode(CASES[q]) and row["arm"] == arms[arm])
        need(row["inputs"] == sha(encode(census[q])))
        need(len(census[q]) == CASES[q][3] and census[q][-1]["length"] == CASES[q][1])
        for key in ("inputs", "sequences", "events", "logits"):
            if key == "logits" and stage == "timed":
                need(row[key] is None)
            else:
                need(
                    DIGEST.fullmatch(row[key])
                    and (stock is None or stock["records"][q][key] == row[key])
                )
        validate_calls(row)
        stamp = (row["wave_ns"], row["pair"]["ns"])
        need(stamp not in stamps)
        stamps.add(stamp)


def compare(records):
    need(len(records) == 36)
    # Share the V105 metric definitions, including every individual clock.
    orders = []
    for i in range(0, 36, 3):
        triple = records[i : i + 3]
        order = ["A", "B", "AA"] if i % 6 == 0 else ["B", "A", "AA"]
        need(
            [r["arm"] for r in triple] == order
            and all(r["case"] == CASES[i // 6] for r in triple)
            and len({r["inputs"] for r in triple}) == 1
        )
        vals = {r["arm"]: watch._values(r) for r in triple}
        ratios = {
            name: {k: vals["B"][k] / v for k, v in vals[name].items()}
            for name in ("A", "AA")
        }
        losses = sorted(
            {k for control in ratios.values() for k, v in control.items() if v > 1}
        )
        orders.append(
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
        "orders": orders,
        "veto": any(
            x["losses"] or not x["pair_faster"] or not x["wave_faster"] for x in orders
        ),
        "adopt": False,
        "g2": False,
        "gpu_effect": None,
        "performance_evidence": False,
        "launch_authorized": False,
    }
