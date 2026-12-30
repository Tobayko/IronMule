"""Independently replay both control orders, live responses and clock partitions.

No compiler, serving engine, selector, model loading or treatment imports.
"""

from collections import Counter
from itertools import pairwise, product

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_census337_check as delivery
from .dream_match import need

check = delivery.check
same = check.same
unpack = delivery.unpack
BASES = (
    (2, 55),
    (1, 26),
    (3, 31),
    (2, 26),
    (4, 30),
    (7, 32),
    (2, 149),
    (2, 39),
    (16, 26),
    (9, 33),
    (12, 25),
    (8, 31),
    (16, 28),
    (14, 27),
    (10, 32),
    (8, 38),
    (1, 55),
    (6, 34),
    (2, 55),
    (5, 30),
    (2, 41),
    (7, 24),
    (3, 43),
    (2, 63),
    (11, 29),
    (15, 26),
    (13, 28),
    (9, 27),
    (8, 40),
    (11, 32),
    (16, 31),
    (15, 33),
)
SPLIT = (
    (0, 9),
    (1, 12),
    (2, 15),
    (3, 10),
    (4, 13),
    (5, 8),
    (6, 11),
    (7, 14),
    (16, 25),
    (17, 28),
    (18, 31),
    (19, 26),
    (20, 29),
    (21, 24),
    (22, 27),
    (23, 30),
)
PROGRAMS = tuple(
    {"pairing": p, "scales": s, "contract": d}
    for p, s, d in product(
        ("adjacent", "nibble"), ("permutation", "broadcast"), ("pair_word", "quad_byte")
    )
)
IDENTITY = tuple(
    tuple(int(sha(encode({"layout": p, "tiled": flag}))[:8], 16) for p in PROGRAMS)
    for flag in (False, True)
)
PARENT = 800725028
OUT = 248320


def vector(line, num):
    need(type(line) is list and len(line) == num, "wrong number of observations")


def sizes(i):
    n, base = BASES[i]
    if n < 3:
        return [base] * n
    return [base + (j * (j + 7) + 3 * i) % 11 for j in range(n)]


def controls(i):
    return [0, -1] if 2 <= BASES[i][0] <= 7 else [0]


def ordering(i):
    return [1 + (k + i) % 8 for k in (0, 1, 7, 2, 6, 3, 5, 4)]


def schedule(stage, i):
    if stage in ("parent", "stock"):
        return []
    subset = controls(i)
    if stage in ("checked", "exact"):
        return subset + list(range(1, 9))
    need(stage == "timed", "unknown query")
    times = []
    for j, a in enumerate(ordering(i)):
        references = sorted(subset, reverse=(i + j) % 2 == 0)
        for ref in references:
            times += [ref, a, ref, a, ref, ref]
    return times


def balanced(ids):
    rows = [ordering(i) for i in ids]
    need(
        len(rows) == 8
        and all(sorted(p) == list(range(1, 9)) for p in zip(*rows, strict=True)),
        "position bias",
    )
    neighbors = Counter(pair for order in rows for pair in pairwise(order))
    need(len(neighbors) == 56 and set(neighbors.values()) == {1}, "carryover imbalance")


def signature(n, arm):
    need(
        type(n) is int
        and 1 <= n <= 16
        and type(arm) is int
        and -1 <= arm <= 8
        and (arm != -1 or 2 <= n <= 7),
        "foreign computation",
    )
    if arm > 0:
        return IDENTITY[int(n >= 8)][arm - 1]
    return 0 if not arm else PARENT


def receipt(records, index, n, arm, cursor, stop, threads):
    """Exact common envelope. During a candidate one worker may still be
    leaving the preparation barrier while the other computes. Classify
    each instant by the number of workers past the preparation boundary.
    The original implementation includes quantization inside its body.
    """
    vector(records, 2)
    need(type(index) is int and 0 <= index < 96 and len(threads) == 2, "invalid index")
    starts = []
    ends = []
    arrive = []
    cpu = []
    brackets = []
    next_cpu = []
    for worker, r in enumerate(records):
        vector(r, 24)
        check.vector(r[19:23], 4)
        check.vector(r[:8], 8)
        a, b, x, c, d, e, y, f = r[:8]
        need(
            cursor <= r[19] < a <= b <= c <= d < e <= f < r[22] <= stop
            and threads[worker] <= r[20] < x < y < r[21],
            "bad projection clock",
        )
        same(
            r[8:19],
            [
                arm,
                signature(n, arm),
                n,
                index,
                worker,
                0 if not arm else OUT // 2,
                n * OUT // 2,
                0,
                0,
                0,
                0,
            ],
        )
        if not arm:
            same(c, d)
        starts.append(d)
        ends.append(e)
        arrive.append(a)
        cpu.append(y - x)
        brackets.append([b, d, e, f, x, y])
        next_cpu.append(r[21])
    x, y = records
    need(
        max(arrive) <= min(x[1], y[1]) and (not arm or max(x[3], y[3]) <= min(starts)),
        "unobserved barrier",
    )
    finish = max(x[22], y[22])
    elapsed = max(ends) - min(arrive)
    dual = max(0, min(ends) - max(starts))
    single = sum(ends) - sum(starts) - 2 * dual
    other = elapsed - single - dual
    need(
        elapsed >= dual + single > 0 and min(dual, single, other) >= 0,
        "projection cost",
    )
    return (
        {
            "arm": arm,
            "elapsed": elapsed,
            "dual_ns": dual,
            "single_ns": single,
            "other_ns": other,
            "cpu": sum(cpu),
            "brackets": brackets,
            "full_envelope_ns": finish - min(x[19], y[19]),
            "acquisition_cpu_ns": sum(r[21] - r[20] for r in records),
        },
        finish,
        next_cpu,
    )


def examine(item, call, n, sequence):
    same(sorted(item), ["delivery", "hashes", "ledgers"])
    hashes = item["hashes"]
    vector(hashes, 5)
    need(
        all(type(v) is str and DIGEST.fullmatch(v) for v in hashes)
        and len(set(hashes[:4])) == 4,
        "bad operand views",
    )
    same([hashes[4], item["delivery"]], [hashes[3]] * 2)
    lanes = item["ledgers"]
    vector(lanes, 2)
    for lane in lanes:
        vector(lane, len(sequence))
    start, stop, thread0, thread1 = call["window"]
    cursor = start
    threads = [0, 0]
    values = []
    for j, (arm, a, b) in enumerate(zip(sequence, *lanes, strict=True)):
        chosen = max(j for j, k in enumerate(sequence) if k > 0)
        same([a[23], b[23]], [int(j == chosen)] * 2)
        value, cursor, threads = receipt([a, b], j, n, arm, cursor, stop, threads)
        values.append(value)
    need(
        sum(v["full_envelope_ns"] for v in values) <= stop - start
        and sum(r[21] - r[20] for r in lanes[0]) <= thread1 - thread0,
        "operator outside decode",
    )
    return hashes, values


def inspect(doc, stage, index, binary, ref=None):
    same(sorted(doc), ["identity", "index", "panels", "rss_kib", "stage"])
    identity = check.identity("stock")
    identity["native"]["libggml-cpu"] = binary
    same([doc["stage"], doc["index"], doc["identity"]], [stage, index, identity])
    need(
        check.number(doc["rss_kib"])
        and doc["rss_kib"] <= 12 * 1024 * 1024
        and type(index) is int
        and 0 <= index < 16
        and (stage == "stock") == (ref is None),
        "invalid panel",
    )
    vector(doc["panels"], len(SPLIT[index]))
    cursor = 0
    parsed = {}
    for i, group in zip(SPLIT[index], doc["panels"], strict=True):
        shape = sizes(i)
        n = len(shape)
        same(sorted(group), ["case", "inputs", "live", "probes"])
        same(group["case"], i)
        inp = group["inputs"]
        vector(inp, n)
        for p, k in zip(inp, shape, strict=True):
            same(sorted(p), ["length", "prompt"])
            same(p["length"], k)
            need(type(p["prompt"]) is str and DIGEST.fullmatch(p["prompt"]), "prompt")
        row = group["live"]
        wave = delivery.measure(row, shape, stage != "stock", 0)
        reference = {k: row[k] for k in check.KEYS}
        if ref is not None:
            same([inp, reference], [ref[i]["inputs"], ref[i]["reference"]])
        need(cursor < row["run"][0], "overlap between panels")
        cursor = row["run"][1]
        probes = group["probes"]
        arms = schedule(stage, i)
        vector(probes, int(bool(arms)))
        call = row["calls"][0 if n < 3 else -1]
        same([call["prefill"], call["slots"]], [n < 3, list(range(n))])
        hashes, values = examine(probes[0], call, n, arms) if arms else ([], [])
        need(
            sum(v["acquisition_cpu_ns"] for v in values) <= wave["cpu"],
            "escaped process clock",
        )
        parsed[i] = {
            "inputs": inp,
            "reference": reference,
            "packets": wave["packets"],
            "hashes": hashes,
            "values": values,
        }
    return parsed


def qualify(sessions, binaries, used, parts):
    prompts = set()
    seen = [set() for _ in range(4)]
    guard = {}
    expected = {}
    ids = sorted(i for j in parts for i in SPLIT[j])
    need(len(ids) == len(set(ids)) == 16, "wrong stage")
    for start in (0, 8):
        balanced(ids[start : start + 8])
    for j in parts:
        stock = inspect(sessions["stock", j], "stock", j, binaries["stock"])
        expected.update(stock)
        parent = inspect(sessions["parent", j], "parent", j, binaries["parent"], stock)
        checked = inspect(
            sessions["checked", j], "checked", j, binaries["checked"], stock
        )
        exact = inspect(sessions["exact", j], "exact", j, binaries["exact"], stock)
        for i in SPLIT[j]:
            for token in stock[i]["inputs"]:
                k = token["prompt"]
                need(k not in used and k not in prompts, "repeated prompt")
                prompts.add(k)
            same(parent[i]["packets"], exact[i]["packets"])
            same(checked[i], exact[i] | {"values": checked[i]["values"]})
            guard[i] = [exact[i]["packets"], exact[i]["hashes"]]
            for collector, key in zip(seen, exact[i]["hashes"][:4], strict=True):
                collector.add(key)
    need(
        [len(x) for x in seen] == [1, 16, 16, 16]
        and len(prompts) == sum(len(sizes(i)) for i in ids),
        "recycled operand or changed projection",
    )
    return (
        {
            "checked_cases": ids,
            "prompts": len(prompts),
            "operands": sha(encode([guard[i] for i in ids])),
            "weights": next(iter(seen[0])),
            "logits_per_live_path": 2 * OUT * len(prompts),
            "values_per_eight_program_arm": OUT * len(prompts),
            "adopt": False,
        },
        expected,
        guard,
    )


def evaluate(sessions, binaries, expected, guard, parts):
    result = {}
    for j in parts:
        parsed = inspect(sessions["timed", j], "timed", j, binaries["timed"], expected)
        for i in SPLIT[j]:
            same([parsed[i]["packets"], parsed[i]["hashes"]], guard[i])
            result[i] = parsed[i]["values"]
    need(
        len(result) == 16 and sum(map(len, result.values())) == 1104,
        "missing projection",
    )
    return result
