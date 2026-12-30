"""Independent, private-data-free verification of the committed two-corpus schedule."""

import json
from collections import Counter

from ironmule._experience_store import encode, sha
from ironmule.expert_route_envelope import ReaderEnvelope

from . import dream_occupancy652_batch as batch
from . import dream_occupancy652_geometry as geometry
from .dream_match import need
from .dream_pairs494_counters import digest, get, same, unpack

corpus = batch.corpus
BOUND = "b21bdf9a053a8dbce791975a578171b34af139273369f506f959f82515509d25"
FAULTS = "787853bf7067684a164e56b5cae9080b37d55a2adb872a05c2ec9e4dc19aa8d0"
DRAFT = "bc7cdc8cf4ff424be14e27635b797fb70113dd3bd82867d20d97af05e309b7cd"
FORECAST = "7240a6562153abb51d4db1e58495d4ec4cb68025d3adede62197310a09afa0b3"
CENSUS = "997f757a1e25be0c766920f1ed14d96662c326881efebdfc19b7e7a934a2024a"
FIELDS = batch.old.FIELDS
CHANGED = (3, 4)
UNCHANGED = ("global_input", "global_output")
ROLES = ("original", "expanded")


def datasets(raw):
    prior = get(raw, "bound651")
    rejection = get(raw, "mutate651")
    need(
        sha(encode(prior)) == BOUND
        and sha(encode(rejection)) == FAULTS
        and rejection["observed"] == sha(encode(prior["primary"]))
        and sum(rejection["rejected"].values()) == 186
        and sha(raw["census637.json"]) == CENSUS,
        "unrecognized corpus",
    )
    counts = [
        tuple(v)
        for name in ("maps481", "maps571")
        for call in get(raw, name)
        for block in call["blocks"]
        for v in block
    ]
    rows = prior["primary"]["rows"] + prior["transfer"]["rows"]
    original = get(raw, "success511")
    need(sha(encode(original)) == prior["writer"], "different incumbent writer")
    writers = (
        original["responses"]["tagged"] + get(raw, "success572")["responses"]["tagged"]
    )
    census = get(raw, "census637")
    records = census["original"]["records"] + census["expanded"]["records"]
    need(
        len(counts) == len(rows) == len(writers) == len(records) == batch.N,
        "missing source graph",
    )
    return rows, counts, writers, records, prior["seals"]


def layer(stamp, i, facts):
    rows, counts, writers, cost, controls = facts
    scope, index = (ROLES[0], i) if i < 87 else (ROLES[1], i - 87)
    need(
        type(stamp) is dict
        and set(stamp) == {"proof", "carry", "jobs"}
        and type(stamp["jobs"]) is list,
        "invalid layer",
    )
    jobs = stamp["jobs"]
    row, writer = rows[i], writers[i]
    proof = stamp["proof"]
    for job in jobs:
        batch.sizes(job)
        need(job["scope"] == scope and job["index"] == index, "wrong source")
    control = geometry.audit(counts[i], scope, writer, cost[i], row, jobs)
    need(
        control == stamp["carry"]
        and all(digest(proof[k]) for k in ("labels", "truth", "expected", "q")),
        "unverified prediction",
    )
    same(
        proof,
        {
            "index": i,
            "scope": scope,
            "layer": index,
            "labels": proof["labels"],
            "truth": proof["truth"],
            "expected": proof["expected"],
            "q": proof["q"],
            "words": row["proposed"]["submitted_words"],
            "before": sha(encode(row)),
            "order": row["order"],
        },
    )
    columns = row["layer"]["assigned"]
    need(proof["words"] == sum(j["words"] for j in jobs), "missing outputs")
    if i < 87:
        need(
            proof["expected"] == proof["truth"]
            and proof["labels"] == sha(bytes([1]) * columns),
            "incomplete primary assignment",
        )
        same(
            controls[i],
            {
                "layer": i,
                "activations": proof["q"],
                "answer": proof["truth"],
                "words": columns * 1024,
            },
        )
    elif not jobs:
        need(
            proof["labels"] == sha(bytes(columns)) and proof["expected"] == sha(b""),
            "nonempty retained group",
        )
    return jobs


def open_plan(raw):
    before = get(raw, "before652")
    saved = get(raw, "forecast652")
    facts = datasets(raw)
    need(
        sha(encode(saved)) == FORECAST
        and sha(encode(before)) == saved["control"]
        and before["treatment"] == DRAFT
        and before["controls"] == BOUND
        and before["reference"] == sha(encode(facts[-1]))
        and before["start"] == saved["start"] < saved["end"]
        and saved["cpu_ns"] > 0
        and before["prior"] == get(raw, "forecast639")["order"]
        and all(
            not item[k]
            for item in (before, saved)
            for k in ("performance", "grant", "device", "service")
        ),
        "changed numerical basis",
    )
    stamps = []
    groups = []
    files = {}
    for i in range(batch.N):
        name = f"goal652-{i:03}.z"
        contents = unpack(raw[name], 1 << 20)
        files[name] = sha(raw[name])
        item = json.loads(contents)
        need(encode(item) == contents, "uncanonical layer")
        groups.append(layer(item, i, facts))
        stamps.append(item)
    same(files, saved["inputs"])
    same(batch.order(groups), saved["inventory"])
    return stamps, facts


def shape_prices(raw):
    """Match every new signature and every unaffected shape to its prior."""
    source = get(raw, "counters636")
    old = batch.trace.forecast.registry.catalogue(raw)
    forecast = get(raw, "policy642")
    new = batch.trace.catalogue(old, source, forecast)
    expected = encode(
        [
            {"key": list(k), "head": a.hex(), "tail": b.hex()}
            for k, (a, b) in sorted(new.items())
        ]
    )
    forecasts = get(raw, "forecasts649")
    need(
        forecasts["stamp"] == DRAFT == sha(encode(forecasts["draft"]))
        and forecasts["draft"]["templates"] == sha(expected)
        and unpack(raw["templates649.z"]) == expected,
        "unverified transfer",
    )
    table = []
    for i in range(17):
        key = ("single" if i <= 8 else "pair") + str(i)
        before = {k: source["outcomes"][key]["current"][k] for k in FIELDS}
        after = (
            forecast["decision"]["plan"][str(i)]["counters"] if i in CHANGED else before
        )
        need(
            all(0 <= after[k] <= before[k] for k in FIELDS)
            and all(after[k] == before[k] for k in UNCHANGED),
            "unacceptable cost",
        )
        table.append((before, after))
    return table, new


def effect(facts, prices):
    """One reader charge per group, one writer charge per layer."""
    rows, maps, _, baseline, _ = facts
    envelope = ReaderEnvelope(tuple(a["issued"] - b["issued"] for b, a in prices))
    need(
        all(envelope.cost(i) == (-41280 if i in CHANGED else 0) for i in range(257)),
        "unjustified width saving",
    )
    summary = []
    for i, rec in enumerate(rows):
        value = baseline[i]
        counts = maps[i]
        current = value["after"]
        read = Counter()
        charge = Counter(value["writer"])
        for n, q in enumerate(value["widths"]):
            first, second = prices[n]
            read.update({k: q * second[k] for k in FIELDS})
            charge.update({k: q * first[k] for k in FIELDS})
        same(dict(charge), current)
        total = {k: value["writer"][k] + read[k] for k in FIELDS}
        diff = {k: total[k] - current[k] for k in FIELDS}
        affected = rec["proposed"]["changed"]
        need(
            diff["issued"] == envelope.price(counts) == -41280 * affected
            and diff["shared_write"] == -73728 * affected
            and diff["shared_read"] == -524288 * affected
            and all(not diff[k] for k in UNCHANGED)
            and all(v <= 0 for v in diff.values())
            and total["issued"] <= current["issued"] <= value["before"]["issued"],
            "nonadditive change",
        )
        summary.append(
            {
                "index": i,
                "after": total,
                "change": diff,
                "groups": affected,
                "fma_delta": -524288 * affected,
                "mma_delta": 0,
                "writer": sha(encode(value["writer"])),
            }
        )
    return summary
