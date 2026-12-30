"""Reconcile both trial orders, private tensor receipts and isolated writer costs."""

from collections import Counter
from dataclasses import asdict

from ironmule import expert_seam_cost
from ironmule._experience_store import encode, sha

from . import dream_frontier571_routes as split
from . import dream_frontier572_plan as forecast
from . import dream_frontier573_groups as overall
from . import dream_lanes512_routing as counts
from .dream_match import need
from .dream_pairs494_counters import digest, get, same, unpack

TEMPLATES = {
    "plain": "37d5823c8160b8e0173643801873e81f15301895814b5dc1079579f5a9013956",
    "tagged": "b5da6d8c3698f86f0a7d30728a828d2f5730eebaac1180e54fff7f60d201d9c8",
}
BINARY = "a34785bc06ede1fd1de5e6e691eb8a8183a7a016e5043cbef1e1d3419feadcb3"
SOURCE = "476219cc6b13c1b879b5199426682ed553d504e54c4765a34abc442646fd8115"
WORKER = "24cc701018bf2418b290a7a8c5564cb5c1fa273c9636112ec992150b5579da3b"


def fresh(raw):
    source = get(raw, "source571")
    base = get(raw, "base571")
    previous = frozenset(base["old_inputs"])
    groups = get(raw, "groups571")
    need(
        source["worker"] == split.scope.WORKER == WORKER
        and source["controller"] == sha(raw["frames571.py"])
        and source["sandbox"] == sha(raw["record571.py"])
        and source["files"] == sha(encode(get(raw, "manifest571")))
        and all(sha(raw[k]) == v for k, v in source["controller_files"].items())
        and sha(encode(sorted(previous))) == base["history"],
        "unbound capture",
    )
    report, frames = split.scope.inspect(
        groups, raw["source571.json"], SOURCE, previous
    )
    same(report, get(raw, "accepted571"))
    histograms = get(raw, "maps571")
    inputs = split.bind(histograms, frames)
    same(inputs, get(raw, "outcome571"))
    maps = [tuple(h) for c in histograms for block in c["blocks"] for h in block]
    return report, inputs, maps


def protocols(raw):
    report, table, maps = fresh(raw)
    refs = forecast.model(get(raw, "census568"), get(raw, "census551"))
    bound = expert_seam_cost.target(refs[0])
    rows = [
        forecast.predict(h, entry, refs) for h, entry in zip(maps, table, strict=True)
    ]
    same(rows, get(raw, "forecasts572"))
    book = get(raw, "book572")
    same(asdict(bound), book["bound"])
    same(book["programs"], TEMPLATES)
    pin = get(raw, "before572")
    stream = get(raw, "success572")
    need(
        report["end"] < pin["t"] < stream["start"]
        and pin["stamp"] == stream["seed"] == sha(encode(book))
        and book["forecast"] == sha(encode(rows))
        and book["worker"] == BINARY
        and not any(
            record[k]
            for record in (book, stream)
            for k in ("device", "service", "grant")
        )
        and all(sha(raw[k]) == v for k, v in book["pins"].items() if "/" not in k)
        and len(book["groups"]) == 18,
        "unbound forecasts",
    )
    return report, book, stream, rows, maps


def counters(raw, tag, key, record, part, outputs, maps):
    blob = raw[tag + ".counts.z"]
    data = unpack(blob)
    n = forecast.machine.size(key, 2) - 4256
    need(
        len(data) == len(part) * n
        and record["digest"] == sha(data)
        and record["stored"] == len(blob)
        and record["bytes"] == len(data)
        and record["suppressed"] == sum(80 * x["identity"]["n"] + 4096 for x in part),
        "incomplete writer evidence",
    )
    for j, (row, answer, h) in enumerate(zip(part, outputs, maps, strict=True)):
        recovered = counts.count_view(
            key, row["identity"]["n"], data[n * j : n * (j + 1)], answer
        )
        need(h == recovered, "wrong histogram")
    return record["suppressed"]


def verify(raw):
    report, book, stream, rows, maps = protocols(raw)
    names = []
    last = stream["start"]
    strips = get(raw, "prefix590")
    measures = []
    elapsed = Counter()
    removed = Counter()
    counted = []
    answers = stream["responses"]
    need(
        set(answers) == set(TEMPLATES) and all(len(r) == 159 for r in answers.values()),
        "missing writer",
    )
    for g, record in enumerate(book["groups"]):
        i = g * 9
        name = f"s{g:02}"
        part = rows[i : i + 9]
        same(
            record,
            {
                "start": i,
                "name": name,
                "n": len(part),
                "prior": sha(encode(part)),
                "batch": record["batch"],
                "order": list(split.scope.ORDERS),
            },
        )
        need(digest(record["batch"]), "missing input")
        outputs = {}
        for pos, role in enumerate(record["order"]):
            key = "tagged" if role == "B" else "plain"
            tag = "produce572" + name + str(pos) + role
            names.append(tag)
            ticket = get(raw, "spent-" + tag)
            step = get(raw, "result-" + tag)
            same(
                ticket,
                {
                    "t": ticket["t"],
                    "input": record["batch"],
                    "ir": TEMPLATES[key],
                    "cpu": BINARY,
                    "stamp": stream["seed"],
                    "position": pos,
                },
            )
            group = answers[key][i : i + 9]
            same(
                stream["steps"][tag],
                {"step": step, "name": name, "key": key, "rows": sha(encode(group))},
            )
            need(
                ticket["t"] > last
                and step["tag"] == tag
                and step["stderr"] == sha(b"")
                and step["argv"] == sha(encode(["/bin198/host"]))
                and outputs.setdefault(key, step["stdout"]) == step["stdout"],
                "changed trial order or output",
            )
            last = ticket["t"] + step["elapsed_ns"]
            elapsed[key] += step["elapsed_ns"]
            if pos < 2:
                counted.append(tag)
                removed[key] += counters(
                    raw, tag, key, strips[tag], part, group, maps[i : i + 9]
                )
        measures.extend(
            forecast.reconcile(row, plain, tagged)
            for row, plain, tagged in zip(
                part,
                answers["plain"][i : i + 9],
                answers["tagged"][i : i + 9],
                strict=True,
            )
        )
    same(measures, get(raw, "measured573"))
    overview = overall.combine(measures)
    same(overview, get(raw, "summary573"))
    audit = get(raw, "evidence573")
    same(names, stream["order"])
    need(
        set(names) == set(stream["steps"])
        and len(names) == 108
        and set(counted) == set(strips)
        and last <= stream["end"]
        and sum(audit["rejected"].values()) == 3501,
        "unmatched writer decisions",
    )
    same(
        audit,
        {
            "series": sha(encode(measures)),
            "observed": sha(encode(stream)),
            "book": stream["seed"],
            "forecast": book["forecast"],
            "elapsed_ns": dict(elapsed),
            "workers": len(names),
            "rejected": audit["rejected"],
            "suppressed": dict(removed),
            "device": False,
            "grant": False,
            "service": False,
        },
    )
    return report, audit, overview
