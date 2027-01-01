"""Replay a complete isolated study against trusted plans and the local tokenizer."""

from __future__ import annotations

import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import recurrent_panel as p
from .recurrent_replay import replay

require = p.require
# The first calibration preceded the stop-marker exclusion. These two
# anchors bind the entire historical input, executable sources and chain.
CALIBRATION = (
    "7e6e8e8cf310b780827965f6ca8dd3d2ff961fb1a1aa9423577ecbdb486fa8eb",
    "afb6dd3011b0ef46f424893a9a970dd428483330f4c2ade646a513d8305fde63",
)
UNSEEN = (
    "05cb744cdf6109c26df0426a7df21bcdcf252b8935b9adb4432cef039194bb19",
    "41943f0a5a0d907c5d447294e7b1e9d680b8f39f0b9bcc31e3292892df827211",
)


def _ns(n, bound=3_600_000_000_000):
    return type(n) is int and 0 < n <= bound


def _result(raw, tokenizer, jobs, inputs, lead, plan, candidate, stops, *, policy=None, events=()):
    require(set(raw) == {"elapsed", "calls", "rows", "engine_steps", "groups", "verification"}
            and _ns(raw["elapsed"]) and len(raw["rows"]) == len(jobs), "observation")
    rows = raw["rows"]
    for i, (row, t, ids) in enumerate(zip(rows, jobs, inputs, strict=True)):
        tokens = row["tokens"]
        require(type(tokens) is list and 1 <= len(tokens) <= t.limit
                and all(type(k) is int and 0 <= k < tokenizer.n_vocab for k in tokens)
                and not set(tokens[:-1]).intersection(tokenizer.eos_token_ids), "token range")
        ended = tokens[-1] in tokenizer.eos_token_ids
        require(ended or len(tokens) == t.limit, "truncated output")
        answer = tokenizer.decode(tokens[:-1] if ended else tokens)
        arrival = rows[lead]["arrival"] if lead and i >= lead else 0
        require(type(arrival) is int and (arrival > 0) == bool(lead and i >= lead)
                and _ns(row["first"]) and _ns(row["stop"])
                and arrival < row["first"] <= row["stop"] <= raw["elapsed"], "arrival clock")
        expected = {"key": t.key, "prompt": sha(encode(ids)), "length": len(ids),
                    "arrival": arrival, "first": row["first"], "stop": row["stop"],
                    "tokens": tokens, "reason": "eos" if ended else "length",
                    "answer": answer, "correct": ended and t.grade(answer)}
        require(encode(row) == encode(expected), "identity or grade")
    check = replay(inputs, [r["tokens"] for r in rows], [t.limit for t in jobs], lead, plan,
                   plan["depth"] if candidate else 0, plan["match"], stops, policy=policy)
    require(encode(check["prefix"]) == encode(list(events)), "shared prefix execution")
    require(encode([raw[k] for k in ("engine_steps", "groups", "verification")])
            == encode([check[k] for k in ("engine_steps", "groups", "verification")]), "execution counters")
    calls = raw["calls"]
    require(type(calls) is list and len(calls) == len(check["shapes"]), "native dispatch count")
    mark = 0
    for call, shape in zip(calls, check["shapes"], strict=True):
        begin, end, size, outputs = call
        require(_ns(begin) and _ns(end) and mark <= begin < end <= raw["elapsed"]
                and encode([size, outputs]) == encode(shape), "native dispatch")
        mark = end
    for i, row in enumerate(rows):
        for key, observed in (("first", row["first"]), ("last", row["stop"])):
            pos = check[key][i]
            require(0 <= pos < len(calls) and calls[pos][1] <= observed
                    and (pos + 1 == len(calls) or observed <= calls[pos + 1][0]), "escaped dispatch")
    if lead:
        ix = check["release"]
        require(ix and max(r["first"] for r in rows[:lead]) <= rows[lead]["arrival"]
                and calls[ix - 1][1] <= rows[lead]["arrival"] < calls[ix][0], "late release")
    return check


def read(folder, tokenizer, stage, match, *, anchors=None):
    """Both anchors must come from outside the untrusted payload."""
    bundled = type(folder) is dict
    if not bundled:
        folder = Path(folder)
    seen = set()

    def load(name):
        require(name not in seen, "duplicate member")
        seen.add(name)
        if bundled:
            require(name in folder, "missing member")
            raw = encode(folder[name])
            require(len(raw) <= 2**20, "member size")
            return folder[name], sha(raw)
        f = folder / name
        require(not f.is_symlink() and f.is_file() and f.stat().st_size <= 2**20, "member")
        raw = f.read_bytes()
        parsed = json.loads(raw)
        require(encode(parsed) == raw, "canonical record")
        return parsed, sha(raw)

    start, root = load("start.json")
    end, seal = load("end.json")
    historical = (root, seal) in (CALIBRATION, UNSEEN)
    require((root, seal) == anchors, "untrusted archive")
    require(set(start) == {"plan", "source", "hardware", "time_ns"}
            and set(end) == {"tip", "time_ns", "max_rss_kib"}
            and _ns(end["max_rss_kib"], 64 * 1024**2)
            and type(start["time_ns"]) is int and type(end["time_ns"]) is int
            and 0 < start["time_ns"] < end["time_ns"], "study envelope")
    transfer = stage == "transfer"
    if transfer:
        from . import recurrent_followup as study

        plan = study.design()
        require(type(match) is int and match == plan["match"], "transfer match")
    else:
        study = p
        plan = p.design(stage, 2, match)
    require(encode(plan) == encode(start["plan"]), "foreign plan")
    if not historical:
        require(start["source"] == study.sources(), "source identity")
    native = p.trace.build.LIBS
    require(start["hardware"] == {
        "model": p.trace.probe.MODEL, "native": {"llama_backend_init": native["llama"],
        "ggml_backend_reg_count": native["ggml"], "ggml_init": native["ggml-base"],
        "backend/CPU": native["ggml-cpu"]}, "cores": [0, 1], **p.trace.DENY}, "hardware")
    tip = root
    result = []
    memory = {}
    runtime = 0
    for i, order in enumerate(study.ORDERS):
        panel = study.cases(i, "A") if transfer else p.cases(stage, i)
        examples = {name: {"order": i, "name": name, "lead": lead,
                           "limits": [t.limit for t in tasks],
                           "inputs": [p.trace.render(tokenizer, t) for t in tasks]}
                    for name, tasks, lead in panel}
        for label in order:
            for name, tasks, lead in (study.cases(i, label) if transfer else panel):
                item, digest = load(f"{i}-{label}-{name}.json")
                fields = {"order", "arm", "load", "parent", "state_bound", "observed"}
                if transfer:
                    fields.update(("prefix", "resident_kib"))
                    require(type(item["prefix"]) is list and _ns(item["resident_kib"], 64 * 1024**2), "memory")
                require(set(item) == fields
                        and type(item["order"]) is int and (item["order"], item["arm"], item["load"], item["parent"])
                        == (i, label, name, tip), "missing or reordered result")
                tip = digest
                experimental = label not in ("A", "AA")
                size = item["state_bound"]
                require(_ns(size, 2**40) and size == memory.setdefault(experimental, size), "state estimate")
                ex = examples[name]
                ex[label] = item["observed"]
                if transfer:
                    ex.setdefault("resources", {})[label] = {key: item[key] for key in
                                                             ("prefix", "state_bound", "resident_kib")}
                _result(ex[label], tokenizer, tasks, ex["inputs"], lead, plan, experimental,
                        () if (root, seal) == CALIBRATION else tokenizer.eos_token_ids,
                        policy=plan.get("fanout", {}).get(label), events=item.get("prefix", ()))
                runtime += ex[label]["elapsed"]
        result.extend(examples.values())
    names = set(folder) if bundled else {x.name for x in folder.iterdir()}
    require(memory[True] > memory[False] and names == seen
            and tip == end["tip"] and runtime <= end["time_ns"] - start["time_ns"], "chain")
    return result
