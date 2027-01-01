"""Verify every operator witness, first/last timestamp and prediction on CPU.

Each native data file is bound to an external start and end digest. The
auditor derives state payloads independently of the worker's byte counters.
Logical state output is not DRAM traffic or a memory allocation reduction.
"""

from __future__ import annotations

import json
from pathlib import Path

from ironmule._experience_store import DIGEST, encode, sha

from . import recurrent_assessment as audit
from . import recurrent_native as n
from . import recurrent_review as r

need = n.need
PREFLIGHT = ("A", "B", "C", "D")


def load(folder, name, limit=1 << 20):
    if type(folder) is dict:
        return folder[name], sha(encode(folder[name]))
    path = Path(folder) / name
    need(path.is_file() and not path.is_symlink() and path.stat().st_size <= limit, "native record")
    raw = path.read_bytes()
    obj = json.loads(raw)
    need(encode(obj) == raw, "native encoding")
    return obj, sha(raw)


def envelope(doc, plan, build, pin, step, label, previous):
    variant = n.VARIANTS[label]
    images = {"llama_backend_init": build["arms"][variant]["llama"],
              "ggml_backend_reg_count": n.build.native.LIBS["ggml"],
              "ggml_init": n.build.native.LIBS["ggml-base"], "backend/CPU": build["observer"]["binary"]}
    fixed = {"source": plan, "build": pin, "loaded": images, "step": step, "label": label,
             "depth": 0 if label == "R" else 2, "weights": n.p.trace.probe.MODEL, **n.p.DENY}
    need(set(doc) == {*fixed, "created", "ended", "bound", "max_rss_kib", "checks" if step < 0 else "waves"}
         and encode({k: doc[k] for k in fixed}) == encode(fixed)
         and all(type(doc[k]) is int for k in ("created", "ended", "max_rss_kib", "bound"))
         and previous < doc["created"] < doc["ended"] and 0 < doc["max_rss_kib"] <= 16 * 1024**2
         and doc["bound"] == (208404480 if label == "R" else 423886848), "native envelope")


def witness(entries, shapes, label):
    state_total = conv_total = 0
    for raw, shape in zip(entries, shapes, strict=True):
        width, tokens = shape
        need(encode(raw[:2]) == encode(shape), "call shape")
        # A Qwen35-0.8B graph executes 18 recurrent layers. Only the
        # two- and three-token verification calls need intermediate rows.
        short = tokens in (2, 3)
        planes = 1 if label == "R" or label in ("B", "D") and not short else 3
        via_set = label != "R" and (label not in ("C", "B") or short)
        stores = 18 * width * min(tokens, planes)
        conv = 18 * width * min(tokens, 3) * 73728 if via_set else 0
        need(encode(raw) == encode([width, tokens, [
            18, 18 * width * tokens, 18 * width * planes, stores, stores * 1048576,
            18 if short and planes == 1 else 0, 18 if tokens > 3 and planes == 3 else 0,
            18 if via_set else 0, conv]]), "native execution")
        state_total += stores * 1048576
        # The single final convolution window is still copied in the stock path.
        conv_total += conv if via_set else 18 * width * 73728
    return {"gdn_state_bytes": state_total, "conv_state_bytes": conv_total}


def probes(records):
    need(set(records) == set(PREFLIGHT), "incomplete graph checks")
    reference = []
    for label in PREFLIGHT:
        challenge = []
        for example, shape in zip(records[label]["checks"], n.PROBE, strict=True):
            width, tokens, _ = shape
            before, after = example["before"], example["after"]
            need(set(example) == {"before", "after", "shape", "calls"}
                 and encode(example["shape"]) == encode(shape) and len(before) == width * tokens
                 and len(after) == width and all(DIGEST.fullmatch(h) for h in before + after), "projection")
            witness(example["calls"], [[width, tokens], [width, 1]], label)
            challenge.extend(before + after)
        if label == "A":
            reference = challenge
        need(challenge == reference, "changed logits or rollback continuation")
    return {"graphs": len(records), "vectors_per_graph": len(reference),
            "float32_per_vector": 248320, "exact": sha(encode(reference))}


def read(folder, tok, *, anchors):
    start, root = load(folder, "start.json")
    end, seal = load(folder, "end.json")
    need((root, seal) == anchors, "untrusted native run")
    plan = sha(encode(start["plan"]))
    build = start["build"]
    pin = sha(encode(build))
    need(encode(n.manifest()) == encode(start["plan"]) and type(start["created"]) is int
         and type(end["ended"]) is int and set(start) == {"build", "plan", "created"}
         and set(end) == {"ended", "records"}, "native manifest")
    previous, hashes = start["created"], {}

    def fetch(step, label):
        nonlocal previous
        name = f"{step}-{label}.json"
        data, hashes[name] = load(folder, name)
        envelope(data, plan, build, pin, step, label, previous)
        previous = data["ended"]
        return data

    tested = probes({key: fetch(-1, key) for key in PREFLIGHT})
    examples = []
    for i, order in enumerate(n.ORDERS):
        current = {}
        for label in order:
            record = fetch(i, label)
            duration = 0
            for raw, (name, tasks) in zip(record["waves"], n.tasks(i, label), strict=True):
                need(set(raw) == {"trace", "key", "native"} and raw["key"] == name, "wrong assignment")
                inputs = [n.p.trace.render(tok, t) for t in tasks]
                trial = raw["trace"]
                expected = r._result(trial, tok, tasks, inputs, 0, n.DESIGN, label != "R", tok.eos_token_ids)
                duration += trial["elapsed"]
                ex = current.setdefault(name, {"name": name, "lead": 0, "inputs": inputs,
                                               "order": i, "charge": {}})
                need(ex["inputs"] == inputs, "foreign sequences")
                ex[label] = trial
                payload = witness(raw["native"], expected["dimensions"], label)
                ex["charge"][label] = {**payload, "bound_bytes": record["bound"],
                                      "process_rss_kib": record["max_rss_kib"]}
            need(duration <= record["ended"] - record["created"], "uncovered execution")
        examples.extend(current.values())
    names = set(folder) if type(folder) is dict else {f.name for f in Path(folder).iterdir()}
    need(previous < end["ended"] and hashes == end["records"]
         and names == {"start.json", "end.json", *hashes}, "unbound native record")
    return {"checks": tested, "rows": [compare(ex) for ex in examples], "post_hoc": False,
            "elapsed_ns": end["ended"] - start["created"], "vote": None, **n.p.DENY}


def compare(ex):
    observations = {k: audit.metrics([ex[k]]) for k in ex["charge"]}
    identities = {k: audit.identity(ex[k]) for k in observations}
    controls = {k: audit.margins(observations["B"], observations[k]) for k in ("A", "AA", "R")}
    return {
        "order": ex["order"], "case": ex["name"], "state": ex["charge"], "metrics": observations,
        "arms_identical": len(set(identities.values())) == 1,
        "accuracy_clean": all(row["accuracy"] == 1.0 for row in observations.values()),
        "margins": controls, "regressions": {k: [m for m, v in vals.items() if v < 0] for k, vals in controls.items()},
        "calls": {k: len(ex[k]["calls"]) for k in observations},
        "time_ns": {k: audit.accounting(ex[k]) for k in observations},
    }
