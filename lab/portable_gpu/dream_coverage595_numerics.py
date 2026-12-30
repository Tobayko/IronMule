"""Audit the direct reference, including its private-operand commitments.

The public audit can check provenance and correspondence, never recompute
the redacted floats. Repeating the numerical check requires the model and
the two original private snapshots.
"""

from collections import Counter

from ironmule import expert_tiles
from ironmule._experience_store import encode, sha

from .dream_match import need
from .dream_pairs494_counters import digest, get, same

MODEL = "9034de286327d78fdb1c2e9c94d623443549b7ca12e967f361900c903ddfa11c"
REFERENCE = "ec4bfa5982abb4f56dde07d25857a3bd227f61c27da6d73fbf73f39968aa0666"
PRICE = "6503d05cebbc55d64b13d346be53453fd40ad6afde60496adc42463bdeb5e74c"
PARENT = "dedb0946e6a93a2310f18ccc151f38d16f68af2283c727e6bc09a8965393c41b"
BINARY = "b44b6ec66ae87be351e7ba436b6036b45d2bed3eae98dd55e0e05e40126b425d"
SHADOW = {"device": False, "service": False, "grant": False}


def distribution(raw):
    fresh = get(raw, "accepted571")
    groups = get(raw, "maps571")
    declarations = get(raw, "source571")["graphs"]
    need(
        fresh["fresh"] is True
        and fresh["layers"] == 159
        and not fresh["gpu"]
        and fresh["groups"] == len(groups) == len(declarations) == 24,
        "unmatched source panel",
    )
    counts = []
    for group, shapes in zip(groups, declarations, strict=True):
        need(len(group["blocks"]) == len(shapes) > 0, "different graph partition")
        for graph, n in zip(group["blocks"], shapes, strict=True):
            need(
                len(graph) == 3 and type(n) is int and 2 <= n <= 256,
                "bad physical layer",
            )
            for row in graph:
                hits = tuple(row)
                need(expert_tiles.size(hits) == n, "unbound histogram")
                counts.append(hits)
    need(len(counts) == 159 and sum(map(sum, counts)) == 85176, "missing assignments")
    return counts


def progress(hits, arrivals, elapsed):
    """Check all sixteen checkpoints against independently recorded routes."""
    need(type(arrivals) is list and len(arrivals) == 16, "missing progress signal")
    at = 0
    for step, record in enumerate(arrivals, 1):
        need(
            type(record) is list
            and len(record) == 3
            and all(type(v) is int for v in record),
            "bad progress measurement",
        )
        high, completed, tick = record
        need(
            high == 16 * step and completed == sum(hits[:high]) and at < tick < elapsed,
            "coverage differs from capture",
        )
        at = tick


def proof(input_, layer, counts, identities):
    need(
        type(input_) is dict
        and set(input_)
        == {
            "inputs",
            "operators",
            "banks",
            "direct",
            "experts",
            "assignments",
            "fused_words",
            "split_fused_different",
        }
        and digest(input_["direct"]),
        "incomplete reference",
    )
    hits = [sum(part) for part in zip(*counts[layer::3], strict=True)]
    banks = input_["banks"]
    need(
        type(banks) is dict
        and set(banks) == {str(e) for e, n in enumerate(hits) if n}
        and all(
            type(v) is list and len(v) == 2 and all(map(digest, v))
            for v in banks.values()
        )
        and input_["operators"] == sha(encode(banks))
        and type(input_["experts"]) is int
        and input_["experts"] == len(banks),
        "unknown weight layout",
    )
    rows = input_["inputs"]
    need(type(rows) is list and len(rows) == 53, "incomplete model answers")
    for g, record in enumerate(rows):
        i = 3 * g + layer
        ident = identities[i]["identity"]
        need(
            type(record) is dict
            and set(record) == {"n", "ids", "activation", "packed", "output"}
            and ident["index"] == i
            and ident["layer"] == layer
            and ident["ids"] == record["ids"]
            and ident["map"] == sha(encode(list(counts[i])))
            and type(record["n"]) is int
            and 8 * record["n"] == sum(counts[i]) == 8 * ident["n"]
            and all(
                digest(record[k]) for k in ("ids", "activation", "packed", "output")
            ),
            "unbound private input",
        )
    comparison = input_["split_fused_different"]
    need(
        type(input_["assignments"]) is int
        and input_["assignments"] == sum(hits) == 28392
        and type(input_["fused_words"]) is int
        and input_["fused_words"] == 1024 * sum(hits)
        and type(comparison) is dict
        and set(comparison) == {"gate", "up"}
        and all(
            type(v) is int and 0 <= v <= 512 * sum(hits) for v in comparison.values()
        ),
        "invalid comparison counts",
    )
    return hits


def verify(raw, counts, layout, panels):
    need(
        sha(raw["before592.json"]) == REFERENCE
        and sha(raw["before593.json"]) == PRICE
        and sha(raw["lesson590.json"].removesuffix(b"\n")) == PARENT,
        "reference was not precommitted",
    )
    seed = get(raw, "before592")
    same(
        seed,
        dict(
            assignment=layout["order"],
            graph_count=53,
            model=MODEL,
            rows=85176,
            depth=3,
            rank_count=8,
            reference="fused",
            word_bits=32,
            sources=seed["sources"],
            **SHADOW,
        ),
    )
    doc = get(raw, "reference592")
    start = doc["start"]
    end = doc["end"]
    need(
        type(start) is int
        and type(end) is int
        and 0 < start < end < start + 3600_000_000_000
        and type(doc["progress"]) is list
        and len(doc["progress"]) == 3,
        "invalid reference interval",
    )
    pieces = []
    changes = Counter()
    for layer in range(3):
        part = get(raw, "layer592-" + str(layer))
        need(
            set(part) == {"layer", "started", "elapsed", "cpu_ns", "peak_kib", "proof"}
            and all(
                type(part[k]) is int and part[k] > 0
                for k in ("started", "elapsed", "cpu_ns", "peak_kib")
            )
            and type(part["layer"]) is int
            and part["layer"] == layer
            and start < part["started"] < part["started"] + part["elapsed"] <= end
            and part["cpu_ns"] <= 3005_000_000_000
            and part["peak_kib"] <= 4 << 20,
            "invalid worker interval",
        )
        ref = part["proof"]
        hits = proof(ref, layer, counts, panels)
        progress(hits, doc["progress"][layer], part["elapsed"])
        changes.update(ref["split_fused_different"])
        pieces.append(part)
    same(
        doc,
        dict(
            seed=sha(encode(seed)),
            start=start,
            end=end,
            wall_ns=end - start,
            progress=doc["progress"],
            receipts=[sha(encode(v)) for v in pieces],
            cpu_ns=sum(v["cpu_ns"] for v in pieces),
            fused_words=sum(v["proof"]["fused_words"] for v in pieces),
            **SHADOW,
        ),
    )
    summary = dict(
        oracle=sha(encode(doc)),
        workers=3,
        assignments=85176,
        words=doc["fused_words"],
        arithmetic="fused",
        split_differences=dict(changes),
        wall_ns=doc["wall_ns"],
        cpu_ns=doc["cpu_ns"],
        peak_kib_per_worker=[v["peak_kib"] for v in pieces],
        experts=[p["proof"]["experts"] for p in pieces],
        end=end,
        **SHADOW,
    )
    return [p["proof"] for p in pieces], summary
