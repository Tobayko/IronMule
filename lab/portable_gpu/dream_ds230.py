"""Enumerate observed MMQ layouts without inferring the contents of device memory."""

import json
from collections import Counter
from io import BytesIO
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_position189 as observed
from . import dream_position192_memory as history
from .dream_match import need

FILES = ("device173.json", "profile189.json", "reference.json")
SIG = "(mmq_q8_1_ds_layout)1"
NAMES = {
    f"void quantize_mmq_q8_1<{SIG}, true>(": "scatter",
    f"void quantize_mmq_q8_1<{SIG}, false>(": "indexed",
    f"void quantize_mmq_few_id_q8_1<{SIG}>(": "few_id",
}


def classify(name):
    if "quantize_mmq" not in name or "(mmq_q8_1_ds_layout)0" in name:
        return None
    keys = [v for k, v in NAMES.items() if name.startswith(k)]
    need(len(keys) == 1, "unknown conversion")
    return keys[0]


def partition(rows):
    need(
        rows and len({(r["label"], r["index"]) for r in rows}) == len(rows),
        "duplicate marker",
    )
    out = Counter()
    for r in rows:
        parts = Counter({"gaps": r["gap_ns"], "rest": r["other_ns"] + sum(r["suffix"])})
        for role, triples in r["roles"].items():
            need(len(triples) == 39 and role in observed.ROLES, "incomplete projection")
            for mapper, converter, product in triples:
                if role in ("q4", "q5"):
                    parts["mapping"] += mapper
                    parts[role + "_ds4"] += converter
                    parts[role + "_matrix"] += product
                else:
                    parts["rest"] += mapper + converter + product
        need(
            set(r["roles"]) == set(observed.ROLES)
            and min(parts.values()) >= 0
            and sum(parts.values()) == r["span_ns"],
            "time overlap or loss",
        )
        out.update(parts)
    return {
        "markers": len(rows),
        "per_role": len(rows) * 39,
        "ns": dict(out),
        "span_ns": sum(out.values()),
    }


def inventory(profile, raw):
    need(all(sha(raw[k]) == history.PINS[k] for k in FILES), "different sources")
    reference = raw["reference.json"]
    rows = observed.inspect(profile, reference, raw["device173.json"])
    need(encode(rows) + b"\n" == raw["profile189.json"], "different partitions")
    reader = observed.reader
    counts = {"prompt": Counter(), "decode": Counter()}
    waves = reader.cov.routes._reference(reference)["waves"]
    with ZipFile(BytesIO(profile)) as z:
        for label, ref in sorted(waves.items()):
            w = json.loads(z.read(label + ".json"))
            for batch in w["batches"]:
                seq = [w["symbols"][e[2]] for e in batch["events"]]
                found = {i: k for i, s in enumerate(seq) if (k := classify(s[0]))}
                n = batch["prompt"]
                if n:
                    parts = reader.layout(seq, n, ref["width"])
                    expected = {
                        i: ("scatter" if v == "q4_quantize" else "indexed")
                        for i, v in parts.items()
                        if v.endswith("_quantize")
                    }
                    need(expected == found, "detached conversion")
                counts["prompt" if n else "decode"].update(found.values())
    need(
        counts["prompt"] == {"scatter": 39 * len(rows), "indexed": 39 * len(rows)}
        and counts["decode"] == {"scatter": 240, "few_id": 240},
        "different paths",
    )
    split = {
        "55+55": [r for r in rows if r["width"] == 110],
        "55": [r for r in rows if r["width"] == 55],
        "other": [r for r in rows if r["width"] not in (55, 110)],
    }
    return {
        "paths": {k: dict(v) for k, v in counts.items()},
        "time": {k: partition(v) for k, v in split.items()},
        "profile": sha(profile),
        "null_groups_seen": None,
        "ttft_bound": None,
    }
