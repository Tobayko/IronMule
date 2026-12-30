"""Private per-wave receipts. Supervisor identity and whole-archive pin are external."""

import json
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_trace126 as trace
from . import generation_bundle
from .dream_match import need

wire = trace.wire
routes = wire.routes
LIMIT = 160 << 20


def labels():
    return [f"{s}-{k}" for s in routes.paired_35b.SEEDS for k in trace.kernel.CASES]


def check_scope(scope):
    expected = wire.identity(
        scope["hardware"], scope["binary"], scope["challenge"], kind=scope["kind"]
    )
    need(encode(scope) == encode(expected), "unknown build or protocol")


def fingerprints(scope, label, ref, digests):
    need(
        type(digests) is list
        and len(digests) == len(ref["full_shapes"])
        and all(type(x) is str and DIGEST.fullmatch(x) for x in digests),
        "unverified native inputs",
    )
    return sha(encode([scope, label, digests]))


def verify_wave(scope, label, ref, record, packets):
    need(
        set(record) == {"control", "observed", "inputs", "replay", "trace"}
        and encode(record["control"]) == encode(ref) == encode(record["observed"])
        and all(r["correct"] is True for r in ref["reference"]),
        "reference token or shape mismatch",
    )
    need(record["inputs"] == record["replay"], "native input drift")
    bound = fingerprints(scope, label, ref, record["inputs"])
    return trace.join(record["trace"], packets, ref, bound, label)


def build(scope, reference, records):
    """Assemble only after all panels return. Validate again from pinned bytes on import."""
    check_scope(scope)
    ref = routes._reference(reference)
    dest = BytesIO()
    size = 0
    with ZipFile(dest, "x", compression=ZIP_DEFLATED, compresslevel=1) as z:
        z.writestr("scope.json", encode(scope))
        z.writestr("reference.json", reference)
        for label, (name, record, data) in zip(labels(), records, strict=True):
            need(label == name, "wrong wave order")
            verify_wave(scope, label, ref["waves"][label], record, data)
            payload = encode(record)
            size += len(payload) + len(data)
            need(
                size + len(reference) + len(encode(scope)) <= LIMIT, "oversized record"
            )
            z.writestr(label + ".json", payload)
            z.writestr(label + ".i32", data)
    return dest.getvalue()


def _parse(data):
    value = json.loads(data, object_pairs_hook=routes.paired_watch._unique_pairs)
    need(encode(value) == data, "noncanonical receipt")
    return value


def replay(raw, pin, external):
    need(
        type(raw) is bytes and 0 < len(raw) <= LIMIT and sha(raw) == pin,
        "receipt digest",
    )
    check_scope(external)
    result = {}
    with ZipFile(BytesIO(raw)) as z:
        expected = ["scope.json", "reference.json"] + [
            k + x for k in labels() for x in (".json", ".i32")
        ]
        need(
            z.namelist() == expected
            and sum(f.file_size for f in z.infolist()) <= LIMIT
            and not z.comment,
            "archive inventory",
        )
        need(z.read("scope.json") == encode(external), "foreign identity")
        ref = routes._reference(z.read("reference.json"))
        for label in labels():
            r = _parse(z.read(label + ".json"))
            result[label] = verify_wave(
                external, label, ref["waves"][label], r, z.read(label + ".i32")
            )
    return {
        "source": pin,
        "identity": sha(encode(external)),
        "kind": external["kind"],
        "waves": result,
        "performance_evidence": False,
        "serving_authorized": False,
        "graph_transfer": False,
        "cause_confirmed": False,
        "max_proposals": 0,
        "next": "pause",
    }


def audit(path, pin, external):
    return replay(generation_bundle._read(path, LIMIT), pin, external)
