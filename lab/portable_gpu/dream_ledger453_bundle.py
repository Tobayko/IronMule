"""Restore transport metadata from a bounded, exact set of job receipts.

Byte strings enter the verifier as data only. There is no extraction to
disk, directory traversal, native import, worker or compiler entrypoint.
"""

import json
import zlib

from ironmule._experience_store import encode, sha

from . import dream_ledger451_study as study
from .dream_match import need

JOBS = tuple(f"proof450-{tag}-0" for tag in study.tech.EXPECTED) + tuple(
    study.name(*k) for k in study.PROBE + study.TIMED
)
OUTPUTS = tuple(
    tag + suffix for tag in JOBS for suffix in study.SUFFIX if suffix != ".z"
)
META = "supervision453.z"
FOLDERS = ("next", "history")
MAX = 4 << 20


def flatten(key):
    for folder in FOLDERS:
        if key.startswith(folder + "/"):
            key = folder + "--" + key[len(folder) + 1 :]
            break
    need(
        "/" not in key and "\\" not in key and key not in (".", ".."),
        "invalid file key",
    )
    return key


def _name(key):
    for folder in FOLDERS:
        if key.startswith(folder + "--"):
            part = key[len(folder) + 2 :]
            need(
                part
                and part not in (".", "..")
                and "/" not in part
                and "\\" not in part,
                "unrecognized attachment",
            )
            return folder + "/" + part
    return key


def pack(raw):
    stream = encode({k: raw[k].decode("utf-8") for k in OUTPUTS}) + b"\n"
    need(0 < len(stream) <= MAX and META not in raw, "worker metadata overflow")
    result = {flatten(k): v for k, v in raw.items() if k not in OUTPUTS}
    need(len(result) + len(OUTPUTS) == len(raw), "path alias")
    result[META] = zlib.compress(stream, 9)
    need(expand(result) == raw, "metadata not reversible")
    return result


def expand(raw):
    blob = raw[META]
    need(type(blob) is bytes and 0 < len(blob) <= 2 << 20, "storage bound")
    stream = zlib.decompressobj()
    try:
        text = stream.decompress(blob, MAX + 1)
        need(
            stream.eof
            and len(text) <= MAX
            and not stream.unused_data
            and not stream.unconsumed_tail,
            "invalid frames",
        )
        entries = json.loads(text)
    except (zlib.error, UnicodeError, RecursionError) as exc:
        raise ValueError("invalid native job metadata") from exc
    need(
        type(entries) is dict
        and set(entries) == set(OUTPUTS)
        and all(type(s) is str for s in entries.values())
        and encode(entries) + b"\n" == text,
        "changed metadata",
    )
    files = {_name(k): v for k, v in raw.items() if k != META}
    need(
        len(files) == len(raw) - 1 and not (set(files) & set(OUTPUTS)),
        "conflicting metadata",
    )
    return files | {k: s.encode("utf-8") for k, s in entries.items()}


def complete(raw):
    """No mutation between the preflight fence, timed slots and analysis."""
    first = study.load(raw, "before451")
    q = study.load(raw, "qualified451")
    last = study.load(raw, "complete451")
    decision = study.load(raw, "freeze452")
    final = study.load(raw, "scored452")
    study.same(first["plan"], study.PLAN)
    study.same(first["sequence"], study.TIMED)
    study.same(q["runner"], sha(raw["gate451.py"]))
    study.same(q["verifier"], sha(raw["next/dream_ledger451_study.py"]))
    study.same(first["previous"], sha(raw["qualified451.json"]))
    study.same(first["membership"], q["qualification"]["gold"])
    study.same(last["before"], sha(raw["before451.json"]))
    study.same(last["workers"], len(study.TIMED))
    study.same(decision["prior"], sha(raw["complete451.json"]))
    study.same(final["prior"], sha(raw["freeze452.json"]))
    for key, pin in first["links"].items():
        study.same(sha(raw[key]), pin)
    need(
        not any(first[k] for k in ("activation", "advance", "g2", "gpu"))
        and q["stamp"]
        < first["stamp"]
        < study.load(raw, "wave451-timed-0-start")["start"]
        and study.load(raw, "wave451-timed-11-end")["end"]
        == last["end"]
        < last["stamp"]
        < decision["stamp"]
        < final["stamp"],
        "asynchronous or late decision",
    )
    elapsed = sum(
        study.load(raw, study.name(*key) + "-end")["receipt"]["elapsed_ns"]
        for key in study.TIMED
    )
    study.same(last["elapsed_ns"], elapsed)
    for k, path in (
        ("evidence", "profile452.json"),
        ("observed", "reduce452.json"),
        ("result", "result452.json"),
    ):
        study.same(final[k], sha(raw[path]))
    return final
