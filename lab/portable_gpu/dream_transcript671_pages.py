"""Lossless bounded pages for the research journal, with no extraction.

The caller supplies the index digest independently. Records and snapshots are
data only. Only normalized locations in failure reports have an inverse.
The reader never consults a workspace, compiler or external command.
"""

import json
import re
import zlib

from ironmule._experience_store import encode, sha

from .dream_match import need
from .dream_pairs494_counters import digest, same, unpack

INDEX = "index671.json"
PAGE = "receipts671-"
BOUND = 1 << 20
COUNT = 32
SCHEMA = "ironmule.journal-pages/1"
SOURCE = (
    r"(?:ironmule|ironmule_product|lab/portable_gpu|tests/engine)/[a-zA-Z_][a-zA-Z0-9_]*\.py"
    r"|lab/portable_gpu/dream_(?:nibble524\.hpp|pairs493\.cpp|pipeline44[56]\.cpp)"
)
RECEIPT = r"(?:(?:started|checked|spent|result|receipt|window)-[a-zA-Z0-9_-]+\.json|[a-zA-Z0-9_-]+\.monitor)"
# The three fixed public prefixes in the saved diagnostics. Never expand
# a username, host path, arbitrary variable or a supplied path on disk.
LOCATIONS = (
    (b"/" + b"workspace/" + b"scratch/mixed-sparse599/", b"@study/"),
    (b"/" + b"workspace/" + b"IronMule/", b"@project/"),
    (b"/" + b"workspace/" + b".ironmule-venv/bin/", b"@venv/"),
)


def member(name):
    return (
        type(name) is str
        and len(name) <= 160
        and (re.fullmatch(SOURCE, name) or re.fullmatch(RECEIPT, name)) is not None
    )


def translate(data, direction):
    need(
        type(data) is bytes and 0 < len(data) <= BOUND and type(direction) is bool,
        "invalid diagnostic",
    )
    for a, b in LOCATIONS:
        if not direction:
            a, b = b, a
        need(b not in data, "ambiguous location")
        data = data.replace(a, b)
    return data


def seal(issued, notes):
    """Call only on public, screened inputs. Store UTF-8 bytes exactly."""
    need(
        type(issued) is dict
        and issued
        and len(issued) <= 30000
        and all(map(member, issued)),
        "bad journal members",
    )
    need(
        type(notes) is dict and len(notes) <= 128 and not notes.keys() & issued.keys(),
        "bad failure reports",
    )
    diagnostics = {}
    put = {}
    for k, data in sorted(notes.items()):
        need(
            re.fullmatch(r"(?:[a-zA-Z0-9_-]+\.(?:err|log)|cli(?:644|660)\.py)", k),
            "unknown failure input",
        )
        put[k] = translate(data, True)
        need(put[k] != data and translate(put[k], False) == data, "irreversible report")
        diagnostics[k] = [sha(put[k]), sha(data)]
    entries = {}
    page = bytearray()
    slices = []

    def finish():
        need(0 < len(page) <= BOUND and len(slices) < COUNT, "too many page bytes")
        name = PAGE + f"{len(slices):02}.z"
        body = zlib.compress(bytes(page), 9)
        put[name] = body
        slices.append([name, len(page), sha(body)])
        page.clear()

    for k, v in sorted(issued.items()):
        need(type(v) is bytes and 0 < len(v) <= BOUND, "bad entry length")
        v.decode("utf-8", "strict")
        if len(page) + len(v) > BOUND:
            finish()
        entries[k] = [len(slices), len(page), len(v), sha(v)]
        page.extend(v)
    finish()
    unit = {
        "version": SCHEMA,
        "parts": slices,
        "members": entries,
        "diagnostics": diagnostics,
    }
    index = encode(unit) + b"\n"
    need(len(index) < 2 << 20, "overlong page index")
    put[INDEX] = index
    return put, sha(index)


def expand(raw, anchor):
    """Rebuild exact byte inputs in memory. Reject gaps, aliases and tails."""
    body = raw[INDEX]
    need(
        type(body) is bytes
        and 0 < len(body) < 2 << 20
        and digest(anchor)
        and sha(body) == anchor,
        "unbound pages",
    )
    index = json.loads(body)
    need(
        encode(index) + b"\n" == body
        and set(index) == {"version", "parts", "members", "diagnostics"}
        and index["version"] == SCHEMA,
        "different page schema",
    )
    parts, keys, notes = (index[k] for k in ("parts", "members", "diagnostics"))
    need(
        type(parts) is list
        and 0 < len(parts) <= COUNT
        and type(keys) is dict
        and 0 < len(keys) <= 30000
        and type(notes) is dict
        and len(notes) <= 128,
        "bad journal dimensions",
    )
    names = [PAGE + f"{i:02}.z" for i in range(len(parts))]
    need(
        set(names) == {k for k in raw if k.startswith(PAGE)}
        and not keys.keys() & raw.keys(),
        "overlapping pages",
    )
    pages = []
    for name, reference in zip(names, parts, strict=True):
        buf = raw[name]
        need(
            type(buf) is bytes
            and type(reference) is list
            and len(reference) == 3
            and reference[2] == sha(buf),
            "changed page",
        )
        page = unpack(buf, BOUND)
        same(reference, [name, len(page), sha(buf)])
        pages.append(page)
    result = dict(raw)
    for k, hashes in notes.items():
        need(
            re.fullmatch(r"(?:[a-zA-Z0-9_-]+\.(?:err|log)|cli(?:644|660)\.py)", k),
            "unexpected diagnostic",
        )
        item = raw[k]
        decoded = translate(item, False)
        need(item != decoded and translate(decoded, True) == item, "unresolved report")
        same(hashes, [sha(item), sha(decoded)])
        result[k] = decoded
    p = offset = 0
    for k, location in sorted(keys.items()):
        need(
            member(k) and type(location) is list and len(location) == 4,
            "invalid member",
        )
        i, start, length, identity = location
        need(
            all(type(v) is int for v in location[:3])
            and 0 < length <= BOUND
            and digest(identity),
            "bad member size",
        )
        if offset + length > BOUND:
            need(p < len(pages) and offset == len(pages[p]), "missing page tail")
            p += 1
            offset = 0
        need(
            p < len(pages)
            and p == i
            and offset == start
            and offset + length <= len(pages[p]),
            "alias or missing range",
        )
        data = pages[p][offset : offset + length]
        need(sha(data) == identity, "unmatched journal record")
        data.decode("utf-8", "strict")
        result[k] = data
        offset += length
    need(p + 1 == len(pages) and offset == len(pages[p]), "trailing journal bytes")
    return result
