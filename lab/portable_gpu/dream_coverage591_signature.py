"""Exact block signatures for the frozen reader, including low address wraps.

A V587 signature at a given path, logical width and side is invariant
except for five carry counts. Derive those five from the geometry before
checking a new block. Never infer a new template from the test stream.
"""

from struct import Struct

from ironmule import expert_binding as binding
from ironmule import expert_carry
from ironmule._experience_store import sha

from . import dream_frontier587_trace as trace
from .dream_match import need
from .dream_pairs494_counters import get, unpack

START = 22 * 8
STOP = 27 * 8
CARRIES = Struct("<5Q")
HEADER = trace.HEADER.size
SITES = {"pair": 1034, "single": 1049}


def identify(raw, pages):
    """Build the public, data-independent reference from archived steps."""
    need(
        set(pages) == set(SITES)
        and all(
            sha(page.program.code) == trace.ir.PINS[k]
            and trace.size(page) == HEADER + trace.SITE.size * SITES[k]
            for k, page in pages.items()
        ),
        "unmatched counter program",
    )
    proof = get(raw, "attested587")
    book = get(raw, "input587")
    workers = get(raw, "checked587")
    archive = get(raw, "counters590")
    templates = {}
    checked = 0
    for name in workers["order"]:
        worker = workers["workers"][name]
        kind = worker["page"]
        examples = book["records"][worker["input"]]["samples"]
        data = unpack(raw[name + ".steps.z"])
        need(sha(data) == archive[name]["counters"], "wrong redacted blocks")
        stride = trace.size(pages[kind])
        at = 0
        for item in examples:
            w = item["width"]
            mode = item["mode"]
            need(kind == ("pair" if w > 8 else "single"), "mixed path")
            fingerprints = []
            for j in range(16 if w > 8 else 8):
                block = data[at : at + stride]
                need(len(block) == stride, "truncated baseline")
                fingerprints.append(sha(block[HEADER:]))
                key = (mode, w, j // 8)
                signature = (block[:START], block[STOP:])
                need(
                    templates.setdefault(key, signature) == signature,
                    "variant signature",
                )
                checked += 1
                at += stride
            need(
                fingerprints == proof["patterns"][mode + str(w)],
                "different recorded execution",
            )
        need(at == len(data), "trailing baseline data")
    need(checked == 1344 and len(templates) == 34, "missing baseline paths")
    return templates


def block_signature(templates, case, j):
    need(not case.legacy, "untagged work")
    low = case.low
    right = case.second if case.width > 8 else None
    data = binding.Group(case.e, low, case.first, right, case.labels)
    wrap = expert_carry.predict(case.n, data, j)
    head, tail = templates[case.label(), case.width, j // 8]
    return head, CARRIES.pack(*wrap.values()), tail


def check(templates, case, raw):
    need(type(raw) is bytes and not case.legacy, "unsupported traffic")
    count = 16 if case.width > 8 else 8
    stride = HEADER + trace.SITE.size * SITES[case.label()]
    need(len(raw) == count * stride, "missing blocks")
    expected = bytearray()
    for j in range(count):
        head, carries, tail = block_signature(templates, case, j)
        block = raw[j * stride : (j + 1) * stride]
        need(
            block[:START] == head and block[STOP:] == tail,
            "changed execution mask or per-site counters",
        )
        need(block[START:STOP] == carries, "incorrect low-word wrap")
        expected.extend(carries)
    return bytes(expected)
