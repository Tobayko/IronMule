"""Decode every GGML projection and compare with equations fixed outside GGML."""

import struct
from collections import Counter
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_row177 as plan
from . import dream_row177_build as build
from .dream_match import need

HEADER = struct.Struct("<HHH")
SLOT = struct.Struct("<BB5HI")
ROW = 8 * SLOT.size


def verify_build(evidence, menu, plain, altered):
    need(
        evidence["hardware"] == "cpu"
        and evidence["layers"] == 0
        and evidence["device"] is False
        and evidence["model"] is False
        and evidence["libs"]
        == {
            "/libs/lib" + s + ".so.1": build.old.hook.native.LIBS[s]
            for s in ("ggml-base", "ggml-cpu")
        }
        and evidence["source"]
        == build.SOURCE
        == sha(Path(__file__).with_name("dream_row177.cpp").read_bytes())
        and evidence["plan"] == build.PLAN == sha(menu)
        and evidence["built"]["digest"] == build.OBJECT
        and evidence["linked"]["digest"] == build.IMAGE
        and all(
            type(x) is int and x > 0
            for x in (
                evidence["built"]["ns"],
                evidence["linked"]["ns"],
                evidence["elapsed_ns"],
            )
        )
        and encode(evidence["transport"])
        == encode(
            {
                "combined": sha(plain + altered),
                "length": len(plain) + len(altered),
                "children": [0],
                "err": sha(b""),
            }
        ),
        "unbound execution",
    )


def order(n, kind):
    need(
        type(n) is int and n == 110 and type(kind) is int and kind in plan.FAULTS,
        "unexpected perturbation",
    )
    if kind == 6:
        return tuple(
            x for pair in zip(range(55), range(55, 110), strict=True) for x in pair
        )
    i = 0 if kind == 2 else 54
    return (*range(i), i + 1, i, *range(i + 2, n))


def oracle(tags, kind=0):
    """Emit expected bytes from inputs alone, including mismatched down routes."""
    n = len(tags)
    need(
        type(kind) is int
        and kind in (0, 1, *plan.FAULTS)
        and 0 < n <= 512
        and all(type(t) is int and 0 <= t < 512 for t in tags)
        and len(set(tags)) == n,
        "invalid origin",
    )
    moved = order(n, kind) if kind > 1 else tuple(range(n))
    body = bytearray(n * ROW)
    for j, k in enumerate(moved):
        # The RMS denominator is sqrt((7.5^2 + 287/4)/512) = 1/2.
        tag = tags[j if kind in (4, 5) else k]
        route = tags[j if kind == 4 else k]
        down = tags[k]
        for rank in range(8):
            e = (37 * route + rank * (1 + 2 * (route // 256))) % 256
            d = (37 * down + rank * (1 + 2 * (down // 256))) % 256
            SLOT.pack_into(
                body,
                j * ROW + rank * SLOT.size,
                e,
                d,
                15 * (tag + 1),
                15 * (e + 1),
                15 * (e + 1),
                15,
                15 * (tag + e + 2),
                15 * (e + 2) * (d + 1),
            )
    return bytes(body)


def require_origin(tags, body):
    need(
        type(body) is bytes and body == oracle(tags), "unverified origin or projection"
    )


def frames(groups, plain, altered):
    """Consume both buffers once. Every final crop must equal the original selected rows."""
    need(type(plain) is type(altered) is bytes, "mutable output")
    inputs = (plain, altered)
    used = [0, 0]
    full = None
    for s, kind in plan.trials(groups):
        arm = int(kind >= 2)
        data = inputs[arm]
        start = used[arm]
        tags = s.tags if kind != 1 else tuple(s.tags[j] for j in s.outputs())
        pos = start + HEADER.size
        end = pos + ROW * len(tags)
        need(
            end <= len(data)
            and HEADER.unpack_from(data, start) == (s.ordinal, kind, len(tags)),
            "graph frame",
        )
        body = data[pos:end]
        used[arm] = end
        if kind == 1:
            need(
                body == b"".join(full[j * ROW : (j + 1) * ROW] for j in s.outputs()),
                "selected row mismatch",
            )
        if kind == 0:
            full = body
        if arm:
            need(body == oracle(tags, kind), "unexpected intervention")
            try:
                require_origin(tags, body)
            except ValueError:
                pass
            else:
                need(False, "undetected intervention")
        else:
            require_origin(tags, body)
        yield s, kind, body
    need(used == list(map(len, inputs)), "unassigned graph data")


def diagnosis(tags, body):
    """Locate the first inconsistent boundary without consulting the arm label."""
    expected = oracle(tags)
    need(type(body) is bytes and len(body) == len(expected), "lost ranks")
    bad = Counter()
    for truth, obs in zip(
        SLOT.iter_unpack(expected), SLOT.iter_unpack(body), strict=True
    ):
        e, d, u, v, g, h, x, y = obs
        need(
            v == g == 15 * (e + 1)
            and h == 15
            and x == u + g
            and y == (v + h) * (d + 1),
            "inconsistent projections",
        )
        bad["up_tag"] += u != truth[2]
        bad["ids"] += e != truth[0]
        bad["down_ids"] += d != truth[1]
        bad["agreement"] += e != d
        bad["output"] += obs[-2:] != truth[-2:]
    need(
        all(
            Counter(expected[i :: SLOT.size]) == Counter(body[i :: SLOT.size])
            for i in (0, 1)
        ),
        "changed histogram",
    )
    if bad["up_tag"]:
        stage = "activation"
    elif bad["ids"]:
        stage = "selection"
    elif bad["down_ids"]:
        stage = "down"
    else:
        stage = "intact"
    return stage, dict(bad)
