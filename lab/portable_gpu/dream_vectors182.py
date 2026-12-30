"""Use measured CPU picks as fixtures only. Synthetic packing is not a GPU run."""

import struct
from collections import Counter

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_dual182 as dual
from . import dream_reuse174 as reuse
from . import dream_row180_memory as previous
from .dream_match import need

trace = previous.study.trace
plan = trace.plan


def extract(folder):
    """Retain the two independent rank lists for every V177 55+55 case."""
    parent = previous.read(folder)
    previous.reconcile(parent)
    groups = plan.segments({k: parent[k] for k in plan.INPUTS})
    selected = []
    for s, kind, body in trace.frames(
        groups, parent["graph177.bin"], parent["changes177.bin"]
    ):
        if not s.pair() or kind == 1:
            continue
        selected.append((s.ordinal, kind, s.tags, body))
    need(len(selected) == 72, "missing native cases")
    return b"".join(
        struct.pack("<HH110H", index, kind, *tags)
        + b"".join(body[j :: trace.SLOT.size] for j in (0, 1))
        for index, kind, tags, body in selected
    )


def cases(data):
    """Check selected native bytes against the independent CPU equations."""
    header = struct.Struct("<HH110H")
    length = header.size + 1760
    need(type(data) is bytes and len(data) == 72 * length, "truncated CPU rows")
    observed = {}
    for offset in range(0, len(data), length):
        index, kind, *tags = header.unpack_from(data, offset)
        need(
            kind in (0, *plan.FAULTS) and index < 847 and (index, kind) not in observed,
            "duplicate CPU rows",
        )
        body = trace.oracle(tags, kind)
        picks = data[offset + header.size : offset + length]
        need(
            picks == body[:: trace.SLOT.size] + body[1 :: trace.SLOT.size],
            "foreign CPU picks",
        )
        observed[index, kind] = (tags, picks)
    ids = sorted(k for k, kind in observed if not kind)
    need(
        len(ids) == 12
        and all(
            (k, arm) in observed and observed[k, arm][0] == observed[k, 0][0]
            for k in ids
            for arm in plan.FAULTS
        ),
        "unbound variants",
    )
    entries = []
    for arm in (0, 2, 3, 6, 5, 4):
        for k in ids:
            picks = observed[k, arm][1]
            entries.append((arm, picks[:880], picks[880:], observed[k, 0][1][:880]))
    for a, b in reuse.examples():
        rows = reuse.witness(55, 55, a, b)[0]
        picks = bytes(e for row in rows for e in row)
        entries.append((-1, picks, picks, picks))
    return entries


def arrays(picks, width):
    """Construct the stable compact rows without the decoder's NumPy sort."""
    flat = list(picks)
    n = len(picks) // 8
    need(len(picks) == 8 * n and width in (8, 16), "fixture size")
    positions = [[] for _ in range(256)]
    for i, e in enumerate(flat):
        positions[e].append(i)
    order = [i for group in positions for i in group]
    seams = (len(flat) + width - 1) // width
    table = [None] * (seams + 256)
    start = 0
    for e, group in enumerate(positions):
        end = start + len(group)
        table[seams + e] = (e, end, end, 0)
        for low in range(start, end, width):
            high = min(end, low + width)
            seam = (low + width - 1) // width
            table[seam if seam * width < high else seams + e] = (e, low, high, 0)
        start = end
    need(all(t is not None for t in table), "empty seam")
    return np.asarray(table, dtype="<i4"), np.asarray(order, dtype="<i4")


def packet(pairs, n, width, key, host=False):
    need(len(pairs) == 39, "fixture layers")
    size = 8 * n
    length = dual.words(n, width)
    src = bytearray()
    compact = bytearray()
    for ordinal, picks in enumerate(p for pair in pairs for p in pair):
        role = ordinal % 2
        dims = dual.LAYOUT[role]
        need(len(picks) == size, "fixture rows")
        table, dst = arrays(picks, width)
        if role:
            source = dst.copy()
        else:
            source = np.empty_like(dst)
            source[dst] = np.arange(size)
        maps = table.tobytes() + dst.tobytes() + source.tobytes()
        selected = np.frombuffer(picks, dtype="u1").astype("<i4")
        if host:
            padded = np.full((n, 256), -100 - ordinal, dtype="<i4")
            padded[:, :8] = selected.reshape(n, 8)
            src.extend(
                bytes.fromhex(key)
                + struct.pack("<7i", n, width, 256, *dims)
                + maps
                + padded.tobytes()
            )
        header = struct.pack(
            "<8I", dual.MAGIC, ordinal, n, width, 256, len(table), size, length
        )
        compact.extend(
            header
            + bytes.fromhex(key)
            + struct.pack("<4i", *dims)
            + maps
            + selected.tobytes()
        )
    return bytes(src), bytes(compact)


def spare(n, width):
    return [
        (bytes((i % 8 + 37 * (i // 8) + j) % 256 for i in range(8 * n)),) * 2
        for j in range(39)
    ]


def vectors(data, host=False):
    entries = cases(data)
    packed = bytearray(struct.pack("<I", 3))
    expected = bytearray()
    summaries = []
    for i, (n, width) in enumerate(((110, 8), (110, 8), (298, 16))):
        key = sha(encode(["synthetic181", sha(data), i, n, width]))
        group = entries[i * 39 : (i + 1) * 39]
        pairs = [(u, d) for _, u, d, _ in group] if group else spare(n, width)
        src, wire = packet(pairs, n, width, key, host)
        packed.extend(src)
        expected.extend(wire)
        detail = dual.compare(dual.decode(wire, n, width, key))
        changed = [k for k, s in enumerate(detail) if s["changed_rows"]]
        need(
            changed == [k for k, (arm, *_) in enumerate(group) if arm == 4]
            and all(s["table_matches"] for s in detail),
            "incorrect paired diagnosis",
        )
        if changed:
            try:
                dual.unpack(wire, n, width, key)
            except ValueError as exc:
                need("disagreement" in str(exc), "wrong refusal")
            else:
                need(False, "down-only change accepted")
        else:
            need(dual.unpack(wire, n, width, key) == detail, "clean packet rejected")
        counts = Counter()
        for arm, up, down, original in group:
            if arm < 0:
                continue
            counts["native"] += 1
            counts["up_only_missed"] += int(arm != 0 and up == original)
            counts["pair_missed"] += int(arm != 0 and up == down)
            counts["both_with_origin_missed"] += int(
                arm != 0 and up == down == original
            )
        summaries.append(
            {
                "n": n,
                "width": width,
                "packet": sha(wire),
                "key": key,
                "changed": changed,
                "detail": sha(encode(detail)),
                "counts": dict(counts),
            }
        )
    return bytes(packed), bytes(expected), summaries
