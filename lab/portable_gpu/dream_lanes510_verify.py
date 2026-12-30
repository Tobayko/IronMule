"""Independent ID oracle and closed-form issue counts for both producers."""

import struct
from collections import Counter

from ironmule import expert_codec, expert_table
from ironmule._experience_store import encode, sha

from . import dream_lanes508_writer as machine
from .dream_match import need

BLOCK = struct.Struct("<16I")
SITE = struct.Struct("<3I")
LAYOUT = expert_codec.Format(13, False, True, False, True)


def permutation(ids):
    need(
        type(ids) is bytes and 16 <= len(ids) <= 2048 and not len(ids) % 8,
        "invalid IDs",
    )
    n = len(ids) // 8
    groups = [[] for _ in range(256)]
    for i in range(0, len(ids), 8):
        need(len(set(ids[i : i + 8])) == 8, "repeated expert")
        for j in range(8):
            groups[ids[i + j]].append(i + j)
    counts = tuple(map(len, groups))
    dst = tuple(v for g in groups for v in g)
    reverse = [0] * len(dst)
    for i, col in enumerate(dst):
        reverse[col] = i
    return n, counts, dst, tuple(reverse)


def scopes(key):
    _, _, _, length, last = machine.CONTRACTS[key]
    return sorted(machine.cover(length, last))


def size(key, n):
    need(type(n) is int and 2 <= n <= 256, "bounds")
    return 256 * BLOCK.size + len(scopes(key)) * SITE.size + 80 * n + 4096


def routes(counts):
    slots = expert_table.reference(counts)
    groups = [[] for _ in range(256)]
    for j, (e, low, high, decision) in enumerate(slots):
        groups[e].append((low, high, j, decision))
    for group in groups:
        group.sort()
    return groups


def issue_model(counts, tagged):
    """Derive issue counts by range using panel geometry, never a worker counter."""
    need(type(tagged) is bool, "unknown reader")
    groups = routes(counts)
    n = sum(counts) // 8
    regions = Counter()
    expected = []
    for c, group in zip(counts, groups, strict=True):
        rounds = (n + 15) // 16
        regions[0, 18] += 1
        regions[19, 103] += rounds
        regions[104, 109] += 1
        regions[327, 332] += 1
        regions[560, 562] += 1
        regions[1846, 1847] += 1
        regions[2117, 2118] += 1
        front = 38 + 85 * rounds
        if c:
            # One lane starts every 32 slots. Peel 0..3 rows per lane
            # before the four-row body. Divergent lanes rejoin on BSYNC.
            visits = [(c + 31 - lane) // 32 for lane in range(min(c, 32))]
            peel = max(q % 4 for q in visits)
            quad = max(q // 4 for q in visits)
            regions[333, 344] += 1
            regions[345, 346] += int(peel > 0)
            regions[347, 359] += peel
            regions[360, 362] += 1
            regions[363, 399] += quad
            regions[400, 401] += 1
            front += 17 + 2 * (peel > 0) + 13 * peel + 37 * quad
        seams = len(group) - 1
        need(
            group[-1][2] >= n and all(row[2] < n for row in group[:-1]),
            "bad seam order",
        )
        if tagged:
            even = sum(
                1 for _, _, _, decision in group[:-1] if decision == 0 or decision > 8
            )
            partial = int(group[-1][0] != group[-1][1])
            regions[2119, 2141] += 1
            regions[2142, 2144] += int(seams > 0)
            regions[2167, 2168] += int(seams > 0)
            regions[2169, 2183] += seams
            regions[2184, 2186] += even
            regions[2187, 2207] += seams
            regions[2208, 2213] += 1
            regions[2214, 2227] += partial
            regions[2228, 2244] += 1
            tail = 46 + 5 * (seams > 0) + 36 * seams + 3 * even + 14 * partial
        else:
            regions[2119, 2129] += 1
            regions[2130, 2132] += int(seams > 0)
            regions[2133, 2148] += seams
            regions[2149, 2163] += 1
            tail = 26 + 3 * (seams > 0) + 16 * seams
        expected.append((front, tail, 4 * (1 + seams)))
    sites = Counter()
    for (a, b), m in regions.items():
        for j in range(a, b + 1):
            sites[j] += m
    need(
        sum(sites.values()) == sum(a + b for a, b, _ in expected),
        "invalid issue identity",
    )
    return expected, sites


def audit(key, ids, raw):
    need(key in machine.CONTRACTS and type(raw) is bytes, "invalid result")
    n, counts, dst, reverse = permutation(ids)
    need(len(raw) == size(key, n), "output extent")
    tagged = key == "tagged"
    expected, counts_by_site = issue_model(counts, tagged)
    at = 256 * BLOCK.size
    rows = list(BLOCK.iter_unpack(raw[:at]))
    all_counts = [sum(col) for col in zip(*rows, strict=True)]
    prefix = Counter()
    for values, c, (front, tail, slots) in zip(rows, counts, expected, strict=True):
        a, b, u, v, la, lb, rd, ix, out, tab, loads, writes, vote, red, carry, _ = (
            values
        )
        need(
            (a, b) == (front, tail)
            and u <= a
            and v <= b
            and u <= la <= u * 32
            and lb == v,
            "wrong issue count",
        )
        need(
            rd == 8 * n
            and carry == rd - 4
            and tab == slots
            and ix == out == loads == writes == c
            and vote == 4 * ((n + 15) // 16)
            and red == 1,
            "wrong transactions",
        )
        prefix.update({"issued": a, "enabled": u, "lanes": la})
    need(all_counts[-1] == 20 * n + 1024 - 12, "missing address carry")
    pcs = scopes(key)
    end = at + len(pcs) * SITE.size
    audit_site = Counter()
    for i, (issued, active, lanes) in zip(
        pcs, SITE.iter_unpack(raw[at:end]), strict=True
    ):
        need(
            issued == counts_by_site[i]
            and active <= issued
            and active <= lanes <= 32 * active
            and (i <= 2118 or lanes == active),
            "missing or inconsistent instruction",
        )
        audit_site.update({"issued": issued, "enabled": active, "lanes": lanes})
    calculated = Counter(
        {
            "issued": sum(all_counts[:2]),
            "enabled": sum(all_counts[2:4]),
            "lanes": sum(all_counts[4:6]),
        }
    )
    need(audit_site == calculated, "incomplete dynamic log")
    route = struct.Struct(f"<{n * 8}I")
    need(
        route.unpack_from(raw, end) == reverse
        and route.unpack_from(raw, end + 32 * n) == dst,
        "wrong scatter permutation",
    )
    table = raw[end + 64 * n :]
    codes = expert_table.verify(
        counts, table, layout=LAYOUT if tagged else None, expected_sha256=sha(table)
    )
    need(len(codes) == n + 256, "missing descriptors")
    metrics = dict(calculated)
    metrics.update(
        global_input=4 * all_counts[6],
        global_output=4 * sum(all_counts[7:10]),
        shared_read=4 * all_counts[10],
        shared_write=4 * all_counts[11],
    )
    return {
        "map": sha(encode(list(counts))),
        "ids": sha(ids),
        "n": n,
        "table": sha(table),
        "permutation": sha(raw[end : end + 64 * n]),
        "payload": sha(raw),
        "metrics": metrics,
        "counts": all_counts,
        "before_leader": dict(prefix),
        "leader": dict(calculated - prefix),
        "sites": sha(raw[at:end]),
        "grouped": sum(0 < v <= 8 for v in codes),
        "empty": sum(v < 0 for v in codes),
        "record": sha(encode(list(codes))),
        "hardware": False,
    }
