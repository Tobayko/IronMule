"""Whole path replay against the original tag, with a predeclared loss rule.

This bounded screen compares input operands and address selection on
SM86. It explicitly excludes kernel timing, installation and qualification.
"""

from collections import Counter

import numpy as np

from ironmule import expert_table
from ironmule._experience_store import encode, sha

from . import dream_pairs487_cuda as code
from . import dream_pairs490_machine as machine
from .dream_match import need

root = machine.root
UINT = machine.UINT
GRIDS = root.tiles.WARPS * root.tiles.GRID_Y


def synthetic():
    """All code, expert and legal live-width combinations. No tuning cases."""
    rows = []
    for e in range(256):
        for d in range(17):
            for width in range(1, 9) if d == 0 else [8 if d <= 8 else d - 8]:
                rows.append([e, 8, 8 + width, d, 24])
    return np.array(rows, dtype=UINT)


def original(prog, rows):
    """Price the same independent domain with the previous unaltered helper."""
    prices = {}
    result = []
    for _, lo, hi, d, n in rows.tolist():
        key = lo, hi, d, n
        if key not in prices:
            v = (0, lo, hi, 0x4800 + d if d else 0)
            out = root.execute(prog, 0, [v], n, 0, None)
            need(
                out[0] == d and out[1] == (d != 0) and len(out[3]) == 4,
                "original route",
            )
            prices[key] = out[2].bit_count()
        result.append(prices[key])
    return np.array(result, dtype=np.int16)


def inputs(rows, fmt):
    """Encode with an independent arithmetic formula, not the CUDA expression."""
    result = rows.copy()
    result[:, 3] = [expert_table.word(fmt, e, d) for e, _, _, d, _ in rows.tolist()]
    return result


def active(prog, rows, expected):
    result = machine.execute(prog, rows)
    full = expected != 0
    need(
        np.array_equal(result["expert"], rows[:, 0])
        and np.array_equal(result["decision"], expected)
        and np.all(result["pc"] == np.where(full, len(prog.operations), -1)),
        "incorrect mapping",
    )
    return result


def domain(prog, layout, raw, baseline):
    normal = inputs(raw, layout)
    observed = active(prog, normal, raw[:, 3])
    legacy = raw.copy()
    legacy[:, 3] = 0
    back = active(prog, legacy, legacy[:, 3])
    need(np.all(back["reads"] == 4) and back["legacy"].all(), "invalid legacy lookup")
    # Keep one representative for each of the 4,352 words. Corrupt each
    # bit, not just one bit from each field. No triple can become zero.
    select = (raw[:, 3] != 0) | (raw[:, 2] == 9)
    words = normal[select]
    need(len(np.unique(words[:, 3])) == len(words) == 4352, "word collision")
    corrupt = np.repeat(words, 32, axis=0)
    corrupt[:, 3] ^= np.tile(
        np.left_shift(np.uint32(1), np.arange(32, dtype=UINT)), len(words)
    )
    bad = machine.execute(prog, corrupt)
    need(np.all(bad["pc"] == -2), "accepted one-bit error")
    # Width and availability guards are independent of the word checksum.
    wrong = normal[raw[:, 3] != 0].copy()
    decisions = raw[raw[:, 3] != 0, 3]
    first = decisions <= 8
    wrong[first, 2] -= 1
    wrong[~first, 2] = 8 + ((decisions[~first] - 8) % 8 + 1)
    insufficient = normal[raw[:, 3] != 0].copy()
    insufficient[first, 4] = 16
    insufficient[~first, 1:3] -= 8
    invalid = np.vstack([wrong, insufficient])
    need(np.all(machine.execute(prog, invalid)["pc"] == -2), "invalid split accepted")
    delta = observed["visits"] - baseline
    full = raw[:, 3] != 0
    summary = {}
    for label, which in (
        ("single", ~full),
        ("first", full & (raw[:, 3] <= 8)),
        ("second", raw[:, 3] > 8),
    ):
        summary[label] = {
            "loads": sorted(map(int, np.unique(observed["reads"][which]))),
            "visits": sorted(map(int, np.unique(observed["visits"][which]))),
            "extra": sorted(map(int, np.unique(delta[which]))),
        }
    return {
        "domain": len(raw),
        "untagged": len(legacy),
        "faults": len(bad["pc"]),
        "shape_faults": len(invalid),
        "active": summary,
        "legacy_visits": int(back["visits"].max()),
        "extra": int(delta.max()),
        "no_extra_load": bool(
            np.all(observed["reads"] == 3) and not observed["legacy"].any()
        ),
    }


def panel(counts, layout):
    """Build every synthetic private table and check *all* rows before replay."""
    blocks = []
    sizes = []
    model = layout.synthesize()
    tags = {(e, d): model.encode(e, d) for e in range(256) for d in range(17)}
    for hist in counts:
        table, choices = root.canonical(hist)
        n = root.tiles.size(hist)
        raw = b"".join(
            expert_table.ROW.pack(e, lo, hi, tags[e, max(0, d)])
            for (e, lo, hi, _), d in zip(table, choices, strict=True)
        )
        observed = expert_table.verify(
            hist, raw, layout=layout, expected_sha256=sha(raw)
        )
        need(observed == tuple(choices), "mismatched route")
        m = np.frombuffer(raw, dtype=UINT).reshape((-1, 4))
        blocks.append(np.column_stack([m, np.full(len(m), 8 * n, dtype=UINT)]))
        sizes.append(len(m))
    return np.vstack(blocks), sizes


def replay(prog, packed, sizes, choices, refs):
    need(
        len(packed) == len(choices) == sum(sizes) and len(refs) == len(sizes),
        "wrong panel",
    )
    active_mask = choices >= 0
    out = machine.execute(prog, packed)
    is_split = choices > 0
    need(
        np.all(
            out["pc"]
            == np.where(active_mask, np.where(is_split, len(prog.operations), -1), -3)
        )
        and np.all(out["decision"][active_mask] == choices[active_mask])
        and np.all(out["expert"][active_mask] == packed[active_mask, 0])
        and np.all(out["reads"][~active_mask] == 2)
        and np.all(out["visits"][~active_mask] == 9)
        and not out["legacy"][~active_mask].any(),
        "unrecognized map",
    )
    empty = int((~active_mask).sum())
    results = []
    start = 0
    for size, report in zip(sizes, refs, strict=True):
        end = start + size
        n = report["n"]
        need(size == n + 256, "shape")
        demand = int(out["reads"][start:end].sum()) * GRIDS
        cost = int(out["visits"][start:end].sum()) * GRIDS
        tests = report["rows"]
        ordinary = tests[root.BASE]
        old = tests["tg"]
        amount = 128 * demand
        saving = old["saved"] + old["operand_bytes"] - amount
        need(
            cost >= 0
            and amount >= ordinary["operand_bytes"]
            and saving < report["base"],
            "wrong charge",
        )
        results.append([amount, demand, cost, saving, cost - old["prefix_pc_visits"]])
        start = end
    return {
        "rows": results,
        "descriptors": start,
        "empty": empty,
        "loads": int(out["reads"].sum()),
        "legacy": int(out["legacy"].sum()),
        "paired": int(is_split.sum()),
    }


def _resources(meta, original, cap):
    counts = meta["opcodes"]

    def collect(d, name):
        return sum(n for k, n in d.items() if k.split(".")[0] in name)

    reasons = []
    if meta["registers"] > cap:
        reasons.append("registers")
    if collect(counts, {"LDL", "STL"}):
        reasons.append("spill")
    if collect(counts, {"MEMBAR", "FENCE"}) > collect(
        original["opcodes"], {"MEMBAR", "FENCE"}
    ):
        reasons.append("fence")
    if collect(counts, {"CALL"}) > collect(original["opcodes"], {"CALL"}):
        reasons.append("call")
    return reasons


def screen(front, reader, writer, base_read, base_write):
    """Choose for full recompilation only. Quarantine forecast failures."""
    pairs, readers, writers = code.catalog()
    need(
        set(front) == set(reader) == set(readers) and set(writer) == set(writers),
        "incomplete screen",
    )
    ranked = []
    reasons = Counter()
    eligible = []
    for name, (a, b) in pairs.items():
        stats = front[a]
        r = reader[a]
        w = writer[b]
        wrong = ["reader_" + k for k in _resources(r, base_read, 128)]
        wrong.extend("writer_" + k for k in _resources(w, base_write, 64))
        if stats["no_extra_load"] is not True:
            wrong.append("speculative_read")
        score = [
            stats["extra"],
            w["static_sites"] * 16,
            r["registers"],
            (w["static_sites"] + r["static_sites"]) * 16,
            name,
        ]
        ranked.append(
            {"reader": a, "writer": b, "key": name, "order": score, "blocked": wrong}
        )
        if not wrong:
            eligible.append(score)
        reasons.update(wrong)
    return {
        "inputs": sha(encode([front, reader, writer, base_read, base_write])),
        "trials": ranked,
        "blocked": dict(reasons),
        "eligible": len(eligible),
        "recompile": min(eligible)[-1] if eligible else None,
        "hardware": False,
        "service": False,
        "approve": False,
        "performance": None,
    }
