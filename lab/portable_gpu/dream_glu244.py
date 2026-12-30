"""Independent destination-first control and sensitivity through the Down input."""

from decimal import Decimal, localcontext
from hashlib import sha256
from struct import unpack_from

import numpy as np

from . import dream_ds232 as ds
from . import dream_glu242 as plan
from .dream_match import need

EXTENT = 16 + 1024 + plan.NCASES * 4 * 160


def ideal_table():
    """Prove nearest binary32 for this finite set using Decimal.exp error bounds."""
    result = []
    with localcontext() as ctx:
        ctx.prec = 70
        for i in range(-128, 128):
            e = ctx.exp(-Decimal(i) / 16)
            x = np.float32(float(e))
            # Decimal.exp rounds to nearest. In this range the absolute
            # uncertainty is below 1e-65. Check both half-way boundaries.
            step = Decimal("1e-64")
            center = Decimal.from_float(float(x))
            lo = Decimal.from_float(float(np.nextafter(x, np.float32(0))))
            hi = Decimal.from_float(float(np.nextafter(x, np.float32("inf"))))
            need(
                (lo + center) / 2 < e - step and e + step < (hi + center) / 2,
                "ambiguous rounding",
            )
            result.append(x)
    return np.array(result, dtype="<f4")


def delta(x, y):
    need(
        x.shape == y.shape
        and x.dtype == y.dtype == np.dtype("<f4")
        and x.size > 0
        and x.size % 32 == 0,
        "invalid activation",
    )
    a, b = (z.reshape(-1, 32) for z in (x, y))
    aq, am, _ = ds.quantize(a)
    bq, bm, _ = ds.quantize(b)
    fields = am.view("<u2") != bm.view("<u2")
    codes = aq != bq
    changes = a.view("<u4") != b.view("<u4")
    affected = np.any(fields, axis=1) | np.any(codes, axis=1)
    need(not np.any(affected & ~np.any(changes, axis=1)), "unexplained DS4 drift")
    return {
        "activations": int(changes.sum()),
        "input_groups": int(changes.any(axis=1).sum()),
        "ds4_groups": int(affected.sum()),
        "q8": int(codes.sum()),
        "scale": int(fields[:, 0].sum()),
        "sum": int(fields[:, 1].sum()),
    }


def digest(*values):
    return sha256(np.stack(values, axis=-1).astype("<f4").tobytes()).digest()


def expected(ids, bits, salt, table, ideal):
    need(
        bits in (4, 5)
        and type(ids) is bytes
        and 0 < len(ids) <= 880
        and len(ids) % 8 == 0,
        "foreign destinations",
    )
    width = 512 if bits == 4 else 2048
    pos = np.arange(len(ids) * width, dtype="<i4").reshape(-1, width)
    d, row = np.divmod(pos, width)
    value = np.float32(1) + (pos.astype("<f4") + np.float32(0.5)) * np.float32(2**-21)
    x = np.where((row + d) % 2 == 0, value, -value)
    if bits == 5:
        zero = np.zeros_like(x)
        bad = x[:, np.arange(width) ^ 8]
        return digest(x, zero, x), digest(bad, zero, bad), {}
    e = np.frombuffer(ids, "u1").astype("<i4")[:, None]
    index = (13 * row + e + 17 * d + salt) % 256
    gate = (index - 128).astype("<f4") / np.float32(16)

    def apply(t):
        result = x * (gate / (np.float32(1) + t[index]))
        need(
            result.dtype == np.dtype("<f4") and np.isfinite(result).all(),
            "nonfinite GLU",
        )
        return result

    y = apply(table)
    exact = apply(ideal)
    shifted = apply(np.nextafter(ideal, np.float32("inf")))
    effects = {"host_vs_ideal": delta(exact, y), "plus_one_ulp": delta(exact, shifted)}
    return digest(gate, x, y), digest(x, gate, y), effects


def check_record(block, i, bits, order, n, ref, fault):
    need(
        type(block) is bytes and len(block) == 160 and ref != fault,
        "unverifiable controls",
    )
    width = 512 if bits == 4 else 2048
    need(
        unpack_from("<8i", block)
        == (i, bits, order, n, width, 0, n * width, 0 if bits == 4 else n * width),
        "wrong dispatch or counts",
    )
    need(block[32:64] == block[64:96] == block[96:128] == ref, "inconsistent writer")
    need(block[128:] == fault, "unverified fault")


def audit(raw, image, ranks, proof, rows):
    need(
        type(raw) is bytes
        and len(raw) == EXTENT
        and raw[:8] == b"J8v243.\n"
        and raw[-8:] == b"DONE243\n",
        "response framing",
    )
    table = np.frombuffer(raw, "<f4", 256, 8)
    ideal = ideal_table()
    need(
        np.all(np.isfinite(table))
        and np.all(table > 0)
        and np.all(np.diff(table) < 0)
        and table[128] == 1,
        "invalid exp table",
    )
    errors = table.view("<u4") != ideal.view("<u4")
    groups = {}
    offset = 1032
    for i, ((tag, ids), row) in enumerate(
        zip(plan.cases(image, ranks, proof), rows, strict=True)
    ):
        _, packet = plan.plan.mapping(ids)
        jobs = plan.plan.group(packet[1])
        need(
            row
            == {
                "tag": list(tag),
                "routes": len(ids),
                **plan.plan.certify(ids, packet, jobs),
            },
            "unverified routing",
        )
        info = groups.setdefault(
            tag[0],
            {
                "cases": 0,
                "routes": 0,
                "pairs": 0,
                "glu": 0,
                "down": 0,
                "host_vs_ideal": {},
                "plus_one_ulp": {},
            },
        )
        info["cases"] += 1
        info["routes"] += len(ids)
        info["pairs"] += row["pairs"]
        for bits in (4, 5):
            ref, fault, effects = expected(ids, bits, plan.salt(image), table, ideal)
            for effect, values in effects.items():
                target = info[effect]
                for k, v in values.items():
                    target[k] = target.get(k, 0) + v
            for order in range(2):
                check_record(
                    raw[offset : offset + 160], i, bits, order, len(ids), ref, fault
                )
                offset += 160
            info["glu" if bits == 4 else "down"] += len(ids) * (
                512 if bits == 4 else 2048
            )
    need(offset == len(raw) - 8 and len(groups) == 4, "incomplete response")
    return {
        "groups": groups,
        "exp_differences": (np.flatnonzero(errors) - 128).tolist(),
        "exp_max_ulp": int(
            np.abs(table.view("<u4").astype("i8") - ideal.view("<u4")).max()
        ),
    }


def diagnosis(rows, checked):
    groups = checked["groups"]
    main = sum(g["glu"] for g in groups.values())
    down = sum(g["down"] for g in groups.values())
    need(
        sum(g["cases"] for g in groups.values()) == len(rows) == plan.NCASES
        and main > 0
        and down == 4 * main,
        "wrong coverage",
    )
    return {
        "cases": len(rows),
        **checked,
        "positions": main + down,
        "comparisons": 2 * (main + down),
        "hidden_input_swaps": main,
        "down_faults": down,
        "training_labels": 0,
        "qualifies": False,
        "model_answers": None,
        "device_time": None,
        "continuous_graph": False,
    }
