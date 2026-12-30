"""Post-hoc witnesses at rounding boundaries. Never estimate a GPU rate from these."""

import numpy as np

from . import dream_glu244 as trial
from .dream_match import need


def response(gate, up, table):
    need(
        gate.shape == up.shape
        and gate.dtype == up.dtype == np.dtype("<f4")
        and gate.ndim == 2
        and gate.shape[1] == 32
        and gate.size
        and np.all(np.isfinite(gate))
        and np.all(np.isfinite(up))
        and np.all((gate >= -8) & (gate < 8))
        and np.all(16 * gate == np.trunc(16 * gate)),
        "finite grid",
    )
    index = (gate * 16 + 128).astype("<i4")
    x = up * (gate / (np.float32(1) + table[index]))
    q, ds, _ = trial.ds.quantize(x)
    return x, q, ds.view("<u2")


def witness(kind, gate, up, t):
    y, q, meta = response(gate, up, t)
    z, r, other = response(gate, up, np.nextafter(t, np.float32("inf")))
    code = (q != r).any(axis=1)
    scale, summed = (meta != other).T
    # Prefer isolated scale/sum changes. A code change may also change the sum.
    target = {
        "q8": code,
        "scale": scale & ~summed & ~code,
        "sum": summed & ~scale & ~code,
    }[kind]
    if not target.any():
        return None
    i = int(np.flatnonzero(target)[0])

    def bits(v):
        return v[i, :2].view("<u4").tolist()

    need(all(np.all(v[i, 2:] == 0) for v in (gate, up, y, z, q, r)), "nonzero tail")
    return {
        "index": i,
        "gate": bits(gate),
        "up": bits(up),
        "before": bits(y),
        "after": bits(z),
        "q8": [q[i, :2].tolist(), r[i, :2].tolist()],
        "scale_sum_bits": [meta[i].tolist(), other[i].tolist()],
        "changed": trial.delta(y[i], z[i]),
    }


def boundaries():
    t = trial.ideal_table()
    g = np.zeros((1, 32), "<f4")
    u = np.zeros_like(g)
    g[0, :2] = [1.5, 1.0]
    u[0, :2] = np.array([1, 0.5], "<f4") / (g[0, :2] / (np.float32(1) + t[[152, 144]]))
    results = {"q8": witness("q8", g, u, t)}
    # All consecutive binary16 midpoints in [1,2). On a one-peak group
    # d is approximately peak/127 and the unrounded sum is d*127.
    mid = np.float32(1) + (np.arange(1024, dtype="<f4") + np.float32(0.5)) / np.float32(
        1024
    )
    for name, mult in (("scale", 127), ("sum", 1)):
        gate = np.zeros((len(mid), 32), "<f4")
        gate[:, 0] = 1
        up = np.zeros_like(gate)
        up[:, 0] = (np.float32(mult) * mid) / (np.float32(1) / (np.float32(1) + t[144]))
        results[name] = witness(name, gate, up, t)
    return results


def downstream(image, cases):
    """One nonzero K32 group, held Q5 panel. Replace each changed field separately."""
    from . import dream_full238 as inputs
    from . import dream_full240 as oracle

    weights, scales, mins, _, _ = oracle.unpack(5, inputs.bank(image, 5))
    q = weights[:, :, 0, :2].astype("<i4")
    a = scales[:, :, 0].astype("<f2").astype("<f4")
    m = mins[:, :, 0].astype("<f2").astype("<f4")

    def apply(code, d, sy):
        dot = (q @ np.array(code, dtype="<i4")).astype("<f4")
        # d*a and m*sy are exact here. The first addend starts at +0,
        # so fusing the dot multiply-add cannot change rounding.
        return (a * d) * dot + m * sy

    def changes(before, after):
        # Exclude sign-only differences at zero from arithmetic counts.
        diff = after.astype("<f8") - before
        return {
            "changed": int(np.count_nonzero(diff)),
            "bits": int(np.count_nonzero(before.view("<u4") != after.view("<u4"))),
            "maximum_hex": float(np.abs(diff).max()).hex(),
        }

    result = {}
    for name, w in cases.items():
        need(w is not None, "missing sensitivity witness")
        q0, q1 = w["q8"]
        (d0, s0), (d1, s1) = (
            np.array(w["scale_sum_bits"], "<u2").view("<f2").astype("<f4")
        )
        before = apply(q0, d0, s0)
        after = apply(q1, d1, s1)
        effects = {"combined": changes(before, after)}
        if q0 != q1:
            effects["codes_only"] = changes(before, apply(q1, d0, s0))
        if d0 != d1:
            effects["scale_only"] = changes(before, apply(q0, d1, s0))
        if s0 != s1:
            effects["sum_only"] = changes(before, apply(q0, d0, s1))
        result[name] = effects
    return {"panel_image": image, "rows": int(a.size), "sensitivity": result}
