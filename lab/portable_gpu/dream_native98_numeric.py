"""One untimed numerical firewall on the two training shapes, including EOS."""

import argparse
from pathlib import Path
from ironmule._experience_store import encode, sha
from . import dream_native98_pair as pair

plan, need = pair.plan, pair.need
p = plan.p
SERIAL = "034ed1a5ea883aac8916fec6f76dfb975c2cad51c282346f7d41142a9a6cf53c"


def bind(db, folder, *, restore=False):
    blobs = {
        k: plan.proof.pinned(folder, k, pin)
        for k, pin in (("serial.json", SERIAL), ("protocol.md", plan.PIN))
    }
    d = plan.proof.training_history._json(blobs["serial.json"])
    plan.verify(d)
    fixed = plan.mandate()
    need(restore or p.plan.record(db, "native98_serial_claim"), "not enrolled")
    rid = p.plan.save(db, "native98_serial_claim", fixed["scope"], fixed, plan.deps(db))
    scope = p.scope("native98_numeric", "native98_pair", "native98_plan")
    claim = {
        "scope": scope,
        "serial": SERIAL,
        "plan": sha(encode(fixed)),
        **p.plan.DENY,
    }
    return d, rid, claim, blobs


def rows_for(d, keys):
    return [
        [t, j, slot, j + 1 == len(d["ids"][key])]
        for slot, key in enumerate(keys)
        for j, t in enumerate(d["ids"][key])
    ]


def decode(e, b, rows, mode, steps):
    e._clear()

    def stock(r):
        out = pair.write(b, r)
        return e._decode_batch(b, out, evict=False)

    if mode in ("A", "X"):
        picks = stock(rows)
    else:
        picks, _ = pair.run(e, e._decode_batch, b, rows, mode)
    values = []
    n = len(rows) // 2
    for j in range(steps):
        if j:
            picks = stock([[t, n + j - 1, s, True] for s, t in enumerate(picks)])
        for slot, i in enumerate((n - 1, 2 * n - 1) if j == 0 else (0, 1)):
            if j == 0 and mode in ("B", "C"):
                i = (slot + 1) * (n - pair.layout(rows)[0]) - 1
            ptr = e.L.llama_get_logits_ith(e.ctx, i)
            need(bool(ptr), "missing full logits")
            z = e.np.ctypeslib.as_array(ptr, shape=(e.n_vocab,)).copy()
            need(
                e.np.isfinite(z).all() and int(z.argmax()) == picks[slot],
                "invalid logits",
            )
            values.append(z)
    return values


def run(model, store, folder):
    with p.locked(store) as db:
        d, rid, fixed, blobs = bind(db, folder)
        need(plan.base.ref.environment(model) == d["cpu"], "foreign CPU")
        p.claim(db, "native98_numeric_claim", fixed["scope"], fixed, [rid])
    results = []
    with plan.base.ref.backend(model) as (bridge, _):
        e = bridge._engine
        with pair.scratch(e) as b:
            for a, c in ((1, 2), (0, 3)):
                keys = [plan.tasks(0)[i].key for i in (a, c)]
                rows = rows_for(d, keys)
                steps = len(d["reference"][keys[0]][2])
                paths = {m: decode(e, b, rows, m, steps) for m in "ABCX"}
                for j, vs in enumerate(zip(*paths.values(), strict=True)):
                    t = d["reference"][keys[j % 2]][2][j // 2]
                    need(all(int(z.argmax()) == t for z in vs), "greedy drift")
                    pairs = []
                    for i, k in ((1, 0), (2, 0), (3, 0), (2, 1)):
                        delta = e.np.abs(vs[i].astype("float64") - vs[k])
                        pairs.append(
                            [
                                int(e.np.count_nonzero(delta)),
                                float(delta.max()),
                                float(delta.mean()),
                            ]
                        )
                    results.append(
                        [keys[j % 2], j // 2, t, [sha(z.tobytes()) for z in vs], pairs]
                    )
            e._clear()
    need(plan.base.ref.environment(model) == d["cpu"], "runtime drift")
    return {"scope": sha(encode(fixed)), "rows": results, **p.plan.DENY}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("model", "store", "folder"):
        cli.add_argument("--" + arg, type=Path, required=True)
    print(encode(run(**vars(cli.parse_args()))).decode())
