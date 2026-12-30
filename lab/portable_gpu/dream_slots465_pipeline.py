"""Compute the full eight-stage bank model from verified reaching definitions."""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_pipeline447_finish as retirement
from . import dream_pipeline448_memory as before
from . import dream_slots465_fold as fold
from .dream_match import need

data = fold.data


class Prefix(before.Prefix, data.Sequence):
    """Prove the stores on just the 144 lanes that issue the right panel."""

    def __init__(self, body, p, path, period):
        data.Sequence.__init__(self, body, p, path, period)
        self.control = before.stores.Stores(p, self)
        self.original = self.code
        self.code = [("", op, t) for _, op, t in self.original]
        self.split = self.divergent.copy()
        self.divergent.clear()
        self.guards = set()


def stages(view, prefix, step, first, consumed, guarded):
    destinations = before.copies(view.path, step)
    labels = view.labels[step % view.path.local.slots]
    usage = {}
    events = []

    def request(name, pc, base, width):
        data_row = data.mem.transactions(base, width)
        row = usage.setdefault(name, Counter())
        row["peak"] = max(row["peak"], data_row.pop("peak"))
        row.update(data_row)
        events.append((pc, name, width, base))

    until = view.commits[step]
    for i in range(first, until):
        name = view.stream[i]
        if name not in ("Copy", "Fill"):
            continue
        pred, _, t = view.code[i]
        if name == "Copy":
            need(not pred and i not in prefix.split, "partial Q4 copy")
            key = view.address(t[0], i)
        else:
            key = prefix.address(t[0], i)[:144]
            guarded.add(i)
        need(key in destinations, "shifted or reused address")
        role = destinations.pop(key)
        need((role == "write_Q") == (name == "Copy"), "swapped producers")
        request(role, view.static[i], key, 4)
    need(not destinations, "lost write")
    for pc, base, width in consumed:
        label = labels[base]
        name = "read_H" if label[0] == "ds" else "read_" + label[0]
        need(len(base) == 256 and width in (1, 4), "illegal request")
        request(name, pc, base, width)
    need(
        set(usage) == {"write_Q", "write_Y", "read_A", "read_B", "read_H"},
        "missing address group",
    )
    return {k: dict(stats) for k, stats in usage.items()}, sha(encode(events))


def pressure(view, p, body, readers):
    prefix = Prefix(body, p, view.path, len(view.waits) // len(view.regions))
    need(prefix.static == view.static, "unmatched active program")
    gated = set()
    waves = []
    digests = []
    for step, stream in enumerate(readers):
        a, b = stages(
            view, prefix, step, view.commits[step - 1] + 1 if step else 0, stream, gated
        )
        waves.append(a)
        digests.append(b)
    need(
        len(waves) == len(gated) == 8
        and all(
            item == waves[i % view.path.local.slots] for i, item in enumerate(waves)
        ),
        "unexplained period",
    )

    def count(field):
        return [sum(x[field] for x in row.values()) for row in waves]

    return {
        "by_slot": waves[: view.path.local.slots],
        "verified_prefix": prefix.verify_guards(gated),
        "signatures": digests,
        "wave_counts": count("waves"),
        "extra_rounds": count("extra_bank_rounds"),
        "right_issuers": 144,
        "transactions_on_gpu": None,
    }


def exits(p, traces, cols):
    frames = [cols[i : i + 24] * 8 for i in range(0, 96, 24)]
    frames.append([row[1] for row in retirement.activity.descriptors(8)])
    return retirement.check_trace(p, traces, frames, 8)


def prove(path, p, body, traces, columns, period):
    sites = exits(p, traces, columns)
    v = data.Sequence(body, p, path, period)
    terms = v.operands()
    run = fold.Trace(v, p, terms)
    ok = run.finish()
    cost = pressure(v, p, body, terms[3])
    windows = v.windows()
    final = retirement.check_exit(p, body, v, ok["registers"], sites)
    addresses = before.stores.audit(p, v, final)
    return {
        "steps": 8,
        "roots": ok,
        "exits": final,
        "exit_path": sha(encode(sites)),
        "output_dependencies": addresses,
        "address_dependencies": len(v.live),
        "repeat": [list(row) for row in terms[4]],
        "extra_words": len(terms[4]) * 256,
        "windows": windows,
        "traffic": cost,
        "device": False,
        "activation_checked": False,
    }
