"""Cross-check the J16 arithmetic and controlled windows, without timings."""

from ironmule._experience_store import encode, sha

from . import dream_fragments476_operands as data
from . import dream_slots465_pipeline as pipeline
from .dream_match import need

fold = pipeline.fold
m = data.m
before = pipeline.before
retirement = pipeline.retirement
stages = pipeline.stages


class Prefix(before.Prefix, data.Sequence):
    """Use V448 dominance checks on both right-hand panel stores."""

    def __init__(self, body, p, path):
        super().__init__(body, p, path)
        for i in self.branch_sites:
            pred, op, _ = self.original[i]
            need(
                pred.startswith("@P") and op == "BRA" and i + 1 in self.split,
                "wrong lane guard",
            )
            self.guard(i, pred[1:])


class Arithmetic(fold.Trace):
    def finish(self):
        for i in range(self.v.regions[0][0], self.v.last):
            self.visit(i)
        need(
            len(self.starts) == 8
            and sorted(self.issue)
            == [(g, stripe) for g in range(64) for stripe in (0, 1)]
            and self.count[m.MMA] == 128
            and self.count[m.FUSED] == 8 * 128
            and self.count[m.CAST] == self.count[m.SCALE] == 4 * 128,
            "incomplete arithmetic",
        )
        histories = {}
        for reg in self.starts:
            role = self.slots[reg]
            need(role[:2] == ("trace", reg), "crossed physical carry")
            histories[role[2]] = reg
        sequence = [
            tuple((g, coord, term) for g in range(64) for term in ("weight", "offset"))
            for coord in (0, 1, 2, 3, 8, 9, 10, 11)
        ]
        need(sorted(histories) == sequence, "crossed group or changed addition order")
        ends = [histories[history] for history in sequence]
        channels = self.source.finish()
        return {
            "registers": ends,
            "trace": sha(encode(sequence)),
            "matrix_order": [list(i) for i in self.issue],
            "matrix_total": len(self.issue),
            "broadcasts": sha(encode(channels)),
            "shifted_groups": len(channels),
            "zero_sites": [self.v.static[self.starts[x]] for x in ends],
            "fmas_each_lane": len(self.fma_locations),
            "order_per_site": sha(encode(self.accumulations)),
            "roots": len(ends),
        }


def pressure(view, p, body, readers):
    prefix = Prefix(body, p, view.path)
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
        len(waves) == 8
        and len(gated) == 16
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
    frames.append([row[1] for row in retirement.activity.descriptors(16)])
    return retirement.check_trace(p, traces, frames, 16)


def prove(path, p, body, traces, columns, trace):
    sites = exits(p, traces, columns)
    v = data.Sequence(body, p, path)
    terms = v.operands()
    if trace is not None:
        v.cross_check(terms, trace)
    run = Arithmetic(v, p, terms)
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
