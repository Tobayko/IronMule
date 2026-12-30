"""Classify every active producer and consumer of shared panel words.

Analyze the live right copy prefix separately. It is not a full CTA
producer. Require a dominating comparison on the exact thread index for
each conditional dependency. The bank partition is the V416 model and
does not measure hardware transactions, conflicts, overlap or elapsed time.
"""

from collections import Counter

from ironmule import tile_flow
from ironmule._experience_store import encode, sha

from . import dream_pipeline447_stores as stores
from .dream_match import need

data = stores.data
mem = data.mem
si = data.si


class Prefix(data.View):
    """Use a restricted path only for threads [0,144) of right issues."""

    def __init__(self, body, p, path):
        super().__init__(body, p, path)
        self.control = stores.Stores(p, self)
        self.original = self.code
        self.code = [("", op, t) for _, op, t in self.original]
        self.split = self.divergent.copy()
        self.divergent.clear()
        self.guards = set()
        jumps = [i for i in range(p.begin) if p.entries[i] == "Jump"]
        if jumps:
            need(len(jumps) == 1 and self.split, "different shared prefix")
            head = jumps[0]
            pred, op, _ = self.original[head]
            need(pred.startswith("@P") and op == "BRA", "wrong prefix branch")
            self.guard(head, pred[1:])

    def guard(self, i, name):
        need(
            len(name) == 2 and name[0] == "P" and name[1] in "0123456",
            "prefix predicate",
        )
        at = self.control.defining(si.TRUE - 7 + int(name[1]), i)
        pred, op, t = self.original[at]
        need(
            not pred
            and t[:2] == [name, "PT"]
            and t[-1] == "PT"
            and (op, t[3]) in {("ISETP.GE.AND", "0x90"), ("ISETP.GT.AND", "0x8f")}
            and self.integer(t[2], at) == data.T,
            "not the expected live prefix",
        )
        self.guards.add(self.static[at])

    def verify_guards(self, targets):
        checked = set()
        pending = set(targets) | self.live
        while pending:
            i = pending.pop()
            checked.add(i)
            pred = self.original[i][0]
            if pred:
                need(pred.startswith("@!P"), "conditional dependency")
                self.guard(i, pred[2:])
            elif i in targets:
                need(i in self.split, "missing right mask")
            pending.update(self.live - checked)
        return sorted(self.guards)


def copies(path, step):
    c = path.local
    slot = step % c.slots
    out = {}
    for i in range(4):
        out[tuple(4 * c.address(slot, 32 * i + t // 8, t % 8) for t in data.T)] = (
            "write_Q"
        )
    for panel in range(c.width // 8):
        out[
            tuple(
                4 * (c.start(slot) + o)
                for stripe, _, o, _, _, _ in tile_flow.right_copies(c.width, c.width)
                if stripe == panel
            )
        ] = "write_Y"
    need(len(out) == 4 + c.width // 8, "coincident writes")
    return out


def pressure(path, p, code, readers):
    core = data.View(code, p, path)
    prefix = Prefix(code, p, path)
    need(core.static == prefix.static, "control mismatch")
    used = []
    wave = []
    signatures = []
    copies_y = set()
    for k in range(8):
        write = copies(path, k)
        view_labels = core.labels[k % path.local.slots]
        seg = {}
        events = []

        def record(name, pc, base, n, *, table=seg, log=events):
            data = mem.transactions(base, n)
            row = table.setdefault(name, Counter())
            row["peak"] = max(row["peak"], data.pop("peak"))
            row.update(data)
            log.append((pc, name, n, base))

        start = used[-1] + 1 if used else 0
        for i in range(start, len(core.code)):
            pc = core.static[i]
            name = p.entries[pc]
            if name == "Commit":
                used.append(i)
                break
            if name not in ("Copy", "Fill"):
                continue
            pred, _, t = core.code[i]
            if name == "Copy":
                need(not pred and i not in prefix.split, "partial left copy")
                base = core.address(t[0], i)
            else:
                base = prefix.address(t[0], i)[:144]
                copies_y.add(i)
            need(base in write, "incorrect shared destination")
            role = write.pop(base)
            need((role == "write_Q") == (name == "Copy"), "swapped producer")
            record(role, pc, base, 4)
        need(len(used) == k + 1 and not write, "missing commit")
        for pc, base, n in readers[k]:
            label = view_labels[base]
            role = "read_H" if label[0] == "ds" else "read_" + label[0]
            need(len(base) == 256 and n in (1, 4), "illegal request")
            record(role, pc, base, n)
        wave.append({name: dict(stats) for name, stats in seg.items()})
        signatures.append(sha(encode([[i, s, n, list(v)] for i, s, n, v in events])))
    need(
        all(row == wave[0] for row in wave) and len(used) == 8,
        "changing bank distribution",
    )
    scope = prefix.verify_guards(copies_y)
    return {
        "per_k": wave[0],
        "signatures": signatures,
        "prefix_controls": scope,
        "right_issuers": 144,
        "extra_rounds": sum(row["extra_bank_rounds"] for row in wave[0].values()),
        "waves": sum(row["waves"] for row in wave[0].values()),
        "transactions_on_gpu": None,
    }
