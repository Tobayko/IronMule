"""Follow the active SwiGLU route from each accumulator to its store.

Only the selected branch is decoded here. The dataflow is structural.
The approximate exponential, reciprocal, denormal handling, timing and
order of real GPU execution cannot be established by this check.
"""

from ironmule._experience_store import encode, sha

from . import dream_pipeline447_fold as upper
from . import dream_pipeline447_stores as stores
from .dream_match import need

data = upper.data
dynamic = data.dynamic
activity = dynamic.audit
si = data.si
ACT = ("Scalar", "Scale", "Exp", "Denominator", "Reciprocal", "Scale", "Scale", "Store")
ACTIONS = frozenset(ACT)
NEG_LOG2E = 0xBFB8AA3B
ONE = 0x3F800000


def rows(p, trace):
    raw = activity.inflate(trace, activity.extent(p))
    return list(activity.TRACE.iter_unpack(raw[activity.ptx.REPORT.size + 4 :]))


def expected(live, group):
    offset = 8 * (group // 2) + group % 2
    count = sum(n > offset for n in live)
    lanes = sum(n > j for n in live for j in range(offset, offset + 8, 2)) * 64
    return count, lanes, 8 * count


def check_trace(p, traces, active, width):
    need(len(traces) == len(active) == 5, "incomplete store audit")
    pivot = p.leave + 2
    patterns = []
    for seen, live in zip(traces, active, strict=True):
        need(
            len(seen) == len(p.entries) and all(0 <= n <= width for n in live),
            "unknown exit",
        )
        sites = [i for i in range(pivot, len(seen)) if seen[i][1]]
        patterns.append(sites)
        pos = [i for i in sites if p.entries[i] in ACTIONS]
        need(
            [p.entries[i] for i in pos] == list(ACT) * (width // 4),
            "unexpected activation route",
        )
        for j, i in enumerate(pos):
            need(seen[i] == expected(live, j // 8), "unexpected store lanes")
    need(all(s == patterns[0] for s in patterns), "different activation branch")
    return patterns[0]


def check_exit(p, body, view, registers, sites):
    """Fixed order, masks, constants, register continuity and ID selection."""
    need(
        len(registers) == view.path.local.width // 2
        and len(set(registers)) == len(registers),
        "wrong registers",
    )
    pending = set(registers)
    live = {}
    chains = []
    slot = 0
    out = []

    def match(reg, expected):
        if type(expected) is str:
            need(reg in live and live[reg] == expected, "lost activation")
        elif type(expected) is tuple:
            need(
                reg >= si.REGISTERS
                and reg - si.REGISTERS < len(p.constants)
                and p.constants[reg - si.REGISTERS] == expected[0],
                "activation factor",
            )
        else:
            need(reg == expected and reg in pending, "wrong channel")
            pending.remove(reg)

    for i in sites:
        op = p.entries[i]
        t = dynamic.operands(p, i)
        role = None
        if op in ACTIONS:
            need(op == ACT[slot] and p.row(i)[1] == si.TRUE, "unexpected operation")
            j = len(out)
            index = 4 * (j // 2) + j % 2
            gate = registers[index + 2]
            up = registers[index]
            chains.append(i)
            if slot == 0:
                need(not live, "leftover state")
                first = 8 * (j // 2) + j % 2
                addr = view.address(body[i][2][1], len(view.code))
                need(
                    addr == tuple(4 * (2 * (lane % 4) + first) for lane in data.T),
                    "ID stripe",
                )
            elif slot == 1:
                need(t[1] == gate and gate in pending, "wrong exponent argument")
                match(t[2], (NEG_LOG2E,))
                role = "argument"
            elif slot == 2:
                match(t[1], "argument")
                role = "exp"
            elif slot == 3:
                match(t[1], "exp")
                match(t[2], (ONE,))
                role = "denominator"
            elif slot == 4:
                match(t[1], "denominator")
                role = "reciprocal"
            elif slot == 5:
                match(t[1], gate)
                match(t[2], "reciprocal")
                role = "activated"
            elif slot == 6:
                match(t[1], up)
                match(t[2], "activated")
                role = "result"
            else:
                match(t[1], "result")
                need(p.row(i)[-2:] == (0, 0), "shifted store")
                out.append({"sites": chains, "up": up, "gate": gate, "store": t[1]})
                chains = []
                live = {}
            slot = (slot + 1) % 8
        regs = dynamic.written(p, i)
        for reg in regs:
            need(reg not in pending, "overwritten accumulator")
            if reg in live:
                del live[reg]
        if role:
            need(len(regs) == 1, "invalid activation writer")
            live[regs[0]] = role
        view.append(i, p, body)
    need(
        not live and not pending and not slot and len(out) * 2 == len(registers),
        "unpaired accumulator",
    )
    return out


def prove(arm, p, body, traces, columns):
    path = activity.gen.path(arm)
    width = path.local.width
    covers = [columns[i : i + 24] * 8 for i in range(0, 96, 24)]
    covers.append([entry[1] for entry in activity.descriptors(width)])
    sites = check_trace(p, traces, covers, width)
    view = data.View(body, p, path)
    results = []
    reads = []
    for k in range(8):
        obligations = view.obligations(k, arm)
        results.append(upper.Fold(view, p, k, obligations).finish())
        reads.append(obligations[3])
    need(all(x == results[0] for x in results), "inconsistent recurrence")
    exits = check_exit(p, body, view, results[0]["registers"], sites)
    return {
        "steps": 8,
        "operands": results[0],
        "outputs": exits,
        "store_dependencies": stores.audit(p, view, exits),
        "exit_path": sha(encode(sites)),
        "accumulator_rounds": width * 64,
        "address_dependencies": len(view.live),
        "approximate_device_math": False,
    }, reads
