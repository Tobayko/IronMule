"""Generate and validate in-place packet rotations for a typed Q4_K layout."""

from . import expert_block_period as period
from ._experience_store import encode, sha

SCRATCH = period.PERIOD


def _check(rule):
    if not rule:
        raise ValueError("invalid period program")


def verify(layout, reverse, moves):
    """Symbolically execute the transport, including scratch liveness."""
    _check(type(layout) is period.Period and type(reverse) is bool)
    _check(type(moves) is tuple and 0 < len(moves) <= 2 * SCRATCH)
    solution = layout.destinations if reverse else layout.physical
    cells = [*range(SCRATCH), None]
    touched = set()
    spills = 0
    for step in moves:
        _check(
            type(step) is tuple
            and len(step) == 2
            and all(type(k) is int and 0 <= k <= SCRATCH for k in step)
        )
        dest, src = step
        _check(dest != src and cells[src] is not None)
        if dest == SCRATCH:
            _check(cells[SCRATCH] is None and cells[src] == src and src not in touched)
            spills += 1
        else:
            _check(
                dest not in touched
                and cells[dest] == dest
                and cells[src] == solution[dest]
            )
            _check(cells[dest] in cells[:dest] + cells[dest + 1 :])
            touched.add(dest)
        cells[dest] = cells[src]
        if src == SCRATCH:
            cells[src] = None
    _check(cells[SCRATCH] is None and tuple(cells[:-1]) == solution)
    _check(
        touched == {i for i, k in enumerate(solution) if k != i}
        and spills == len(layout.cycles(reverse))
    )
    return {
        "order": layout.fingerprint,
        "reverse": reverse,
        "scratch": 16,
        "packets": len(touched),
        "spills": spills,
        "read_write_bytes": 2 * 16 * len(touched),
        "moves": sha(encode(moves)),
    }


def compile_moves(layout, reverse):
    _check(
        type(layout) is period.Period and type(reverse) is bool and layout.allowed(0)
    )
    plan = []
    for cycle in layout.cycles(reverse):
        plan.append((SCRATCH, cycle[-1]))
        for pos in range(len(cycle) - 1, 0, -1):
            plan.append((cycle[pos], cycle[pos - 1]))
        plan.append((cycle[0], SCRATCH))
    packed = tuple(plan)
    return packed, verify(layout, reverse, packed)


def label(layout, reverse):
    _check(type(layout) is period.Period and type(reverse) is bool)
    return (
        "im_q4_cycle_" + layout.fingerprint[:16] + ("_restore" if reverse else "_place")
    )


def render(layout, reverse):
    moves, _ = compile_moves(layout, reverse)

    def address(i):
        return "tmp" if i == SCRATCH else f"data + base + {16 * i}u"

    lines = [
        f"static __attribute__((noinline)) void {label(layout, reverse)}(unsigned char *data) {{",
        "    alignas(16) unsigned char tmp[16];",
        f"    for(unsigned base=0; base<plane; base+={period.EXTENT}u) {{",
    ]
    for dest, src in moves:
        lines.append(f"        __builtin_memcpy({address(dest)}, {address(src)}, 16u);")
    return "\n".join([*lines, "    }", "}"])
