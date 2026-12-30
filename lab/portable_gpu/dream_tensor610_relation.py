"""Independent coordinate oracle for the selected SM86 accumulator.

All offsets are in 32-bit words. The four physical rows supplied by a
single lane group belong to two neighboring B columns and two X banks.
The first 8 rows of a warp are up, the next 8 gate.
"""

from ironmule import expert_column_order as search
from ironmule._experience_store import encode, sha

from .dream_match import need


def prove(order, *, edit=None):
    need(
        type(order) is search.ColumnOrder and order.validate(), "unsolved column order"
    )
    packets = [order.packet(i) for i in range(32)]
    if edit is not None:
        i, x = edit
        need(
            type(i) is type(x) is int and i in range(32) and x in range(32),
            "bad counterexample",
        )
        packets[i], packets[x] = packets[x], packets[i]
    need(sorted(packets) == list(range(32)), "packet loss")
    flags = []
    for p in range(4):
        # Four 8x8 matrices: two consecutive 16B transactions for each
        # of two reductions. Each group presents all eight row pointers.
        addresses = [
            288 * (p // 2) + 4 + 16 * (p % 2) + 36 * (v // 4) + 4 * (v % 4)
            for v in packets
        ]
        for t in range(4):
            group = addresses[t * 8 : t * 8 + 8]
            banks = [(addr + b) % 32 for addr in group for b in range(4)]
            need(sorted(banks) == list(range(32)), "matrix bank collision")
        for c in range(8):
            real = c // 2 + (4 if c % 2 != order.parity else 0)
            for hi in range(2):
                g = 2 * p + hi
                old = 288 * (g // 4) + 36 * real + 4 + 8 * (g % 4)
                row = addresses[c + 16 * hi]
                need(
                    row == old
                    and addresses[c + 16 * hi + 8] == old + 4
                    and 0 <= old <= 568,
                    "wrong reduction packet",
                )
                flags.append([p, hi, c, real, row])
    outputs = []
    for width in range(1, 5):
        used = set()
        for warp in range(8):
            for lane in range(32):
                for plane in range(2):
                    j, i, r = order.output(warp, lane, plane)
                    k = 2 * (lane % 4) + (r & 1)
                    # Column of the register must be the same as the
                    # metadata and output index. Verify all warp lanes.
                    need(
                        r // 2 == plane
                        and k // 2 == j == packets[k] // 4
                        and i == 8 * warp + lane // 4
                        and j == lane % 4,
                        "wrong result register",
                    )
                    if j >= width:
                        continue
                    cell = (j, i, plane)
                    need(cell not in used, "duplicate output")
                    used.add(cell)
                    outputs.append([width, warp, lane, r, j, i, plane])
        need(
            used
            == {(j, i, s) for j in range(width) for i in range(64) for s in (0, 1)},
            "lost gate or up value",
        )
    return {
        "parity": order.parity,
        "table": list(order.table()),
        "packets": packets,
        "network": [[list(x) for x in order.network()[0]], order.network()[1]],
        "operand": sha(encode(flags)),
        "mapping": sha(encode(outputs)),
        "slots": len(outputs),
        "admitted_widths": [],
        "dispatch_widths": [1, 2],
        "device": False,
        "service": False,
    }
