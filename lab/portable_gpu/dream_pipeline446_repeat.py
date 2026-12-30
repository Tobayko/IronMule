"""Diagnose unpredicted shared requests without turning a failed gate green."""

from . import dream_pipeline446_activity as audit
from .dream_match import need

si = audit.si
RELOAD = ("j8p2", "j8x2")
FAULT = "unverified CPU experiment (SM86 counter payload_words)"
PLAN = "1f71c5b9cf31ce66f2ab1d217696c98898d1eefc073e4854b89eb5e442488787"
NO_WRITE = {
    "Exit",
    "Jump",
    "Escape",
    "Mark",
    "Join",
    "Halt",
    "Null",
    "Map",
    "Store",
    "Copy",
    "Fill",
    "Commit",
    "Wait",
    "Fence",
}
WIDTH = {
    "Set": 2,
    "Clear": 2,
    "Wide": 2,
    "WideU": 2,
    "Matrix": 4,
    "Header": 4,
    "Shared4": 4,
    "Dot": 4,
}


def operands(program, i):
    v = program.row(i)
    return v[4 : 4 + v[2]]


def written(p, i):
    op = p.entries[i]
    if op in NO_WRITE:
        return ()
    regs = operands(p, i)
    return range(regs[0], regs[0] + WIDTH.get(op, 1))


def link(p, start, end, reg):
    need(
        0 <= start < end < len(p.entries)
        and reg in written(p, start)
        and all(reg not in written(p, i) for i in range(start + 1, end)),
        "register replaced",
    )


def prove(program, arm):
    """Prove the two addresses coincide and both reloaded halves are live."""
    need(arm in RELOAD, "unexpected arm")
    p = program
    offset = 8 if arm == "j8x2" else 0
    count = 0

    def instruction(index, op):
        nonlocal count
        index += offset
        need(
            p.entries[index] == op and p.row(index)[1] == si.TRUE,
            "different reaching definition",
        )
        count += 1
        return operands(p, index)

    def literal(reg):
        need(si.REGISTERS <= reg < si.REGISTERS + len(p.constants), "missing literal")
        return p.constants[reg - si.REGISTERS]

    base, factor, constant, zero = instruction(147, "Product")
    need(
        base == 93
        and zero == si.ZERO
        and factor == 93
        and literal(constant) == si.ir.gen.path(arm).local.span,
        "phase",
    )
    tmp, source, bias, zero = instruction(149, "Add")
    need(
        tmp == 19 and source == base and literal(bias) == 8 and zero == si.ZERO,
        "offset",
    )
    dest, lane, scale, c = instruction(190, "Product")
    out, lane2, scale2, d = instruction(263, "Product")
    need(
        dest == tmp == c
        and d == base
        and out == 78
        and lane == lane2
        and literal(scale) == literal(scale2) == 72,
        "scale base",
    )
    site = 126 if offset else 125
    lane_reg, tid, mask, zero = instruction(site - offset, "Lop")
    need(
        lane_reg == lane
        and tid == 0
        and literal(mask) == 3
        and zero == si.ZERO
        and p.row(site)[-2] == 0xC0,
        "lane selector",
    )
    link(p, site, p.leave, lane)
    for start, end, reg in (
        (147, 149, base),
        (147, 263, base),
        (149, 190, tmp),
    ):
        link(p, start + offset, end + offset, reg)
    need(
        not any(
            name in ("Copy", "Fill", "Commit", "Map", "Fence")
            for name in p.entries[263 + offset : 453 + offset]
        ),
        "memory interference",
    )
    pairs = []
    for vector, scalar, lo, hi in ((331, 447, 495, 515), (425, 452, 504, 519)):
        _, vector_base = instruction(vector, "Shared4")
        reg, scalar_base = instruction(scalar, "Scalar")
        need(vector_base == out and scalar_base == tmp, "foreign base")
        link(p, 263 + offset, vector + offset, out)
        link(p, 190 + offset, scalar + offset, tmp)
        v, vs = p.row(vector + offset)[-2:]
        s, ss = p.row(scalar + offset)[-2:]
        need(
            vs == ss == 4 and v + 12 == s + 4 * literal(bias),
            "not the last vector element",
        )
        uses = []
        for half, index in enumerate((lo, hi)):
            value, r = instruction(index, "Extract")
            need(reg == r and p.row(index + offset)[-2] == half, "wrong widening")
            link(p, scalar + offset, index + offset, r)
            clients = []
            for j in range(index + offset + 1, p.leave):
                if (
                    p.entries[j] == ("Fused" if half else "Scale")
                    and value in operands(p, j)[1:3]
                ):
                    need(p.row(j)[1] == si.TRUE, "conditional term")
                    clients.append(j)
                if value in written(p, j):
                    break
            need(len(clients) == 2, "unused operand half")
            uses.append([index + offset, clients])
        pairs.append(
            {
                "first": vector + offset,
                "again": scalar + offset,
                "byte_delta": 12,
                "consumers": uses,
            }
        )
    return {
        "pairs": pairs,
        "sites": count,
        "words_per_group": 512,
        "words_per_cta": 4096,
        "effect": "logical_shared_requests",
        "physical_bytes_proven": False,
        "elapsed_effect": None,
    }


def diagnose(report, arm, program, expected):
    try:
        evidence = audit.activity(report, arm, program, expected)
    except ValueError as exc:
        need(
            str(exc) == FAULT and arm in RELOAD,
            "different or unexplained prediction failure",
        )
        failure = str(exc)
    else:
        need(arm not in RELOAD, "reload forecast disproved")
        return {
            "strict_counts": True,
            "failure": None,
            "diagnostic": evidence,
            "reload": None,
            "deploy": False,
        }
    proof = prove(program, arm)
    more = expected["groups"] * proof["words_per_group"]
    observed = audit.activity(
        report,
        arm,
        program,
        expected | {"payload_words": expected["payload_words"] + more},
    )
    return {
        "strict_counts": False,
        "failure": failure,
        "diagnostic": observed,
        "reload": proof
        | {"original_words": expected["payload_words"], "excess_words": more},
        "deploy": False,
    }
