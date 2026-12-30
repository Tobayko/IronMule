"""Replay the bounded SM86 descriptor decoder, not a latency simulator.

Inputs are vectors of independent CTAs, one scalar per warp-uniform
register. The initial address has a fixed dependency on blockIdx.x.
No thread ID can enter the prefix. All possible nonempty paths must
join at the checked single-versus-paired decision, trap, or fail.
"""

import re
from dataclasses import dataclass

import numpy as np

from . import dream_pairs485_prefix as root
from .dream_match import need

HEAD = [
    ("", "IMAD.MOV.U32", ["R1", "RZ", "RZ", "c[0x0][0x28]"]),
    ("", "S2R", ["R2", "SR_CTAID.X"]),
    ("", "IMAD.MOV.U32", ["R3", "RZ", "RZ", "0x10"]),
    ("", "ULDC.64", ["UR6", "c[0x0][0x118]"]),
    ("", "IMAD.WIDE.U32", ["R2", "R2", "R3", root.TABLE]),
]
LOAD = {"LDG.E.CONSTANT", "LDG.E.STRONG.SYS"}
TRAP = ("", "BPT.TRAP", ["0x1"])
REG = re.compile(r"R(?:0|[1-9][0-9]{0,2})")
BRANCH = re.compile(r"ISETP\.(NE|EQ|LT|GT|GE)(\.U32)?\.(AND|OR)")
UINT = np.dtype("<u4")
MASK = 0xFFFFFFFF


@dataclass(frozen=True)
class Program:
    operations: tuple
    expert: str
    decision: str
    legacy: int


def _expert(rows, start, stride):
    """Where the expert enters the row address in the selected branch."""
    uses = [
        (idx, args[1])
        for idx, (cond, op, args) in enumerate(rows[start : start + 48])
        if not cond and op == "IMAD" and len(args) == 4 and args[2] == stride
    ]
    need(len(uses) == 1, "unknown expert address")
    offset, source = uses[0]
    need(
        REG.fullmatch(source)
        and all(
            source not in args[:1]
            and not (len(args) > 1 and args[0].startswith("P") and args[1] == source)
            for _, _, args in rows[start : start + offset]
        ),
        "clobbered expert",
    )
    return source


def decode(rows):
    need(
        type(rows) is list and rows[:5] == HEAD and rows[8] == ("@!P0", "EXIT", [""]),
        "changed address",
    )
    matches = [
        i
        for i, (_, _, args) in enumerate(rows[:64])
        if any(x.startswith("SR_TID") for x in args)
    ]
    need(matches and 26 <= min(matches) <= 56, "unknown scope")
    stop = min(matches)
    cond, op, args = rows[stop - 2]
    need(
        not cond
        and op == "ISETP.NE.AND"
        and args[:2] == ["P0", "PT"]
        and args[3:] == ["RZ", "PT"]
        and REG.fullmatch(args[2]),
        "different selection",
    )
    tail = rows[stop - 1]
    need(tail[:2] == ("@!P0", "BRA") and len(tail[2]) == 1, "lost dispatch")
    fall = int(tail[2][0], 0)
    need(fall % 16 == 0 and 16 * stop < fall < 16 * len(rows), "wrong branch")
    expert = _expert(rows, stop, "0x200")
    need(expert == _expert(rows, fall // 16, "0x8"), "different expert")
    ops = []
    offsets = []
    legacy = -1
    for i, (pred, kind, operands) in enumerate(rows[:stop]):
        changed = list(operands)
        need(pred in ("", "@P0", "@!P0"), "unknown predicate")
        if kind in LOAD:
            m = root.MEMORY.fullmatch(operands[1])
            need(
                m and m[1] == "2" and len(operands) == 2 and not pred,
                "wrong table load",
            )
            offset = int(m[2] or "0", 0)
            need(
                offset in (0, 4, 8, 12) and (kind == "LDG.E.CONSTANT" or offset == 0),
                "invalid address",
            )
            if offset == 0:
                legacy = i
            offsets.append(offset)
            changed[1] = offset // 4
        if kind == "BRA":
            offset = int(operands[-1], 0)
            need(
                len(operands) in (1, 2)
                and offset % 16 == 0
                and i < offset // 16 < len(rows),
                "loop or unbound branch",
            )
            to = offset // 16
            if to >= stop:
                need(
                    (i == stop - 1 and to == fall // 16) or rows[to] == TRAP,
                    "unknown side exit",
                )
                to = -1 if i == stop - 1 else -2
            changed[-1] = to
        if kind == "BPT.TRAP":
            need(rows[i] == TRAP, "unknown trap")
        need(i < 5 or all("SR_" not in t for t in operands), "lane-dependent path")
        ops.append((pred[1:], kind, tuple(changed)))
    need(offsets == [8, 4, 12, 0] and legacy >= 10, "different descriptor fields")
    return Program(tuple(ops), expert, args[2], legacy)


def execute(program, fields):
    """Input rows hold expert, bounds, private word and total columns.

    The row for each block is preselected only after the fixed address
    expressions have been checked. A legacy pointer must never be
    overwritten on any path reaching its load.
    """
    need(
        type(program) is Program
        and type(fields) is np.ndarray
        and fields.dtype == UINT
        and fields.ndim == 2
        and fields.shape[1] == 5
        and 0 < len(fields) <= 262144,
        "unknown replay",
    )
    expert, lo, hi, _, cols = fields.T
    need(
        np.all(
            (expert < 256)
            & (lo <= hi)
            & (hi - lo <= 8)
            & (hi <= cols)
            & (cols >= 16)
            & (cols <= 2048)
            & (cols % 8 == 0)
        ),
        "wrong shape",
    )
    n = len(fields)
    seen = np.ones(n, dtype=bool)
    cursor = np.full(n, 5, dtype=np.int16)
    cost = np.full(n, 5, dtype=np.int16)
    reads = np.zeros(n, dtype=np.uint8)
    legacy = np.zeros(n, dtype=bool)
    valid_pointer = seen.copy()
    registers = {"RZ": np.zeros(n, dtype=UINT), "PT": seen, root.COLUMNS: cols}
    defined = {k: seen for k in registers}
    ops = program.operations

    def get(x, active):
        if x.startswith("!"):
            return ~get(x[1:], active)
        if x.startswith("-R"):
            return -get(x[1:], active)
        if x in registers:
            need(not np.any(active & ~defined[x]), "partially initialized operand")
            return registers[x]
        need(re.fullmatch(r"-?0x[0-9a-f]+", x), "uninitialized operand")
        return np.full(n, int(x, 0) & MASK, dtype=UINT)

    def store(name, data, active):
        need(REG.fullmatch(name) or name in ("P0", "P1"), "invalid output")
        need(
            data.dtype == (np.dtype(bool) if name[0] == "P" else UINT), "register type"
        )
        if name in ("R2", "R3"):
            valid_pointer[active] = False
        if name not in defined:
            defined[name] = np.zeros(n, dtype=bool)
            registers[name] = np.zeros(n, dtype=data.dtype)
        defined[name] |= active
        np.copyto(registers[name], data, where=active)

    for i in range(5, len(ops)):
        pred, kind, a = ops[i]
        arrived = cursor == i
        cost += arrived
        cursor[arrived] += 1
        if not arrived.any():
            continue
        take = arrived & get(pred, arrived) if pred else arrived
        if not take.any():
            continue
        d = a[0]
        if kind == "BRA":
            if len(a) == 2:
                take = take & get(d, take)
            cursor[take] = a[-1]
        elif kind == "EXIT":
            need(i == 8, "unexpected exit")
            cursor[take] = -3
        elif kind == "BPT.TRAP":
            cursor[take] = -2
        elif kind in LOAD:
            need(np.all(valid_pointer[take]), "overwritten descriptor pointer")
            store(d, fields[:, a[1]], take)
            reads[take] += 1
            if a[1] == 0:
                legacy[take] = True
        elif kind == "IMAD.MOV.U32":
            need(a[1:3] == ("RZ", "RZ"), "wrong move")
            store(d, get(a[3], take), take)
        elif kind == "IMAD.IADD":
            need(a[2] == "0x1", "different add")
            store(d, get(a[1], take) + get(a[3], take), take)
        elif kind == "IADD3":
            store(d, get(a[1], take) + get(a[2], take) + get(a[3], take), take)
        elif kind == "SHF.R.U32.HI":
            shift = int(a[2], 0)
            need(a[1] == "RZ" and 0 < shift < 32, "bad projection")
            store(d, get(a[3], take) >> shift, take)
        elif kind == "LEA.HI":
            shift = int(a[4], 0)
            need(a[3] == "RZ" and 0 < shift < 32, "different high add")
            store(d, (get(a[1], take) >> (32 - shift)) + get(a[2], take), take)
        elif kind == "LOP3.LUT":
            need(len(a) in (6, 7) and a[-1] == "!PT", "unsupported predicate")
            target, x, y, z, op, _ = a[-6:]
            need(op in ("0xc0", "0x78"), "unknown boolean function")
            v = get(x, take)
            rhs = get(y, take)
            other = get(z, take)
            result = (v & rhs) if op == "0xc0" else v ^ (rhs & other)
            store(target, result, take)
            if len(a) == 7:
                store(d, result != 0, take)
        else:
            relation = BRANCH.fullmatch(kind)
            need(relation and a[1] == "PT" and len(a) == 5, "unsupported operation")
            x, y = get(a[2], take), get(a[3], take)
            if not relation[2]:
                x, y = x.view("<i4"), y.view("<i4")
            test = {
                "GT": np.greater,
                "GE": np.greater_equal,
                "NE": np.not_equal,
                "EQ": np.equal,
                "LT": np.less,
            }[relation[1]](x, y)
            gate = get(a[4], take)
            store(d, test & gate if relation[3] == "AND" else test | gate, take)
    complete = (cursor == len(ops)) | (cursor == -1)
    need(np.all(complete | (cursor == -2) | (cursor == -3)), "unfinished path")
    result = {"pc": cursor, "reads": reads, "visits": cost, "legacy": legacy}
    for key, field in (("expert", program.expert), ("decision", program.decision)):
        result[key] = (
            get(field, complete) if complete.any() else np.zeros(n, dtype=UINT)
        )
    need(
        np.all((cursor == len(ops)) == (complete & (result["decision"] != 0))),
        "unknown branch choice",
    )
    return result
