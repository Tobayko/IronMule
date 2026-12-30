"""Translate the V440 PTX subset to bounded, non-executable integer records.

Only the guarded SwiGLU route is modeled. No CUDA text reaches a compiler
through this reader. The operand widths and address spaces are part of
the grammar. Each instruction retains the original PTX line in its record.
"""

from __future__ import annotations

import re
import struct
from collections import Counter
from dataclasses import dataclass

from ironmule._experience_store import sha

from . import dream_pipeline440 as gen

# The register file starts with nine arguments and four read-only indices.
INPUTS = "DDDDDDWWFWWWW"
EXTERNAL = {"%tid.x": 9, "%tid.y": 10, "%ctaid.x": 11, "%ctaid.y": 12}
STATIC = {"im_dst": 0, "im_stage": 0, "WARP_SZ": 32}
TYPES = (
    ("pred", "p", "P"),
    ("b16", "rs", "H"),
    ("f32", "f", "F"),
    ("b32", "r", "W"),
    ("b64", "rd", "D"),
)
LOCALS = {
    ".reg .pred dead": ("dead", "P"),
    ".reg .f16 low,high": ("low,high", "H"),
    ".reg .b64 %tmp": ("%tmp", "D"),
}
LABEL = r"\$L__BB0_[0-9]{1,3}"
HEADER = struct.Struct("<4s10I")
INST = struct.Struct("<18Hi")
MAGIC = b"IM45"
ABI = 1
# Each character describes one scalar operand. Lower case denotes
# an address in brackets. Slashes separate operands, including vectors.
TABLE = {
    "ret": ("Ret", ""),
    "bra.uni": ("Jump", ""),
    "bra": ("Cond", "P"),
    "mov.u32": ("Mov", "W/W"),
    "mov.f32": ("Mov", "F/F"),
    "cvta.to.global.u64": ("Mov", "D/D"),
    "cvta.shared.u64": ("Mov", "D/D"),
    "pack": ("Pack", "W/HH"),
    "unpack": ("Unpack", "HH/W"),
    "cvt.u16.u32": ("Lo16", "H/W"),
    "cvt.s64.s32": ("Extend", "D/W"),
    "cvt.u64.u32": ("Zero", "D/W"),
    "cvt.u32.u64": ("Low", "W/D"),
    "add.s32": ("Add", "W/W/W"),
    "sub.s32": ("Sub", "W/W/W"),
    "add.s64": ("Add64", "D/D/D"),
    "mul.lo.s32": ("Mul", "W/W/W"),
    "mul.lo.s64": ("Mul64", "D/D/D"),
    "mul.hi.s32": ("High", "W/W/W"),
    "mul.wide.s32": ("Wide", "D/W/W"),
    "mul.wide.u32": ("UWide", "D/W/W"),
    "mad.lo.s32": ("Mad", "W/W/W/W"),
    "shr.s32": ("Sar", "W/W/W"),
    "shr.u32": ("Shr", "W/W/W"),
    "shl.b32": ("Shl", "W/W/W"),
    "shl.b64": ("Shl64", "D/D/W"),
    "and.b32": ("And", "W/W/W"),
    "or.b32": ("Or", "W/W/W"),
    "or.pred": ("Or", "P/P/P"),
    "xor.b32": ("Xor", "W/W/W"),
    "setp.eq.b32": ("Eq", "P/W/W"),
    "setp.eq.s32": ("Eq", "P/W/W"),
    "setp.ne.s32": ("Ne", "P/W/W"),
    "setp.ge.s32": ("Ge", "P/W/W"),
    "setp.ge.u32": ("Uge", "P/W/W"),
    "setp.gt.s32": ("Gt", "P/W/W"),
    "setp.gt.u32": ("Ugt", "P/W/W"),
    "setp.lt.s32": ("Lt", "P/W/W"),
    "selp.u32": ("Sel", "W/W/W/P"),
    "selp.b32": ("Sel", "W/W/W/P"),
    "selp.b64": ("Sel", "D/D/D/P"),
    "cvt.rn.f16.s32": ("HalfInt", "H/W"),
    "cvt.rn.f16.f32": ("HalfFloat", "H/F"),
    "cvt.f32.f16": ("FloatHalf", "F/H"),
    "cvt.rn.f32.s32": ("FloatInt", "F/W"),
    "mul.f16x2": ("HMul", "W/W/W"),
    "mul.ftz.f32": ("FMul", "F/F/F"),
    "add.ftz.f32": ("FAdd", "F/F/F"),
    "fma.rn.ftz.f32": ("Fma", "F/F/F/F"),
    "neg.ftz.f32": ("Neg", "F/F"),
    "ex2.approx.ftz.f32": ("Ex2", "F/F"),
    "div.approx.ftz.f32": ("Div", "F/F/F"),
    "tanh.approx.f32": ("Trap", "F/F"),
    "min.ftz.f32": ("Trap", "F/F/F"),
    "max.ftz.f32": ("Trap", "F/F/F"),
    "ld.global.nc.u32": ("Global", "W/d"),
    "ld.global.v4.u32": ("Header", "WWWW/d"),
    "st.shared.u32": ("Id", "w/W"),
    "ld.shared.u32": ("Shared", "W/w"),
    "st.global.f32": ("Store", "d/F"),
    "copy": ("Issue", "w/d/W"),
    "copy.fill": ("Fill", "w/d/W/P"),
    "cp.async.commit_group": ("Commit", ""),
    "cp.async.wait_group": ("Wait", "W"),
    "bar.sync": ("Barrier", "W"),
    "ldmatrix.sync.aligned.m8n8.x4.b16": ("Matrix", "WWWW/d"),
    "ldmatrix.sync.aligned.m8n8.x4.shared.b16": ("Matrix", "WWWW/w"),
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32": ("Dot", "WWWW/WWWW/WW/WWWW"),
    "shfl.sync.idx.b32": ("Shuffle", "W/W/W/W/W"),
}
OPS = tuple(dict.fromkeys(op for op, _ in TABLE.values()))
NO_WRITES = {
    "Ret",
    "Jump",
    "Cond",
    "Id",
    "Store",
    "Issue",
    "Fill",
    "Commit",
    "Wait",
    "Barrier",
}


def require(cond, why):
    if not cond:
        raise ValueError(why)


@dataclass(frozen=True)
class Program:
    code: bytes
    labels: dict
    ops: tuple[str, ...]
    registers: int
    values: tuple[int, ...]

    def metadata(self):
        return {
            "sha256": sha(self.code),
            "bytes": len(self.code),
            "labels": self.labels,
            "ops": dict(Counter(self.ops)),
            "registers": self.registers,
            "constants": len(self.values),
            "instructions": len(self.ops),
        }


def _number(word, kind):
    require(kind in ("D", "W", "F"), "bad constant type")
    if kind == "F":
        require(re.fullmatch("0f[0-9A-F]{8}", word), "bad float constant")
        return int("0x" + word[2:], 0)
    if word in STATIC:
        require(kind == "W", "wrong static address")
        return STATIC[word]
    require(re.fullmatch("-?[0-9]{1,20}", word), "unknown integer")
    value = int(word)
    bits = 32 if kind == "W" else 64
    require(-(1 << (bits - 1)) <= value < 1 << bits, "out of range")
    return value % (1 << bits)


def _groups(rest):
    if not rest:
        return ()
    result = []
    left = rest
    while left:
        match = re.match(r"(\{[^{}]{1,128}\}|[^,{}]{1,192})(,\s*|$)", left)
        require(match and not left.endswith(","), "bad operand list")
        result.append(match[1].strip())
        left = left[match.end() :]
    return tuple(result)


class Reader:
    def __init__(self, name):
        self.name = name
        self.registers = dict(EXTERNAL)
        self.types = list(INPUTS)
        self.scoped = None
        self.numbers = {}
        self.labels = {}
        self.program = []

    def allocate(self, key, kind):
        require(
            key not in self.registers and len(self.types) < 4096,
            "duplicate or excessive registers",
        )
        self.registers[key] = len(self.types)
        self.types.append(kind)

    def slot(self, word, kind, write):
        if word in self.registers:
            idx = self.registers[word]
            require(
                (not write or idx >= len(INPUTS)) and self.types[idx] == kind,
                "register type",
            )
            return idx
        require(not write, "constant destination")
        value = _number(word, kind)
        return 32768 + self.numbers.setdefault(value, len(self.numbers))

    def add(self, line, op, slots, offset=0):
        require(
            0 < line <= 8192 and len(slots) <= 14 and len(self.program) < 4096,
            "program limits",
        )
        self.program.append((line, op, slots, offset))

    def operands(self, line, cmd, groups):
        if cmd == "mov.b32":
            cmd = "unpack" if groups and groups[0].startswith("{") else "pack"
        elif cmd == "cp.async.cg.shared.global":
            cmd = "copy.fill" if len(groups) == 4 else "copy"
        else:
            require(
                cmd not in {"unpack", "pack", "copy", "copy.fill", "bra", "bra.uni"},
                "reserved opcode",
            )
        require(cmd in TABLE, f"unsupported instruction {cmd}")
        op, typ = TABLE[cmd]
        specs = typ.split("/") if typ else []
        require(len(groups) == len(specs), "operand arity")
        args = []
        offset = 0
        for i, (word, spec) in enumerate(zip(groups, specs, strict=True)):
            write = i == 0 and op not in NO_WRITES
            if len(spec) > 1:
                require(word.startswith("{") and word.endswith("}"), "missing vector")
                parts = tuple(s.strip() for s in word[1:-1].split(","))
            elif spec.islower():
                match = re.fullmatch(r"\[(%r(?:d)?[0-9]+)(?:\+([0-9]{1,5}))?\]", word)
                require(match, "unknown address")
                if match[2]:
                    require(
                        op in ("Global", "Shared", "Header", "Store", "Matrix")
                        and int(match[2]) % 4 == 0,
                        "address displacement",
                    )
                    offset = int(match[2])
                parts = (match[1],)
            else:
                parts = (word,)
            require(len(parts) == len(spec), "vector width")
            ids = [
                self.slot(v, k, write) for v, k in zip(parts, spec.upper(), strict=True)
            ]
            require(not write or len(set(ids)) == len(ids), "duplicate destination")
            args.extend(ids)
        if op in ("Wait", "Barrier"):
            require(groups == ("0",), "unsupported synchronization")
        if op in ("Fill", "Issue"):
            require(groups[2] == "16", "copy length")
        self.add(line, op, args, offset)

    def statement(self, line, s):
        if s.endswith(":"):
            label = s[:-1]
            require(
                re.fullmatch(LABEL, label)
                and label not in self.labels
                and self.scoped is None,
                "bad label",
            )
            self.labels[label] = len(self.program)
            return
        require(s.endswith(";") and s.count(";") == 1, "expected one instruction")
        s = " ".join(s[:-1].split())
        if s.startswith(".reg "):
            require(s in LOCALS and self.scoped == [], "bad declaration")
            names, kind = LOCALS[s]
            for key in names.split(","):
                self.allocate(key, kind)
                self.scoped.append(key)
            return
        head, _, rest = s.partition(" ")
        if head.startswith("ld.param."):
            dest, source = _groups(rest)
            require(
                source.startswith("[" + self.name + "_param_")
                and source[-1:] == "]"
                and source[-2] in "012345678",
                "bad parameter",
            )
            ix = int(source[-2])
            require(
                source == "[" + self.name + f"_param_{ix}]"
                and head
                == "ld.param." + ("u64" if ix < 6 else "u32" if ix < 8 else "f32"),
                "bad ABI",
            )
            self.add(line, "Mov", [self.slot(dest, INPUTS[ix], True), ix])
        elif head == "bra.uni" or head.startswith("@"):
            pred = head.startswith("@")
            if pred:
                require(rest.startswith("bra "), "unsupported predication")
                rest = rest[4:]
            require(re.fullmatch(LABEL, rest) and self.scoped is None, "invalid branch")
            self.add(
                line,
                "Cond" if pred else "Jump",
                [self.slot(head[1:], "P", False)] if pred else [],
                rest,
            )
        else:
            self.operands(line, head, _groups(rest))

    def assemble(self, arm):
        num = len(self.types)
        count = len(self.program)
        literals = tuple(self.numbers)
        path = gen.path(arm)
        loc = path.local
        require(
            128 < count < 4096 and 0 < len(literals) < 256, "invalid program extent"
        )
        header = HEADER.pack(
            MAGIC,
            ABI,
            loc.width,
            loc.pitch,
            loc.mask,
            loc.slots,
            path.allocation // 4,
            int(arm[-1]),
            count,
            num,
            len(literals),
        )
        records = []
        for line, op, args, offset in self.program:
            if type(offset) is str:
                require(
                    offset in self.labels and self.labels[offset] < count,
                    "unresolved branch",
                )
                offset = self.labels[offset]
            ids = [v if v < 32768 else v - 32768 + num for v in args]
            records.append(
                INST.pack(
                    OPS.index(op),
                    len(ids),
                    *ids,
                    *([0] * (14 - len(ids))),
                    line,
                    0,
                    offset,
                )
            )
        code = header + struct.pack(f"<{len(literals)}Q", *literals) + b"".join(records)
        return Program(
            code, self.labels, tuple(row[1] for row in self.program), num, literals
        )


def translate(entry, arm):
    require(
        type(entry) is bytes and 4096 < len(entry) < 256 * 1024 and b"\r" not in entry,
        "input limit",
    )
    name = gen.symbol(arm)[6:]
    lines = [line.strip() for line in entry.decode("ascii").split("\n")]
    require(128 < len(lines) <= 8192 and max(map(len, lines)) <= 512, "text limits")
    prefix = [".entry " + name + "("]
    for i, typ in enumerate(("u64",) * 6 + ("u32", "u32", "f32")):
        prefix.append(f".param .{typ} {name}_param_{i}" + ("," if i < 8 else ""))
    prefix += [")", ".maxntid 256, 1, 1", ".minnctapersm 1", "{"]
    require(prefix == lines[:14] and lines[-1] == "}", "PTX signature changed")
    reader = Reader(name)
    for (typ, code, k), s in zip(TYPES, lines[14:19], strict=True):
        m = re.fullmatch(
            r"\.reg \." + typ + r"\s+%" + code + r"<([1-9][0-9]{0,3})>;", s
        )
        require(m, "register declarations changed")
        for i in range(int(m[1])):
            reader.allocate(f"%{code}{i}", k)
    for line, s in enumerate(lines[19:-1], 20):
        if not s or s in ("// begin inline asm", "// end inline asm"):
            continue
        try:
            if s.startswith("{"):
                require(reader.scoped is None, "nested scope")
                reader.scoped = []
                s = s[1:].strip()
            close = s.endswith("}")
            if close:
                s = s[:-1].strip()
            if s:
                reader.statement(line, s)
            if close:
                require(reader.scoped is not None, "unbalanced scope")
                for key in reader.scoped:
                    del reader.registers[key]
                reader.scoped = None
        except ValueError as exc:
            raise ValueError(f"PTX line {line}: {exc}") from exc
    require(reader.scoped is None, "missing scope end")
    return reader.assemble(arm)
