"""A checked PTX frontend for constant and recurrent slot addressing."""

import re
from collections import Counter

from ironmule._experience_store import sha

from . import dream_pipeline445_results as analysis
from . import dream_slots461_receipts as receipts
from .dream_match import need

gen = receipts.gen
ir = analysis.ir


class Reader(ir.Reader):
    """Keep distinct PTX names, register types and one row per instruction."""

    def operands(self, line, cmd, groups):
        if cmd not in ("mov.pred", "not.pred", "xor.pred", "setp.lt.u32"):
            return super().operands(line, cmd, groups)
        need(
            len(groups) == (2 if cmd in ("mov.pred", "not.pred") else 3),
            "predicate arity",
        )
        dst = self.slot(groups[0], "P", True)

        def pred(word):
            if word in ("0", "1"):
                return self.slot(word, "W", False)
            return self.slot(word, "P", False)

        if cmd == "mov.pred":
            self.add(line, "Mov", [dst, pred(groups[1])])
        elif cmd == "not.pred":
            self.add(line, "Eq", [dst, pred(groups[1]), pred("0")])
        elif cmd == "xor.pred":
            self.add(line, "Xor", [dst, pred(groups[1]), pred(groups[2])])
        else:
            self.add(
                line,
                "Ugt",
                [
                    dst,
                    self.slot(groups[2], "W", False),
                    self.slot(groups[1], "W", False),
                ],
            )


def translate(entry, arm):
    """Verify ABI declarations in place. Parameter reloads keep separate rows."""
    need(
        type(entry) is bytes and b"\r" not in entry and 4096 < len(entry) < 256 << 10,
        "bad PTX length",
    )
    name = gen.symbol(arm)[6:]
    lines = [line.strip() for line in entry.decode("ascii").split("\n")]
    need(
        128 < len(lines) <= 8192 and max(map(len, lines)) <= 512 and lines[-1] == "}",
        "PTX scope",
    )
    prefix = [".entry " + name + "("]
    for i, typ in enumerate(("u64",) * 6 + ("u32", "u32", "f32")):
        prefix.append(f".param .{typ} {name}_param_{i}" + ("," if i < 8 else ""))
    prefix += [")", ".maxntid 256, 1, 1", ".minnctapersm 1", "{"]
    need(prefix == lines[:14], "PTX specialization")
    reader = Reader(name)
    for (typ, code, k), s in zip(ir.TYPES, lines[14:19], strict=True):
        match = re.fullmatch(
            r"\.reg \." + typ + r"\s+%" + code + r"<([1-9][0-9]{0,3})>;", s
        )
        need(match, "unverified register declaration")
        for i in range(int(match[1])):
            reader.allocate(f"%{code}{i}", k)
    directive = None
    for line, s in enumerate(lines[19:-1], 20):
        if not s or s in ("// begin inline asm", "// end inline asm"):
            continue
        if s == '.pragma "nounroll";':
            need(
                directive is None
                and reader.scoped is None
                and lines[line - 2].endswith(":")
                and lines[line - 2][:-1] in reader.labels,
                "loop directive",
            )
            directive = lines[line - 2][:-1]
            continue
        try:
            if s.startswith("{"):
                ir.require(reader.scoped is None, "nested scope")
                reader.scoped = []
                s = s[1:].strip()
            close = s.endswith("}")
            if close:
                s = s[:-1].strip()
            if s:
                reader.statement(line, s)
            if close:
                ir.require(reader.scoped is not None, "unbalanced scope")
                for key in reader.scoped:
                    del reader.registers[key]
                reader.scoped = None
        except ValueError as exc:
            raise ValueError(f"PTX line {line}: {exc}") from exc
    need(reader.scoped is None and directive is not None, "unknown loop declaration")
    back = [
        target
        for i, (_, op, _, target) in enumerate(reader.program)
        if op in ("Jump", "Cond")
        and target in reader.labels
        and reader.labels[target] <= i
        # A backwards jump straight to the shared early return is not a loop.
        and reader.program[reader.labels[target]][1] != "Ret"
    ]
    need(back == [directive], "unexpected K loop")
    return reader.assemble(gen.ancestor(arm))


def program(raw, arm):
    entry = receipts.unpack(raw["entry-" + arm + ".z"])
    previous = receipts.get(raw, "asm-" + arm)["image"]
    need(
        sha(entry) == previous["entry"] and previous["section"] == gen.symbol(arm),
        "unmatched PTX",
    )
    return translate(entry, arm)


def evaluate(stats, bits, arm, p, cols, index):
    expected = analysis.expected(gen.ancestor(arm), cols, index)
    need(
        type(stats) is dict
        and set(stats) == set(analysis.COUNTERS)
        and all(type(v) is int and v >= 0 for v in stats.values())
        and all(stats[k] == v for k, v in expected.items()),
        "PTX counters disagree",
    )
    need(type(bits) is int and 0 < bits < 1 << len(p.ops), "invalid activity")
    seen = Counter(op for i, op in enumerate(p.ops) if bits >> i & 1)
    static = Counter(p.ops)
    for op in (
        "Header",
        "Commit",
        "Wait",
        "Barrier",
        "Issue",
        "Fill",
        "Dot",
        "Matrix",
        "Shuffle",
        "Global",
    ):
        need(seen[op] == static[op] > 0, "missing " + op)
    path = gen.path(arm)
    size = 2 if arm[0] == "p" else 1
    need(
        not seen["Trap"]
        and seen["Ret"]
        and seen["Ex2"] == seen["Div"] == seen["Store"] == 2
        and seen["Fma"] == 64 * size
        and seen["Shuffle"] == 16 * size
        and seen["Dot"] == seen["Matrix"] == 8 * size
        and seen["Header"] == seen["Wait"] == size
        and seen["Barrier"] == (1 + int(path.final_fence)) * size,
        "unverified reduction body",
    )
    need(
        192 * bits.bit_count() <= stats["visits"] <= 216 * 50000
        and stats["visits"] < stats["lane_steps"] <= 256 * stats["visits"],
        "execution limits",
    )
    return {
        "visited": bits.bit_count(),
        "inactive": len(p.ops) - bits.bit_count(),
        "guarded_ops": dict(seen),
    }
