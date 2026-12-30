"""Independent reader of the narrow address grammar from the emitted CUDA.

No execution, eval, or substitution of a generated offset table. Reconstruct
physical header/data packet numbers in actual statement order, then compare
with the four named byte strings as packed by the host.
"""

from __future__ import annotations

import re

from ironmule._experience_store import encode, sha

from .dream_match import need

PAIRS = (0, 1, 2, 3, 4, 5, 6, 0, 7)
LENGTH = 288


def _integer(raw, phase):
    if raw == "0+odd554*144":
        return phase * 144
    if re.fullmatch(r"[0-9]{1,3}", raw):
        return int(raw)
    match = re.fullmatch(r"\(odd554\?([0-9]{1,3}):([0-9]{1,3})\)", raw)
    need(match is not None, "unknown immediate")
    return int(match.group(1 if phase else 2))


def payload(block, phase):
    lines = block.splitlines()
    need(type(phase) is int and phase in (0, 1) and len(lines) in (6, 7), "data packet")
    ptr = "".join(lines[:-5])
    need(
        ptr.count("kb0") == 1 and ptr.count("odd554") == int("(kb0-odd554)" in ptr),
        "unexpected data base",
    )
    step = 0 if "(kb0-odd554)" in ptr else phase * 144
    expr = lines[-5].split(";")[0].strip()
    if expr == "const auto *from=p->qs+16*(tid%8)":
        step += 16
    else:
        match = re.fullmatch(
            r"const auto \*from=reinterpret_cast<const unsigned char \*>\(p\)\+(.+)\+16\*\(tid%8\)",
            expr,
        )
        need(match is not None, "unknown C++ lane")
        step += _integer(match[1], phase)
    copy = re.fullmatch(
        r'asm volatile\("cp\.async\.cg\.shared\.global \[%0\], \[%1(\+%2)?\], 16;"',
        lines[-2].strip(),
    )
    inputs = re.fullmatch(
        r':: "r"\(shared\), "l"\(from\)(?:, "n"\((.+)\))? : "memory"\);',
        lines[-1].strip(),
    )
    need(copy and inputs and bool(copy[1]) == bool(inputs[1]), "PTX copy operands")
    if inputs[1]:
        step += _integer(inputs[1], phase)
    need(step % 16 == 0 and 0 <= step <= 160, "data packet outside adjacent pair")
    return [step // 16 + lane for lane in range(8)]


def metadata(block, phase):
    lines = block.splitlines()
    ptr = "".join(lines[:-3])
    need(ptr.count("index459") + ptr.count("kb0") == 1, "header base")
    base = phase * 144 if "kb0" in ptr else 0
    need(
        lines[-2].strip().split(";")[0]
        == "const auto *from293=reinterpret_cast<const char *>(p)",
        "unexpected header type",
    )
    witness = re.fullmatch(
        r'asm volatile\("ld\.global\.v4\.u32 \{%0, %1, %2, %3\}, \[%4(?:\+([0-9]{1,3}))?\];" : "=r"\(w0\), "=r"\(w1\), "=r"\(w2\), "=r"\(w3\) : "l"\(from293\) : "memory"\);',
        lines[-1].strip(),
    )
    need(witness is not None, "header immediate")
    step = base + int(witness[1] or 0)
    need(0 <= step <= 272 and step % 16 == 0, "header outside adjacent pair")
    return step // 16


def _packing(arm):
    values = {
        "meta0": [0],
        "data0": list(range(1, 9)),
        "meta1": [9],
        "data1": list(range(10, 18)),
    }
    return [p for k in arm.program.layout.order for p in values[k]]


def check(arm, banks, headers):
    physical = _packing(arm)
    need(
        sorted(physical) == list(range(18)) and len(banks) == 9 and len(headers) == 6,
        "missing readers",
    )
    for occurrence, both in enumerate(banks):
        need(len(both) == 2, "missing depth phase")
        for parity, slots in enumerate(both):
            target = 1 + parity * 9
            need(
                slots == list(range(slots[0], slots[0] + 8))
                and [physical[i] for i in slots] == list(range(target, target + 8)),
                "misdirected payload",
            )
            need(arm.index < 2 or slots[0] % 2 == 0, "unaligned payload")
            h = headers[
                (1 if occurrence < 4 else 2 if occurrence < 8 else 0) * 2 + parity
            ]
            need(h not in slots and physical[h] == 9 * parity, "misdirected header")
    need(len(set(headers[::2])) == len(set(headers[1::2])) == 1, "conflicting metadata")
    # Integer extension to all 512x8 rows in two planes and 256 experts.
    # Row indexing, factor of 144, CTA origins and plane pointers must be
    # proven unchanged by the source inverse before using this assertion.
    residue = {i for rows in banks for items in rows for i in items} | set(headers)
    need(
        residue == set(range(18)) and 512 * 8 * 144 == 2048 * LENGTH == 589824,
        "plane extent",
    )
    highest = ((255 * 2048 + 2047) * 18 + max(residue)) * 16 + 16
    need(highest == 256 * 589824, "last expert")
    return {
        "period_coverage": len(residue),
        "highest_byte_exclusive": highest,
        "sites": len(banks) + len(headers),
        "plane_packets": 2048 * 18,
        "logical_addresses": highest // 16 * 2,
        "positions": sha(encode((banks, headers))),
        "orders": sha(encode(physical)),
    }


def read(arm, source):
    need(
        type(source) is str
        and source.count("const auto *from=") == 9
        and source.count("const auto *from293=") == 6,
        "weight load coverage",
    )
    lines = source.splitlines()
    inputs = []
    heads = []
    for j, line in enumerate(lines):
        if "const auto *from=" in line:
            start = j - 1 if "const auto *p=" in lines[j - 1] else j - 2
            inputs.append("\n".join(lines[start : j + 5]))
        if "const auto *from293=" in line:
            start = j - 2 if "const auto *p=" in lines[j - 2] else j - 3
            heads.append("\n".join(lines[start : j + 2]))
    if arm.index:
        for i, k in enumerate(PAIRS):
            need(
                inputs[i].count("// im702_source_" + str(k) + "\n") == 1,
                "issuing order",
            )
        need(
            source.count("template<int odd554>") == 3
            and all(source.count(f"im480_issue<{p}>(") == 1 for p in (0, 1)),
            "helper phase",
        )
    return check(
        arm,
        [[payload(b, p) for p in (0, 1)] for b in inputs],
        [metadata(b, i % 2) for i, b in enumerate(heads)],
    )


def examine(arm):
    pack = _packing(arm)
    banks = [
        [[pack.index(9 * p + lane) for lane in range(1, 9)] for p in (0, 1)]
        for _ in range(9)
    ]
    heads = [pack.index(9 * (i % 2)) for i in range(6)]
    return check(arm, banks, heads)
