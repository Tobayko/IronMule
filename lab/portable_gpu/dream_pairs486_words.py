"""Exhaustive isolated check for the closed expert-code arithmetic language."""

from collections import Counter
from pathlib import Path

from ironmule import expert_codec as codecs
from ironmule._experience_store import encode, sha

from .dream_match import need

PLAN = "9e94d5e29275b30d49e350aa8366b2ad8b2f310e034053d05d23b502a5a255a9"
SIZE = 256 * 17


def operations(fmt):
    """Emit the same typed operations for the host and the offline reader."""
    need(type(fmt) is codecs.Format, "untrusted expression")
    model = fmt.synthesize()
    valid, expert, code = model.reader()
    return model.packed.cxx(), valid, expert, code


def suite():
    programs = codecs.derive()
    readers = {}
    writers = {}
    rows = []
    functions = []
    pointers = []
    for fmt in programs:
        packed, valid, expert, code = operations(fmt)
        # Reuse only source-identical functions for the exhaustive host check.
        if packed not in writers:
            idx = len(writers)
            writers[packed] = idx
            functions.append(
                f"static unsigned pack{idx}(unsigned expert,unsigned decision) {{ return {packed}; }}"
            )
        reader = (valid, expert, code)
        if reader not in readers:
            idx = len(readers)
            readers[reader] = idx
            functions.append(f"""
static bool read{idx}(unsigned word,unsigned &expert,unsigned &decision) {{
    if (!{valid}) return false;
    expert={expert};
    decision={code};
    return true;
}}
""")
        a = writers[packed]
        b = readers[reader]
        parts = [fmt.bits, int(fmt.code_first), int(fmt.low)]
        rows.append(
            {
                "key": fmt.key,
                "format": parts,
                "writer": a,
                "reader": b,
                "program": sha(encode([packed, *reader])),
            }
        )
        pointers.append(f"    {{{parts[0]},{parts[1]},{parts[2]},pack{a},read{b}}},")
    need(
        len(readers) == len(writers) == 28
        and len({row["program"] for row in rows}) == 56,
        "unexpected source equivalence",
    )
    meta = Counter(tuple(row["format"]) for row in rows)
    need(len(meta) == 14 and set(meta.values()) == {4}, "incomplete design")
    header = (
        "\n".join(functions)
        + "\nstatic const Form layouts[] = {\n"
        + "\n".join(pointers)
        + "\n};\n"
    )
    body = Path(__file__).with_name("dream_pairs486.cpp").read_bytes()
    cases = len(rows) * SIZE
    expected = {
        "formats": len(meta),
        "programs": len(rows),
        "valid": cases,
        "single_bit": cases * 32,
        "envelope": sum(1 << fmt.bits for fmt in programs),
        "rejected": sum((1 << fmt.bits) - SIZE for fmt in programs),
        "zero": len(rows),
    }
    source = {"main.cpp": body, "codec.h": header.encode("ascii")}
    return source, {
        "programs": rows,
        "expected": expected,
        "manifest": {k: sha(d) for k, d in source.items()},
        "device": False,
        "service": False,
        "study": PLAN,
    }
