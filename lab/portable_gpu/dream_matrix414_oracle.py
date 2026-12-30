"""Construct a held-out numerical challenge with the frozen logical oracle.

Use a 48-case overlapping tail to detect a changed oracle, weight layout or
input decoder. The original cases and the new prefix are both retained.
Only digests and non-sensitive shapes are exported for the held-out cases.
"""

from struct import pack

from ironmule._experience_store import sha

from . import dream_matrix413_verify as evidence
from .dream_match import need

oracle = evidence.oracle
COUNT = 24


def extent(width):
    need(type(width) is int and 1 <= width <= 8, "unknown live columns")
    return 4 + 2 * oracle.BYTES + 2304 * width, 8192 * width


def split(records, buf, out):
    need(len(records) == 72 and buf[:8] == pack("<4sI", b"IM78", 72), "wrong stream")
    i, j = 8, 0
    data = []
    for row in records:
        x, y = extent(row["width"])
        source, answer = buf[i : i + x], out[j : j + y]
        need(
            len(source) == x
            and len(answer) == y
            and source[:4] == pack("<I", row["width"])
            and sha(answer) == row["output"]
            and sha(source[4 + 2 * oracle.BYTES :]) == row["ds4"]
            and [
                sha(source[4 + k * oracle.BYTES : 4 + (k + 1) * oracle.BYTES])
                for k in (0, 1)
            ]
            == row["weights"],
            "numerical case not bound to input",
        )
        data.append((source, answer))
        i += x
        j += y
    need(i == len(buf) and j == len(out), "trailing numerical evidence")
    return data


def extend(prior, frames, items, path, directory):
    program, expected, receipt = prior
    original = receipt["records"]
    need(
        len(frames) == 48
        and len(items) == COUNT
        and len(original) == 72
        and sha(program) == receipt["vectors"]
        and sha(expected) == receipt["answer"],
        "original identity",
    )
    overlap = items + list(frames)
    challenge, challenge_answers, other = oracle.reference(overlap, path, directory)
    new = other["records"]
    evidence.same(new[COUNT:], original[COUNT:])
    prefix = split(new, challenge, challenge_answers)
    rows = split(original, program, expected)
    need(rows[COUNT:] == prefix[COUNT:], "changed independent reference")
    fresh = new[:COUNT]
    need(
        len({row["hidden"] for row in fresh}) == COUNT
        and not {row["hidden"] for row in fresh}.intersection(
            row["hidden"] for row in original
        ),
        "reused holdout",
    )
    need({row["width"] for row in fresh} == set(range(1, 9)), "tail coverage")
    for i, (tag, layer, ids, _, x) in enumerate(items):
        row = fresh[i]
        need(
            tag == ["blind", i // 3]
            and layer == i % 3
            and sha(ids) == row["routes"]
            and sha(x.tobytes()) == row["hidden"],
            "source change",
        )
    joined = rows + prefix[:COUNT]
    vectors = pack("<4sI", b"IM78", len(joined)) + b"".join(v[0] for v in joined)
    answers = b"".join(v[1] for v in joined)
    return (
        vectors,
        answers,
        {
            "scope": "private_cpu_model_vectors_only",
            "count": len(joined),
            "from_cpu": oracle.REAL + COUNT,
            "synthetic": oracle.CASES - oracle.REAL,
            "overlap": len(rows) - COUNT,
            "prefix": receipt["vectors"],
            "prior": receipt["answer"],
            "vectors": sha(vectors),
            "expect": sha(answers),
            "input_bytes": len(vectors),
            "output_bytes": len(answers),
            "held_out": [
                {
                    k: row[k]
                    for k in (
                        "tag",
                        "layer",
                        "width",
                        "tokens",
                        "routes",
                        "hidden",
                        "ds4",
                        "weights",
                        "output",
                        "split_fma_changes",
                    )
                }
                for row in fresh
            ],
            "device": False,
            "adopt": False,
        },
    )
