"""Differential verification of the J8 single-owner width predicate.

Use the actual disassembly. Verify the common prefix before reusing its
decoder. No mapping result or candidate admission is accepted as input.
"""

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_occupancy646_full as full
from . import dream_tensor633_ir as ir
from .dream_match import need

previous = ir.route.parent
vm = previous.previous
SITE = full.SITE
ENTRY = ("", "ISETP.GE.U32.AND", ["P1", "PT", "R2", "0x2", "PT"])
LIMIT = ("", "ISETP.GE.U32.AND", ["P1", "PT", "R2", "0x4", "PT"])


def predicate(old, rows):
    """The predicate bits and all edges except the one bound must be unchanged."""
    need(
        type(old) is type(rows) is list
        and len(rows) == len(old) == ir.WORDS
        and sha(encode(old)) == full.parent.WORDS
        and old[SITE] == ENTRY
        and rows[SITE] == LIMIT
        and rows[:SITE] == old[:SITE]
        and rows[SITE + 1 :] == old[SITE + 1 :],
        "new arithmetic or different width comparison",
    )
    need(
        ir.route.affine(rows) == 2048
        and ir.route.width(old) == ir.route.FOLD
        and rows[1034] == ("", "IADD3", ["R2", "R0", "-0x1", "RZ"])
        and rows[1036] == ("", "ISETP.NE.AND", ["P2", "PT", "R4", "RZ", "PT"])
        and rows[1044] == ("@!P1", "BRA", ["P2", hex(ir.route.FOLD * 16)])
        and all("P1" not in v and "P2" not in v for _, _, v in rows[1039:1044]),
        "invalid width guard",
    )
    for start, end, reg in (
        (1033, 1034, 0),
        (1033, 1036, 4),
        (1035, 1038, 2),
        (1033, 1040, 6),
    ):
        previous.parent.preserve(rows, start, end, reg)
    return int(rows[SITE][2][3], 16)


def decode(actual, original, receipt, parent, body, program):
    """Bind the byte stream and its textual representation independently."""
    need(
        type(actual) is type(original) is bytes
        and sha(original) == ir.SASS
        and len(actual) == len(original)
        and sha(encode(parent)) == full.RECEIPT
        and receipt["parent"] == full.RECEIPT
        and receipt["section"] == parent["section"]
        and not any(receipt[k] for k in ("executed", "grant", "eligible", "service"))
        and type(body) is type(program) is bytes
        and receipt["code"] == sha(body)
        and parent["code"] == sha(program),
        "unknown listing pair",
    )
    full.check_text(program, body, full.capacity.Bound(4, 4))
    old = ir.image.listing(parent, original)
    rows = ir.image.listing(receipt, actual)
    before = original.splitlines(keepends=True)
    after = actual.splitlines(keepends=True)
    where = 1 + SITE * 2
    need(
        before[:where] == after[:where]
        and before[where + 1 :] == after[where + 1 :]
        and before[where].count(b"R2, 0x2, PT ;") == 1
        and before[where].count(b"0x000000020200780c") == 1
        and before[where]
        .replace(b"R2, 0x2, PT ;", b"R2, 0x4, PT ;")
        .replace(b"0x000000020200780c", b"0x000000040200780c")
        == after[where],
        "unexpected disassembly delta",
    )
    need(predicate(old, rows) == 4, "unbound width")
    return old, rows


def _domain():
    # One minimal backing array, one right boundary, every residue
    # modulo 16, an aligned interior and a crossing of the midpoint.
    for offset in (0, -1, *range(193, 209), 1024, 1023):
        q = np.arange(4096, dtype=vm.UINT)
        expert = q % 256
        length = q // 256 % 8 + 1
        total = 8 * length if offset == 0 else np.full_like(q, 2048)
        low = total - length if offset == -1 else np.full_like(q, offset)
        word = np.where(q < 2048, (8191 - expert) * 8192 + expert, 0).astype(vm.UINT)
        shadow = np.where(word == 0, expert, (expert + 37) % 256)
        x = np.column_stack((shadow, low, low + length, word, total)).astype(vm.UINT)
        yield x, expert, length, low, word


def project(live, tags, limit):
    need(
        type(live) is type(tags) is np.ndarray
        and live.shape == tags.shape
        and live.ndim == 1
        and live.dtype == tags.dtype == np.dtype(vm.UINT)
        and type(limit) is int
        and limit in (2, 4),
        "invalid operands",
    )
    return ((live - np.uint32(1)) < np.uint32(limit)) & (tags != 0)


def observe(old, rows, ancestor):
    limit = predicate(old, rows)
    prior = ir.route.compare(old, ancestor)
    program = previous.decode(ancestor)
    need(
        rows[:41] == ancestor[:41]
        and rows[: ir.ALTERNATE] == ancestor[: ir.ALTERNATE]
        and program.expert == "R7"
        and program.decision == "R78"
        and prior["at"] == 40
        and prior["branch_to"] == 2018
        and prior["next"] == 1044,
        "changed prefix or fork",
    )
    sums = [0] * 6
    logs = []
    for x, expert, length, low, word in _domain():
        result = vm.execute(program, x)
        need(
            np.all(result["pc"] == -1)
            and not result["decision"].any()
            and np.array_equal(expert, result["expert"])
            and np.array_equal(word == 0, result["legacy"]),
            "bad first exit",
        )
        r0, r4, r6 = (
            previous.alternate(program, x, k, result) for k in ("R0", "R4", "R6")
        )
        need(
            np.array_equal(length, r0)
            and np.array_equal(word, r4)
            and np.array_equal(low, r6),
            "wrong operand at branch",
        )
        parents = project(r0, r4, 2)
        taken = project(r0, r4, limit)
        reference = (word != 0) & np.isin(length, (1, 2, 3, 4))
        change = (word != 0) & np.isin(length, (3, 4))
        need(
            np.array_equal(taken, reference)
            and np.array_equal(taken ^ parents, change)
            and not (parents & ~taken).any(),
            "unregistered width routing",
        )
        # No mutated tag may reach either of the reader loops.
        corrupt = np.repeat(x[reference], 32, axis=0)
        corrupt[:, 3] ^= np.tile(
            np.left_shift(np.uint32(1), np.arange(32, dtype=vm.UINT)),
            int(reference.sum()),
        )
        bad = vm.execute(program, corrupt)
        need(np.all(bad["pc"] == -2) and not bad["legacy"].any(), "invalid tag escaped")
        for i, k in enumerate(
            (
                len(x),
                taken.sum(),
                parents.sum(),
                change.sum(),
                len(corrupt),
                (word == 0).sum(),
            )
        ):
            sums[i] += int(k)
        logs.append(sha(x.tobytes() + taken.tobytes() + parents.tobytes()))
    need(sums == [81920, 20480, 10240, 10240, 655360, 40960], "incomplete coverage")
    return {
        "control": sha(encode(prior)),
        "guard": limit,
        "prefix": prior["unchanged_control"],
        "paired_domain": prior["valid"],
        "empty": prior["empty"],
        "standard_traps": prior["traps"],
        "unpaired": sums[0],
        "fold": sums[1],
        "incumbent": sums[2],
        "changed": sums[3],
        "additional_tag_checks": sums[4],
        "legacy": sums[5],
        "source": sha(encode(rows)),
        "trace": sha(encode(logs)),
        "grant": False,
        "service": False,
        "device": False,
    }
