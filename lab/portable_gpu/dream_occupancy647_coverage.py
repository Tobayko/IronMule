"""Audit the wider comparator with legal allocation sizes, retaining every width.

The V647 recording harness included inadmissible one-token allocations.
Keep them as explicit rejection controls. Bind all new contexts to the
entire original set, including the 512 corrected rows.
"""

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_occupancy647_route as frozen
from .dream_match import need

vm = frozen.vm
ir = frozen.ir
previous = frozen.previous
predicate = frozen.predicate
project = frozen.project


def domain():
    seen = 0
    q = np.arange(4096, dtype=vm.UINT)
    columns = (q // 256) % 8 + 1
    for offset, old in zip(
        (0, -1, *range(193, 209), 1024, 1023), frozen._domain(), strict=True
    ):
        x, expert, length, low, word = old
        capacity = np.maximum(columns * 8, 16) if offset == 0 else np.full_like(q, 2048)
        origin = capacity - columns if offset == -1 else np.full_like(q, offset)
        tags = np.where(q < 2048, (8191 - q % 256) * 8192 + q % 256, 0).astype(vm.UINT)
        values = np.column_stack(
            (
                np.where(tags, (q + 37) % 256, q % 256),
                origin,
                origin + columns,
                tags,
                capacity,
            )
        ).astype(vm.UINT)
        need(
            x.shape == values.shape
            and values.dtype == x.dtype == np.dtype(vm.UINT)
            and all(
                np.array_equal(a, b)
                for a, b in zip(
                    (expert, length, low, word),
                    (q % 256, columns, origin, tags),
                    strict=True,
                )
            )
            and np.array_equal(x[:, :4], values[:, :4]),
            "changed descriptor",
        )
        before = columns * 8 if offset == 0 else np.full_like(q, 2048)
        change = before != capacity
        need(
            np.array_equal(before, x[:, 4])
            and np.array_equal(change, (columns == 1) & (offset == 0))
            and np.all(before[change] == 8)
            and np.all(capacity[change] == 16),
            "different allocation repair",
        )
        seen += int(change.sum())
        yield values, expert, length, low, word
    need(seen == 512, "incomplete allocation repair")


def rejected(program):
    invalid, _, _, _, _ = next(frozen._domain())
    invalid = invalid[invalid[:, 4] < 16]
    need(
        len(invalid) == 512 and np.all(invalid[:, 4] == 8), "wrong negative allocation"
    )
    for row in invalid:
        try:
            vm.execute(program, row.reshape(1, 5))
        except ValueError as exc:
            need(
                str(exc) == "unverified CPU experiment (wrong shape)",
                "wrong allocation diagnosis",
            )
        else:
            raise ValueError("one-token prefill cannot enter this J8 branch")
    return len(invalid)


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
    impossible = rejected(program)
    sums = [0] * 6
    logs = []
    for x, expert, length, low, word in domain():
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
        "rejected_single_token": impossible,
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
