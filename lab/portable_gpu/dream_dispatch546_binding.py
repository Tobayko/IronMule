"""Bind the equality test to the allocated physical registers, never a guess.

The compiler can move the route register without changing the decision.
Recover its two operands independently of the verifier's C++ source. Cross
check all code/expert pairs, each single-bit corruption, all fallback rows
and the inactive branch before changing the observer.
"""

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_address544_host as host
from . import dream_address544_ir as ir
from .dream_match import need

machine = ir.old.prefix


def observe(dispatch):
    x = np.arange(256 * 17, dtype=machine.UINT)
    expert = x % 256
    code = x // 256
    word = (8191 - x) * 8192 + x
    low = np.where(code > 8, 8, 0)
    high = np.where(code > 8, code, 8)
    inputs = np.column_stack(
        ((expert + 1) % 256, low, high, word, np.full_like(x, 16))
    ).astype(machine.UINT)
    result = machine.execute(dispatch, inputs)
    need(
        np.array_equal(result["expert"], expert)
        and np.array_equal(result["decision"], code)
        and np.array_equal(
            result["pc"], np.where(code == 0, -1, len(dispatch.operations))
        )
        and not result["legacy"].any(),
        "corrupted dispatch",
    )
    broken = np.repeat(inputs, 32, axis=0)
    broken[:, 3] ^= np.tile(
        np.left_shift(np.uint32(1), np.arange(32, dtype=machine.UINT)), len(x)
    )
    refused = machine.execute(dispatch, broken)
    need(
        np.all(refused["pc"] == -2) and not refused["legacy"].any(),
        "corrupt route accepted",
    )
    legacy = inputs[:256].copy()
    legacy[:, 3] = 0
    clear = machine.execute(dispatch, legacy)
    need(
        np.array_equal(clear["expert"], legacy[:, 0])
        and not clear["decision"].any()
        and np.all(clear["pc"] == -1)
        and clear["legacy"].all(),
        "unverified legacy",
    )
    empty = inputs.copy()
    empty[:, 2] = empty[:, 1]
    bypass = machine.execute(dispatch, empty)
    need(np.all(bypass["pc"] == -3) and not bypass["legacy"].any(), "empty tile")
    return {
        "valid": len(x),
        "legacy": len(legacy),
        "empty": len(empty),
        "traps": len(broken),
        "answers": sha(
            b"".join(
                result[k].astype(machine.UINT).tobytes() for k in ("expert", "decision")
            )
        ),
    }


def binding(rows):
    dispatch = machine.decode(rows)
    operands = (dispatch.decision, dispatch.expert)
    need(
        len(dispatch.operations) == ir.STOP
        and len(set(operands)) == 2
        and all(machine.REG.fullmatch(s) for s in operands),
        "undecoded physical route",
    )
    decision, expert = (int(r[1:]) for r in operands)
    need(
        all(0 <= reg < ir.full.TARGETS[ir.KEY][1] for reg in (decision, expert))
        and rows[ir.STOP - 2]
        == ("", "ISETP.NE.AND", ["P0", "PT", dispatch.decision, "RZ", "PT"]),
        "unbound decision",
    )
    return {
        "decision": decision,
        "expert": expert,
        "at": ir.STOP - 1,
        "prefix": sha(encode(dispatch.operations)),
        **observe(dispatch),
    }


def guard(pc, decision, expert):
    return f'check(pc[t]=={pc} && get({decision},t)==code493 && get({expert},t)==U(expert),"wrong-route");'


def build(a, raw, record, receipt, ptx):
    rows = ir.instructions(a, raw, record, receipt, ptx)
    proof = binding(rows)
    old = host.sources()
    text = old["main.cpp"].decode("ascii")
    before = guard(40, 92, 7)
    after = guard(proof["at"], proof["decision"], proof["expert"])
    need(
        text.count(before)
        == text.count('"wrong-route"')
        == text.count("if(used_page && current==40)")
        == 1
        and before != after
        and proof["at"] == 40,
        "observer drift",
    )
    new = host.parent.change(text, before, after)
    need(
        host.parent.change(new, after, before) == text
        and new.count('"wrong-route"') == 1,
        "detached route",
    )
    return old | {"main.cpp": new.encode("ascii")}, proof
