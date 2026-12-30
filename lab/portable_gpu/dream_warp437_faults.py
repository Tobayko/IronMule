"""Semantic counterexamples for the disassembled transport, never executable code.

Alter the decoded operands after all digest checks, including invalid
control flow, epilogue masks, and a valid carrier from the wrong producer.
To test many store faults cheaply restart at a verified post-K snapshot.
Do not score parser crashes as successful rejections.
"""

from copy import deepcopy

from . import dream_warp436_audit as audit
from .dream_match import need

m = audit.m
links = audit.links


def replace(code, i, column, value):
    out = code.copy()
    p, op, args = out[i]
    terms = args.copy()
    if column is None:
        p = value
    else:
        terms[column] = value
    out[i] = (p, op, terms)
    need(out[i] != code[i], "inert counterexample")
    return out


def _reject(table, tag, fn):
    need(tag not in table, "duplicate negative test")
    try:
        fn()
    except ValueError as exc:
        reason = str(exc)
        need(
            reason.startswith("unverified CPU experiment (")
            and reason.endswith(")")
            and 28 < len(reason) <= 128,
            "unexplained rejection",
        )
        table[tag] = reason
        return
    raise ValueError(f"unnoticed mutation {tag}")


def _first(code, start, op, match=lambda _: True):
    return next(
        i for i in range(start, len(code)) if code[i][1] == op and match(code[i][2])
    )


def _tail(code, body, table):
    original = audit.path.Output(*body, bounded=True)
    view = original.v
    for i in range(view.start):
        original.visit(i, 0)
    for k in range(8):
        for i in range(view.start, view.last):
            original.visit(i, k)

    def run(sequence):
        instance = deepcopy(original)
        instance.v.code = sequence
        return instance.tail()

    need(run(code) > 0, "unverified positive epilogue")

    def check(tag, at, pos, x):
        changed = replace(code, at, pos, x)
        _reject(table, tag, lambda: run(changed))

    start = view.last + 1

    def locate(op, predicate=lambda _: True):
        return _first(code, start, op, predicate)

    select = locate("ISETP.NE.AND", lambda t: t[3] == "0x2")
    check("different_activation", select, 3, "0x3")
    reconverge = locate("BSSY")
    check("unpaired_join", reconverge, 0, "B7")
    first_id = locate("LDS")
    second_id = _first(code, first_id + 1, "LDS")
    check("wrong_id", first_id, 1, code[second_id][2][1])
    check("repeated_id", second_id, 1, code[first_id][2][1])
    check("denominator", locate("FADD.FTZ"), 2, "2")
    first = locate("FMUL.FTZ", lambda t: t[2] == audit.path.LOG2E)
    check("swapped_gate", first, 1, f"R{body[3][0]}")
    check("log2", first, 2, "-1")
    stride = locate("LEA", lambda t: len(t) == 5)
    check("output_pitch", stride, 4, "0x3")
    check("output_base", stride, 3, "c[0x0][0x178]")
    store = locate("STG.E")
    check("wrong_value", store, 1, "RZ")
    check("inactive_store", store, None, "@!PT")
    end = locate("EXIT")
    check("early_exit", end, None, "")
    check("late_exit", end, None, "@!PT")


def challenge(raw, design, arm):
    c, mode, _ = audit.config(raw, design, arm)
    code, row = audit.image(raw, arm, c)
    need(not row["unresolved"], "unresolved baseline")
    _, body = audit.calculation(code, c, mode)
    view = body[0]
    table = {}

    def check(tag, i, pos, value):
        changed = replace(code, i, pos, value)
        _reject(table, tag, lambda: audit.calculation(changed, c, mode))

    def loop(op, test=lambda _: True):
        return _first(code, view.start, op, test)

    check("commit_depth", loop("DEPBAR.LE"), 1, "0x1")
    check("warp_only_barrier", loop(m.BAR), 0, "0x1")
    check("wrong_k", loop("ISETP.NE.AND", lambda t: t[3] == "0x8"), 3, "0x7")
    check("matrix_bias", loop(m.MMA), -1, "R0")
    check(
        "wrong_nibble",
        loop("LOP3.LUT", lambda t: t[2] == "0xf0f0f0f" and t[-2] == "0xc0"),
        2,
        "0x7070707",
    )
    check("factor", loop("HMUL2"), 1, "RZ")
    dot = loop(m.FUSED)
    check("accumulator", dot, 3, code[dot][2][2])
    if mode != "shared_float2":
        first = loop(links.INDEX)
        args = code[first][2]
        other = loop(links.INDEX, lambda t: t[2] != args[2] and t[3] == args[3])
        second = loop(links.INDEX, lambda t: t[2] == args[2] and t[3] != args[3])
        check("shuffle_clamp", first, 4, "0xf")
        check("shuffle_guard", first, None, "@P0")
        check("shuffle_peer", first, 3, code[second][2][3])
        check("shuffle_payload", first, 2, code[other][2][2])
    _tail(code, body, table)
    return table


HISTORY = ("wide", "x", "l", "lx", "lxm", "xm", "xb", "xmb")
HISTORICAL = tuple("sass-" + k + ".z" for k in HISTORY) + tuple(
    "asm-" + k + ".json" for k in HISTORY if k != "wide"
)


def previous_addresses(raw):
    """Recheck every previously closed V421 pointer model under the corrected integer rules."""
    prior = audit.policy.parent
    pins = prior.PINS | prior.INPUTS
    from ironmule._experience_store import sha

    need(all(sha(raw[k]) == pins[k] for k in HISTORICAL), "old SASS changed")
    old = audit.get(raw, "attest421")["study"]["address_models"]
    need(set(old) == set(HISTORY), "partial historical panel")
    active = audit.get(raw, "policy417")["cases"]
    reviewed = {}
    for arm in HISTORY:
        data = (
            audit.get(raw, "images294")["images"]["wide"]
            if arm == "wide"
            else audit.get(raw, "asm-" + arm)["image"]
        )
        code = m.parse(audit.plain(raw["sass-" + arm + ".z"]), data)
        cfg = (
            active[arm]
            if arm in active
            else audit.prior.cross.review.planner.treatment(arm)
        )
        model = audit.path.IntegerReplay(audit.memory.Slice(code), cfg)
        revised = model.run()
        audit.same(revised, old[arm])
        reviewed[arm] = revised
    return reviewed
