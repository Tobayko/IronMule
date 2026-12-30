"""Reconstruct the untreated addresses and fold the next payload displacement."""

from ironmule import expert_displacement as decision
from ironmule._experience_store import encode, sha

from . import dream_address534_prune as prune
from .dream_match import need

parent = prune.original
g = parent.g
MATCHED = "d598351f65636631f5977862c8755dcc73ac7d24777bead22cdb79c6b51b5c62"
BUNDLE = "87e23ef25c17fbdefcd3d83cb7cc9fb0d8178bd4452db1fd046a5602194f85f5"
X = "            const auto *from=p->qs+16*(tid%8);"
READ = """asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(shared), "l"(from) : "memory");"""
CALL = parent.lift.ISSUE[1]
TYPE = "template<int odd537>\n"


def proposal(scores):
    plan = decision.propose(scores, MATCHED)
    need(
        plan["next"] == "share_adjacent_payload_addresses"
        and plan["anchor"] == "2"
        and len(plan["proposals"]) == 2
        and len(plan["principal"]) == 4,
        "misdiagnosed intervention",
    )
    return plan


def lower(source, previous, expr):
    need(
        sha(source) == previous["full"]
        and type(expr) is decision.Displacement
        and expr.legal(144, 16),
        "unknown parent or offset",
    )
    text = source.decode()
    need(
        text.count(parent.START) == 1
        and text.count(CALL) == 2
        and text.count(parent.RELATIVE) == 1
        and text.count(parent.LOOP) == 2
        and TYPE not in text,
        "unexpected copy helper",
    )
    split = text.index(parent.LOOP)
    original = text[
        text.index(parent.START) : text.index(parent.COMMIT, text.index(parent.START))
    ]
    need(
        original.count(READ) == original.count(X) == original.count(parent.ROW) == 1
        and text.index(CALL) < split < text.rindex(CALL),
        "copy site",
    )
    delta = expr.odd - expr.even
    need(delta == 144, "not adjacent")
    anchor = (
        X
        if expr.anchor
        else "            const auto *from=reinterpret_cast<const char *>(p)+16*(tid%8);"
    )
    fetch = READ.replace("[%1]", "[%1+%2]").replace(
        '"l"(from)', f'"l"(from), "n"({expr.even}+odd537*{delta})'
    )
    edits = [
        (parent.ROW, parent.ROW.replace("offset_x+kb0", "offset_x+(kb0-odd537)")),
        *([(X, anchor)] if anchor != X else []),
        (READ, fetch),
    ]
    need(
        original.count(X) == 1 and len(edits) == (2 if expr.anchor else 3),
        "missing payload address",
    )
    updated = original
    for old, new in edits:
        updated = g.CHANGE(updated, old, new)
    first, second = (
        CALL.replace("im480_issue(", f"im480_issue<{i}>(") for i in range(2)
    )
    part = g.CHANGE(text[:split], CALL, first) + g.CHANGE(text[split:], CALL, second)
    revised = g.CHANGE(part, original, TYPE + updated)
    back = updated
    for old, new in reversed(edits):
        back = g.CHANGE(back, new, old)
    restored = g.CHANGE(g.CHANGE(revised, first, CALL), second, CALL)
    restored = g.CHANGE(restored, TYPE + updated, back)
    need(
        restored == text
        and revised.count("cp.async.") == text.count("cp.async.")
        and revised.count("asm volatile(") == text.count("asm volatile(")
        and revised.count("odd537") == 3,
        "not invertible",
    )
    return revised.encode()


def prepare(stock, raw, ancestors, baseline, scores):
    need(sha(encode(baseline) + b"\n") == BUNDLE, "unverified addresses")
    plan = proposal(scores)
    expr, _ = parent.search.synthesize()
    recipe = g.base.compile_steps(raw, False)
    need(
        sha(encode(recipe)) == baseline["recipe"]
        and sha(stock[g.base.INSTANTIATION]) == g.g.UNIT,
        "unrecognized compiler settings",
    )
    groups = {}
    entries = {}
    units = {}
    key = g.base.INSTANTIATION
    for j, item in enumerate(plan["proposals"]):
        group = str(j)
        program = decision.Displacement(*item["record"])
        arms = plan["arms"]
        parts = []
        entries[group] = {}
        for name in arms:
            a, header, pin = ancestors[name]
            previous = baseline["entries"][plan["anchor"]][name]
            control = prune.lower(header, a, pin, int(plan["anchor"]), expr)
            revised = lower(control, previous, program)
            stub = parent.wrap(revised, a).replace(
                "_z495" + a.program.key, "_z533" + a.key
            )
            parts.append(stub)
            entries[group][name] = {
                "full": sha(revised),
                "stub": sha(stub.encode()),
                "previous": previous["full"],
                "name": previous["name"],
            }
        code = g.CHANGE(
            stock[key].decode(), "DECL_MMQ_CASE(GGML_TYPE_Q4_K);", "\n".join(parts)
        )
        need(
            code.count("<<<") == len(arms) == 8
            and all(code.count(x["name"]) == 2 for x in entries[group].values()),
            "unexpected dispatch",
        )
        src = code.encode()
        inputs = stock | {key: src}
        units[group] = {
            "source": sha(src),
            "files": sha(encode({k: sha(v) for k, v in inputs.items()})),
            "arms": arms,
        }
        groups[group] = inputs, recipe
    need(
        len({row["full"] for v in entries.values() for row in v.values()}) == 16,
        "duplicate source",
    )
    return groups, {
        "entries": entries,
        "units": units,
        "previous": BUNDLE,
        "plan": plan,
        "recipe": sha(encode(recipe)),
        "shared_bytes": 18720,
        "toolchain": parent.screen.TOOLCHAIN,
        "device": False,
        "service": False,
        "grant": False,
    }
