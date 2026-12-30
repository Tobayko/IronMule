"""Derive isolated J8 address-update programs from the committed pipeline lesson."""

import json
from functools import lru_cache
from itertools import pairwise

from ironmule import tile_recurrence as synth
from ironmule._experience_store import encode, sha

from . import dream_pipeline440 as base
from . import dream_pipeline448_decision as advice
from .dream_match import need

ROOTS = {
    "lesson449.json": "1d883af2277b1cbd281dd1139a8c7bfb6ef8303ae42db81d238706e30939df84",
    "lesson453.json": "f28f4d34872795e57641d62334acb2a27849a4cfb416afbdb55e4aebfa86c219",
    "lesson458.json": "99c835df9a7bf181930db960a0ac009b5ccd06f228af62ee29021cadefe6a3e9",
}
ANCESTORS = tuple(a for a in base.ARMS if a.startswith("j8") and a[-1] != "1")
MARKER = "IRONMULE_SLOTS459_OFFLINE"
PREFIX = {"paired": "p", "carry_xor": "x", "carry_minus": "s"}
once = base.once


def policy(raw):
    need(all(sha(raw[f]) == pin for f, pin in ROOTS.items()), "wrong study chain")
    ancestors = [json.loads(raw[f]) for f in ROOTS]
    need(
        all(y["prior"] == sha(encode(x)) for x, y in pairwise(ancestors))
        and all(
            x["next"] == "pause" and not x["g2"] and not x["adopt"] for x in ancestors
        ),
        "unverified handover",
    )
    records = ancestors[-1]["report"]
    results = records["primary"][1]
    votes = results["vetoes"]
    need(
        records["suggest_for_engine_only"] is None
        and not records["learning_advantage"]
        and not records["actual_engine_use"]
        and results["total"]["vetoes"] == len(votes) > 0
        and all(
            v["bounds"]["category"] in ("body_charge_blocks", "unresolved")
            for v in votes
        ),
        "prior CPU work not diagnosed",
    )
    earlier = advice.explain(raw)
    need(encode(earlier) + b"\n" == raw["learning448.json"], "unmatched forecast")
    decision = earlier["decision"]
    need(
        not decision["device_qualified"]
        and decision["pause"]
        and not earlier["adopt"]
        and decision["per_width"]["8"]["question"]
        == "test_constant_slot_two_step_schedule_with_symmetric_control",
        "missing structural reason",
    )
    return {
        "cause": "unresolved",
        "cpu_losses": votes,
        "cpu_suggestion": None,
        "device_prompt": decision["per_width"]["8"],
        "other_shape": decision["per_width"]["16"]["question"],
        "observed_scope": ancestors[0]["report"]["paired_55"],
        "physical_transfer": None,
        "performance_prediction": None,
        "performance_labels": 0,
        "launch_authorized": False,
        "adopt": False,
        "g2": False,
        "usd": 0,
    }


@lru_cache(maxsize=1)
def _collection():
    repeat = synth.common(tuple(base.path(a) for a in ANCESTORS))
    collection = []
    for parent in ANCESTORS:
        local = base.path(parent)
        programs, _ = synth.synthesize(local, repeat)
        collection.extend((PREFIX[x.mode] + parent, x) for x in programs)
    need(len(collection) == len(dict(collection)) == 16, "wrong design")
    return tuple(collection)


ARMS = tuple(x for x, _ in _collection())


def ancestor(arm):
    need(type(arm) is str and arm in ARMS, "unregistered transformation")
    return arm[1:]


def path(arm):
    return base.path(ancestor(arm))


def name(arm):
    ancestor(arm)
    return "im_slots459_" + arm


def symbol(arm):
    parent = ancestor(arm)
    old = base.name(parent)
    new = name(arm)
    return once(base.symbol(parent), str(len(old)) + old, str(len(new)) + new)


def recipe(raw):
    background = policy(raw)
    schedule = {}
    trials = {}
    for parent in ANCESTORS:
        p = base.path(parent)
        terms, report = synth.synthesize(p, 2)
        schedule[parent] = report
        for program in terms:
            which = PREFIX[program.mode] + parent
            trials[which] = {
                "parent": parent,
                "treatment": program.verify(p),
                "symbol": symbol(which),
                "symmetric_control": "p" + parent[:-1] + "0",
                "allocation": p.allocation,
            }
    need(tuple(trials) == ARMS, "missing study")
    return {
        "context": background,
        "search": schedule,
        "arms": trials,
        "order": list(ARMS),
        "parent": sha(raw["learning448.json"]),
        "address_only": True,
        "proposals": len(trials),
        "root": sha(raw["lesson458.json"]),
    }


def expression(program):
    need(type(program) is synth.Program and len(program.change) == 1, "unknown circuit")
    (op,) = program.change
    literal = str(op.word) + "u"
    if op.op == "xor" and not op.left:
        return "(cursor459 ^ " + literal + ")"
    need(op.op == "minus" and op.left, "unsupported expression")
    return "(" + literal + " - cursor459)"


def arguments(arm):
    mode = dict(_collection())[arm]
    p = path(arm)
    mode.verify(p)
    if mode.change:
        return (("cursor459", "next459"),)
    return tuple(
        (str(word), str(mode.origins[(offset + 1) % mode.unroll]))
        for offset, word in enumerate(mode.origins)
    )


def split(code):
    pos = code.index(base.REPEAT, code.index("#undef IM275_FN"))
    stop = code.index("    }\n\n    if (fixup)", pos)
    return code[pos : stop + 5], code[pos + len(base.REPEAT) : stop]


def lower(source, arm):
    """Emit the checked period, prefetch address and final guard as one change."""
    mode = dict(_collection())[arm]
    original = ancestor(arm)
    prior = base.name(original)
    p = path(arm)
    need(type(source) is bytes and source.isascii(), "invalid precursor")
    before = source.decode("ascii")
    need(
        before.count(prior) == 2
        and before.count(base.MARKER) == 2
        and before.count("live, 0, row_stride);") == 1
        and before.count("row_stride == 8,") == 1
        and before.count("    im275_process<") == 1
        and "cursor459" not in before
        and "index459" not in before,
        "caller does not guarantee eight full K blocks",
    )
    prior_block, template = split(before)
    read = "span440*" + ("(kb0 & 1)" if p.local.slots == 2 else "0")
    lead = "span440*((kb0+1)&1)"
    need(
        template.count(read) == 1
        and template.count(lead) == int(p.prefetched)
        and template.count("if (kb0 + 1 < kb0_stop)") == int(p.prefetched)
        and template.count("cp.async.wait_group 0;") == 1,
        "unknown loop",
    )
    out = ""
    if mode.change:
        out += "    unsigned cursor459=0;\n"
    out += (
        "#pragma unroll 1\n    for (int index459=kb0_start; index459<kb0_stop; index459+="
        + str(mode.unroll)
        + "*blocks_per_iter) {\n"
    )
    if mode.change:
        out += "        const unsigned next459=" + expression(mode) + ";\n"
    for index, (current, nxt) in enumerate(arguments(arm)):
        fragment = once(template, read, current)
        if p.prefetched:
            fragment = once(fragment, lead, nxt)
        out += (
            "        {\n        const int kb0=index459+"
            + str(index)
            + ";"
            + fragment
            + "        }\n"
        )
    if mode.change:
        out += "        cursor459=next459;\n"
    out += "    }"
    result = once(before, prior_block, out)
    result = once(result, "    constexpr int span440=" + str(mode.stride) + ";\n", "")
    result = result.replace(prior, name(arm)).replace(base.MARKER, MARKER)
    need(
        "span440" not in result
        and result.count(name(arm)) == 2
        and result.count("cp.async.wait_group 0;") == mode.unroll
        and result.count("im440_issue(") == 1 + mode.unroll + int(p.prefetched),
        "incomplete lowering",
    )
    return result.encode("ascii")
