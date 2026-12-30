"""Carry forward every registered fault and directly challenge three width limits.

A fault touching the changed operand must be preserved verbatim. All others
must differ from their clean image at exactly the same bits as before.
"""

from ironmule._experience_store import encode, sha

from . import dream_nibble528_faults as reference
from . import dream_occupancy647_views as views
from .dream_match import need

ir = views.ir
TRIAL = "678dbe842e5c94bdb6538902a1d7e13a4952e4adbbe54dae781deda061adeed9"
VETO = "dce4001f360dbca57b4c5727b14667c06087268f04eb8ef488d95b280803f7f0"
WIDTH_SITE = 47


def difference(old, new):
    need(type(old) is type(new) is bytes and 0 < len(old) == len(new), "truncated view")
    if old == new:
        return None
    diff = int.from_bytes(old, "little") ^ int.from_bytes(new, "little")
    i = ((diff & -diff).bit_length() - 1) // 8
    need((diff >> (8 * i)) < 256, "multiple changed bytes")
    return i


def relocate(before, after, attack, touches):
    need(
        type(attack) is bytes
        and len(attack) == len(before)
        and attack != before
        and type(touches) is bool,
        "inactive control",
    )
    i = difference(before, after)
    if i is None:
        need(not touches, "missing control site")
        return attack
    need(i % 2 == 0 and i + 2 <= len(before), "unaligned U16 operand")
    if touches:
        need(
            before[i : i + 2] == (522).to_bytes(2, "little")
            and after[i : i + 2] == (521).to_bytes(2, "little")
            and int.from_bytes(attack[i : i + 2], "little") in (328, 517)
            and attack[:i] == before[:i]
            and attack[i + 2 :] == before[i + 2 :],
            "altered cutoff control",
        )
        return attack
    need(attack[i : i + 2] == before[i : i + 2], "ambiguous injection")
    updated = attack[:i] + after[i : i + 1] + attack[i + 1 :]
    need(difference(attack, updated) == i and updated != after, "lost counterexample")
    return updated


def threshold(page, value):
    p = page.program
    record = list(p.row(WIDTH_SITE))
    need(
        page.kind in ("fold", "single")
        and p.entries[WIDTH_SITE] == "Uge"
        and page.physical[WIDTH_SITE] == 1038
        and record[4:8] == [321, 2, 521, 327]
        and p.constants[9] == 4
        and type(value) is int
        and value in (2, 3, 6)
        and value in p.constants,
        "incorrect range control",
    )
    record[6] = ir.si.REGISTERS + p.constants.index(value)
    op = ir.si.INST
    off = len(p.code) - (len(p.entries) - WIDTH_SITE) * op.size
    result = bytearray(p.code)
    op.pack_into(result, off, *record)
    need(
        difference(p.code, bytes(result)) in range(off, off + op.size),
        "ineffective control",
    )
    return bytes(result)


def reissued(name, old, new, before, after, offset):
    """Check new invocations of the original generator against registered deltas."""
    if name.startswith(("uppermask", "inverse")):
        d = 8
    elif name == "truncated":
        d = -1
    elif name == "long":
        d = 1
    else:
        d = 0
    need(
        len(before) == len(after) == len(old) + d and len(old) == len(new),
        "changed fault extent",
    )
    delta = difference(before, after)
    if offset is None:
        need(delta is None and old == new, "unrelated pair fault")
    else:
        at = offset + (8 if d == 8 else 0)
        need(
            delta == at
            and before[at : at + 2] == old[offset : offset + 2]
            and after[at : at + 2] == new[offset : offset + 2],
            "fault no longer isolates the same operand",
        )
    return after


def controls_for(pages):
    items = {}
    for k, page in pages.items():
        for label, obj, claim, pc in reference.mutations(page, ir.core.changes(page)):
            need(k + label not in items, "repeated error control")
            items[k + label] = (k, claim, obj, pc)
    need(len(items) == 3 * 116, "incomplete regenerated controls")
    return items


def inherit(registered, veto, previous, images, controls):
    need(
        sha(encode(registered) + b"\n") == TRIAL
        and sha(encode(veto) + b"\n") == VETO
        and veto["mutants"] == veto["detected"] == 444
        and len(controls) == 447
        and set(previous) == set(images) == set(ir.PINS)
        and registered["order"] == list(controls)
        and all(sha(previous[k].program.code) == ir.PINS[k] for k in previous),
        "different sensitivity panel",
    )
    offsets = {
        k: difference(previous[k].program.code, images[k].program.code) for k in images
    }
    need(
        offsets["pair"] is None
        and all(offsets[k] is not None for k in ("single", "fold"))
        and all(
            threshold(images[k], 2) == previous[k].program.code
            for k in ("single", "fold")
        ),
        "unverified width delta",
    )
    plans = {}
    amended = controls_for(images)
    need(set(amended).issubset(controls), "different intervention names")
    for name, (kind, claim, data, pc) in controls.items():
        anchor = registered["interventions"][name]
        original = previous[kind].program.code
        current = images[kind].program.code
        need(
            anchor == {"image": sha(data), "claim": claim, "pc": pc, "kind": kind}
            and (claim == "identical")
            == name.startswith("clean")
            == (data == original),
            "different recorded fault",
        )
        if data == original:
            body = current
        elif name in amended:
            owner, reason, changed, position = amended[name]
            need(
                (owner, reason, position) == (kind, claim, pc), "moved sensitivity test"
            )
            body = reissued(
                name.removeprefix(kind), original, current, data, changed, offsets[kind]
            )
        else:
            body = relocate(original, current, data, name == kind + "widthcutoff")
        plans[name] = (kind, claim, body, pc)
    for k, target in (("fold", 2), ("fold", 3), ("single", 6)):
        plans[k + "bound" + str(target)] = (
            k,
            "wrong-width-route",
            threshold(images[k], target),
            WIDTH_SITE,
        )
    need(
        len(plans) == len({sha(obj) for _, _, obj, _ in plans.values()}) == 450
        and list(plans)[:3] == ["cleansingle", "cleanpair", "cleanfold"],
        "duplicate or lost challenge",
    )
    return plans
