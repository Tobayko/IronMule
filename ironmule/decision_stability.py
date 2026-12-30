"""Diagnostic ablations on held action outcomes. Never a source of policy rights."""

from statistics import mean

from .decision_training import choice, require


def fixed_action(training):
    """Fit one context-free action, with equal weight per physical group."""
    groups = {}
    seen = set()
    for key, group, _, rewards in training:
        require(key not in seen and group and key)
        seen.add(key)
        choice(rewards)
        groups.setdefault(group, []).append(rewards)
    require(len(groups) >= 2)

    def center(vectors):
        return tuple(map(mean, zip(*vectors, strict=True)))

    return choice(center([center(group) for group in groups.values()]))


def diagnose(training, held, decisions, control):
    """Report fragility of a contrast. The held outcomes never pick a new rule."""
    anchor = fixed_action(training)
    used = {r[0] for r in training}
    prior = {r[1] for r in training}
    width = len(training[0][-1])
    groups = {}
    actions = set()
    misses = []
    tied = 0
    for (key, group, _, rewards), a, b in zip(held, decisions, control, strict=True):
        require(group and key and group not in prior and key not in used)
        used.add(key)
        best = choice(rewards)
        require(
            len(rewards) == width
            and all(type(i) is int and 0 <= i < width for i in (a, b))
        )
        tied += rewards.count(rewards[best]) > 1
        actions.add(a)
        effects = (rewards[a] - rewards[b], rewards[a] - rewards[anchor])
        groups.setdefault(group, []).append(effects)
        if rewards[a] != rewards[best] or rewards[b] != rewards[best]:
            misses.append(
                {
                    "key": key,
                    "winner": best,
                    "decision": a,
                    "alternative": b,
                    "chosen_gap": str(rewards[best] - rewards[a]),
                    "alternative_gap": str(rewards[best] - rewards[b]),
                }
            )
    require(len(groups) >= 2)

    def contrast(index):
        effects = [mean(e[index] for e in rows) for rows in groups.values()]
        total = sum(effects)
        leave_out = [(total - x) / (len(groups) - 1) for x in effects]
        return {
            "gain": str(mean(effects)),
            "leave_out": list(map(str, leave_out)),
            "positive": sum(x > 0 for x in effects),
            "negative": sum(x < 0 for x in effects),
            "unchanged": effects.count(0),
            "survives_every_omission": min(leave_out) > 0,
        }

    other, constant = contrast(0), contrast(1)
    collapsed = actions == {anchor}
    if collapsed:
        next_step = "require_context_switch_against_frozen_action"
    elif not all(c["survives_every_omission"] for c in (other, constant)):
        next_step = "localize_unstable_group_effect"
    else:
        next_step = "require_external_replication"
    return {
        "control": other,
        "constant": constant,
        "constant_action": anchor,
        "constant_equivalent": collapsed,
        "tied": tied,
        "errors": misses,
        "groups": len(groups),
        "next": next_step,
        "post_hoc": True,
        "rank_change": False,
        "adopt": False,
    }
