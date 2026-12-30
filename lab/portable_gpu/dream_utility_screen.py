"""Block redundant fixed-order acquisition experiments before consulting a holdout.

This compares *sets*, only for a common permutation-invariant ranker in
the archived, fixed observation replay. Live order effects require a separate
experiment. A different set is necessary for this ablation, never sufficient.
"""

from ironmule._experience_store import encode, sha

from . import dream_utility_bounds as bounds

memory = bounds.memory
model = memory.review.model
p, need = memory.p, memory.need
PARENT = "79e22c86491bce32c99a4063995ae7cd90e96c5b1d42fe5b759105657c63e466"


def preflight(train, proposed, reference=model.ALL):
    need(len(train) == 4, "training devices only")
    for policy in (proposed, reference):
        need(
            len(policy) == 6
            and policy[0] == 0
            and all(type(i) is int for i in policy)
            and sorted(policy) == list(model.ALL),
            "invalid ordering",
        )
    # Only training clocks. No direct or HTTP outcomes are needed.
    different = {}
    for budget in model.BUDGETS:
        changed = []
        for card in train:
            need(len(card) == 3, "training panels")
            flags = []
            for b in card:
                prices = b["ms"]
                need(
                    len(prices) == 6
                    and all(
                        type(t) is str
                        and 0 < len(t) < 48
                        and t.count(".") <= 1
                        and t.replace(".", "").isascii()
                        and t.replace(".", "").isdigit()
                        and 0 < model.Decimal(t) < 13_000_000
                        for t in prices
                    ),
                    "bad clocks",
                )
                choices = [
                    set(model.acquire(order, None, [None] * 6, prices, budget)[0])
                    for order in (proposed, reference)
                ]
                flags.append(choices[0] != choices[1])
            changed.append(sum(flags))
        different[budget] = changed
    return {
        "different_sets_per_card": different,
        "reject_duplicate_ablation": not all(any(v) for v in different.values()),
        "training_only": True,
        "forecast_or_live_order_evidence": False,
        **p.plan.DENY,
    }


def inspect(folder):
    data = bounds.inputs.history._json(memory.files(folder)["data.json"])
    train = data["cards"][:4]
    order = model.train(train)["order"]
    return {"order": order, "baseline": list(model.ALL), **preflight(train, order)}


def remember(store, folder):
    with p.locked(store) as db:
        memory.parent(db)
        last = p.plan.record(db, "utility_bounds")
        branch = p.plan.record(db, "utility_branch")
        need(
            last
            and branch
            and sha(encode(last["payload"])) == PARENT
            and last["dependencies"][0] == branch["id"]
            and sha(encode(branch["payload"])) == bounds.PARENT
            and db.read_artifact(last["id"], "bounds.json")
            == encode(bounds.verify(folder)) + b"\n",
            "wrong parent",
        )
        result = inspect(folder)
        need(result["reject_duplicate_ablation"], "inconsistent training preflight")
        payload = {
            **result,
            "parent": PARENT,
            "post_hoc": True,
            "selection_prior": None,
            "keep_dispatch_checks": branch["payload"]["keep_dispatch_checks"],
            "next": "require_distinct_affordable_sets_and_unseen_devices",
        }
        p.plan.save(
            db,
            "utility_screen",
            p.scope("utility_screen", "utility_bounds", "utility_model"),
            payload,
            [last["id"], branch["id"]],
        )
        return payload
