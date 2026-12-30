"""Plan bounded cold CPU interventions from matched greedy response traces.

Only the declared request grouping and the partition of the final decode
can vary. Moving a sibling to make an experiment possible is an explicit
control. All records are inert and do not change the live scheduler.
"""

from .arrival_plan import layout
from .trial_history import digest, integer, require

ORDERS = ("A", "B", "AA", "B", "A", "AA")


def discordant(left, right):
    """Match by original request and input digest. Keep *every* changed output."""
    require(type(left) is type(right) is list and 2 <= len(left) == len(right) <= 16)
    seen = set()
    changed = []
    for j, (a, b) in enumerate(zip(left, right, strict=True)):
        for row in (a, b):
            require(type(row) is dict and set(row) == {"input", "tokens", "logits"})
            require(
                digest(row["input"])
                and type(row["logits"]) is list
                and len(row["logits"]) == 2
                and all(digest(x) for x in row["logits"])
            )
            require(
                type(row["tokens"]) is list
                and len(row["tokens"]) == 2
                and all(integer(x, 0, 248319) for x in row["tokens"])
            )
        require(a["input"] == b["input"] and a["input"] not in seen)
        seen.add(a["input"])
        for t, (x, y) in enumerate(zip(a["tokens"], b["tokens"], strict=True)):
            if x != y:
                require(a["logits"][t] != b["logits"][t])
                changed.append({"client": j, "token": t, "left": x, "right": y})
    return changed


def _groups(sizes, first, client):
    calls = list(layout(sizes, first))
    require(integer(client, 0, len(sizes) - 1))
    scheduled = [c for phase, c, _ in calls if phase == "decode"]
    order = [x for group in scheduled for x in group]
    slots = [order.index(i) for i in range(len(order))]
    prompt = [[slots[i] for i in c] for phase, c, _ in calls if phase == "prefill"]
    s = slots[client]
    old = next(group for group in prompt if s in group)
    if len(old) == 2:
        return order, prompt, prompt, old
    # Prefer the nearest previous sibling in this cohort. Do not join
    # streams across the arrival boundary. Keep all other groups ordered.
    neighbor = next(
        (
            k
            for k in (s - 1, s + 1)
            if 0 <= k < len(order)
            and (s < first) == (k < first)
            and sizes[order[k]] == sizes[client]
        ),
        None,
    )
    if neighbor is None:
        return order, prompt, None, None
    pair = sorted([s, neighbor])
    paired = []
    for g in prompt:
        if s in g:
            paired.append(pair)
        elif g != [neighbor]:
            paired.append([k for k in g if k != neighbor])
    return order, prompt, paired, pair


def interventions(sizes, first, client, *, boundary=None):
    """Cross pair grouping with one fixed decode split when specified.

    The first six positions use the observed decode partition. The next
    six toggle that partition, with the same slots. Extra controls expose
    any preparatory change in order for a formerly solitary prompt.
    """
    order, source, paired, pair = _groups(sizes, first, client)
    n = len(order)
    require(
        boundary is None or (integer(boundary, 2, n - 2) and first in (boundary, n))
    )
    if pair is None:
        return []
    singles = [v for g in paired for v in ([[g[0]], [g[1]]] if g == pair else [g])]
    matched = paired == source
    control, change = (paired, singles) if matched else (singles, paired)
    rows = []

    def add(role, groups, cut):
        blocks = [list(range(cut))]
        if cut < n:
            blocks.append(list(range(cut, n)))
        rows.append(
            {
                "role": role,
                "order": order.copy(),
                "target": client,
                "pair": pair.copy(),
                "prefill": [g.copy() for g in groups],
                "decode": blocks,
            }
        )

    alternate = n if first < n else boundary
    if not matched:
        add("original", source, first)
        if boundary is not None:
            add("decode_only", source, alternate)
            add("original", source, first)
    for cut in [first] if boundary is None else [first, alternate]:
        for role in ORDERS:
            add(role, change if role == "B" else control, cut)
    if not matched:
        add("original", source, first)
    return rows
