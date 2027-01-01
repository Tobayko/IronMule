"""Independently replay hybrid verification from completed greedy traces.

The simulator can attribute dispatches and count saved calls for a different
lookup rule under the *assumption* that its greedy outputs stay identical.
Only the real target can test that assumption. No timing is simulated.
"""

from __future__ import annotations

from .recurrent_panel import require


def suffix(history, match, depth):
    # Independent linear scan, deliberately no serving-side index.
    if len(history) <= match or depth <= 0:
        return []
    for end in range(len(history) - 1, match - 1, -1):
        if history[end - match:end] == history[-match:]:
            return history[end:end + depth]
    return []


def anchored(source, accepted, prior, match):
    """Linear search from observed output. Do not import the proposer or its index."""
    end, before = prior
    if end:
        moved = end + len(accepted) - before
        if moved < len(source) and source[end:moved] == accepted[before:]:
            return moved, len(accepted)
    for k in (match, 2 * match):
        if len(accepted) < k:
            break
        hits = [i for i in range(k, len(source)) if source[i - k:i] == accepted[-k:]]
        if len(hits) == 1:
            return hits[0], len(accepted)
        if not hits:
            break
    return 0, 0


def cuts(pairs, inputs, policy):
    """Enumerate possible segmentations independently, at most eight pairs."""
    if not policy:
        return {}
    require(len(pairs) <= 8 and policy["mode"] in ("repeat", "share"), "prefix policy")

    def candidates(i):
        if i >= len(pairs):
            yield (0, 0, ())
            return
        yield from candidates(i + 1)
        start = pairs[i][0][0]
        for j in range(i + 1, len(pairs) + 1):
            region = [row for group in pairs[i:j] for row in group]
            if [x[0] for x in region] != list(range(start, start + len(region))):
                break
            data = [inputs[k] for _, k in region]
            size = len(data[0])
            if any(len(x) != size for x in data):
                break
            end = min(size - 2, 512 // len(region))
            cut = next((k for k in range(end) if len({r[k] for r in data}) > 1), end)
            saved = (cut - policy["copy_rows"]) * (len(region) - 1) - policy["launch_rows"]
            if cut >= 2 and saved > 0:
                for gain, count, rest in candidates(j):
                    yield saved + gain, count - 1, ((i, (j, cut)), *rest)

    return dict(max(candidates(0), key=lambda x: x[:2])[2])


def replay(inputs, answers, limits, lead, design, depth, match, stops=(), *, policy=None):
    """Recover every native call shape, correction and slot from its own history."""
    n = len(inputs)
    require(len(answers) == len(limits) == n and 0 <= lead < n <= design["slots"], "input width")
    require(all(1 < len(ids) < design["seq_ctx"] and 0 < len(out) <= budget
                for ids, out, budget in zip(inputs, answers, limits, strict=True)), "teacher lengths")
    active = {}
    pending = list(range(lead or n))
    blocked = set()
    seen = [0] * n
    positions = [(0, 0)] * n
    first = [-1] * n
    last = [-1] * n
    events = []
    stats = {"steps": 0, "proposed": 0, "accepted": 0, "rollbacks": 0, "paused": 0}
    calls = []
    dimensions = []
    steps = groups = 0
    release = None
    while pending or active or lead:
        steps += 1
        require(steps <= sum(map(len, answers)), "non-progressing replay")
        if lead and all(seen[:lead]):
            pending.extend(range(lead, n))
            lead = 0
            release = len(calls)

        budget = design["seq_ctx"]
        fresh = []
        free = [s for s in range(design["slots"]) if s not in active]
        for j in sorted(pending, key=lambda x: len(inputs[x])):
            if len(inputs[j]) > budget:
                break
            fresh.append((free.pop(0), j))
            pending.remove(j)
            budget -= len(inputs[j])
        require(fresh or active, "empty replay step")
        # Paired reduction trial. Adjacent equal cold prompts precede
        # singletons. The first unmatched prompt fills the ordinary step.
        single, pairs = [], []
        i = 0
        while i < len(fresh):
            slot, j = fresh[i]
            length = len(inputs[j])
            if (i + 1 < len(fresh) and fresh[i + 1][0] == slot + 1
                    and len(inputs[fresh[i + 1][1]]) == length):
                pairs.append(fresh[i:i + 2])
                i += 2
            else:
                single.append(j)
                i += 1
        regions = cuts(pairs, inputs, policy)
        upto = cut = 0
        for index, pair in enumerate(pairs):
            size = len(inputs[pair[0][1]])
            if index in regions:
                upto, cut = regions[index]
                width = (upto - index) * 2
                copies = width - 1 if policy["mode"] == "share" else 0
                events.append({"source": pair[0][0], "width": width, "prefix": cut, "prompt": size,
                               "copies": copies, "saved_rows": cut * copies})
                calls.append([cut * (width - copies), 0])
                dimensions.append([width - copies, cut])
            for _, j in pair:
                first[j] = last[j] = len(calls)
            calls.append([(size - (cut if index < upto else 0)) * 2, 2])
            dimensions.append([2, calls[-1][0] // 2])
            groups += 1
        if not active and single:
            single = single[1:] + single[:1]
        for j in single:
            first[j] = last[j] = len(calls)
            calls.append([len(inputs[j]), 1])
            dimensions.append([1, len(inputs[j])])

        if active:
            jobs = [active[s] for s in sorted(active)]
            width = len(jobs)
            k = min(depth, design["max_rows"] // width - 1)
            if (fresh or pending or blocked.intersection(jobs)
                    or max(active) - min(active) + 1 != width):
                k = 0
            guesses = {}
            if k:
                for j in jobs:
                    k = min(k, limits[j] - seen[j] - 1, design["seq_ctx"] - len(inputs[j]) - seen[j])
                    if design.get("anchored"):
                        positions[j] = anchored(inputs[j], answers[j][:seen[j]], positions[j], match)
                        pos = positions[j][0]
                        guesses[j] = inputs[j][pos:pos + k] if pos else []
                    else:
                        guesses[j] = suffix(inputs[j] + answers[j][:seen[j]], match, k)
                    k = min(k, len(guesses[j]))
                    k = next((i for i, t in enumerate(guesses[j][:k]) if t in stops), k)
                    if not k:
                        break
            require(k >= 0, "negative verification depth")
            rows = width * (k + 1)
            calls.append([rows, rows])
            dimensions.append([width, k + 1])
            stats["steps"] += int(k > 0)
            stats["proposed"] += width * k
            for j in jobs:
                last[j] = len(calls) - 1
                hits = 0
                remaining = answers[j][seen[j]:]
                while hits < min(k, len(remaining)) and guesses[j][hits] == remaining[hits]:
                    hits += 1
                if k and not hits:
                    stats["paused"] += 1
                    blocked.add(j)
                # If a candidate speculates across EOS, the unobserved
                # suffix cannot be certified from emitted tokens.
                require(hits == k or hits < len(remaining), "unobservable suffix after stop")
                stats["rollbacks"] += int(hits < k)
                stats["accepted"] += hits
                seen[j] += min(hits + 1, len(remaining))
        for slot, j in fresh:
            active[slot] = j
            seen[j] += 1
        active = {s: j for s, j in active.items() if seen[j] < len(answers[j])}
    require(seen == list(map(len, answers)), "incomplete replay")
    return {"shapes": calls, "engine_steps": steps, "groups": groups, "prefix": events, "first": first, "last": last,
            "release": release, "verification": stats, "dimensions": dimensions}
