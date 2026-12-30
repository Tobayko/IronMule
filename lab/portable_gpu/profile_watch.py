"""Regrade the J=8 and J=16 MMQ host counters in paired 35B service trials.

The counters include graph capture submissions. They exclude CUDA graph
replays. A positive delta only proves that the target was submitted by the host.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations, product
from typing import NamedTuple

from ironmule._experience_store import DIGEST, encode, sha

from . import paired_35b

VERSION = "j8-j16-fixed-v1"
SHORT_VERSION = "j8-j16-short-v1"
WAKE_VERSION = "j8-j16-wake-v1"
BEFORE_VERSION = "j8-j16-before-v1"
BEFORE = "fifo-before-v1"
PREFIX_VERSION = "j8-j16-prefix-v1"
PREFIX = "paired-prefix-v1"
PREFIX_HEADER = "aa54ef8e9fcfb202e04931825b7b6fc6d277d6179be6a5ca5ed14427981597b3"
PREFIX_BUILD = "1277a374304c1e34d148e10a1a3bb8ed3dc3110ac24118cb1355949fc030cdda"
# Independent of the proposal code and the worker's environment.
LIVE_VERSION = "j8-j16-live-y-v1"
LIVE_HEADER = "166dd96da88fb6f96211ea521f80f00c1a9a0c38d320f473b641ad3c1b9e23ca"
LIVE_BUILD = "515aa82af3ddbad14a806b84c39b9212c4e7702abe58d700ce8956c91c3dea31"
LIVE_PAIR_BUILD = "6b9201e2ccfa9224c77d534b66eb3da4209a46f1ab626fbe626d66e7513c9244"
LIVE_MARKER = "bdd77d9f71154c8b0dce5b3236ff769483347d135b8637007275aa967ae0f1e6"
LIVE_ROWS = (62, 110, 31, 26, 55, 60, 35, 30, 27, 52, 29)
LIVE_TICKET = "profile_mmq_ticket"
LIVE_PANEL = "profile_mmq_marker"
ROW_FIELD = "profile_mmq_rows"
PREVIOUS_LIVE = (
    "2e1796fc328ecb575f203ffc969e5a9e965eea326b725df42d12217e571ef506",
    "7f0db1f6ee4aa474e5a66ffe6a593fb0c58a3484516b215c8d9e6f0813b1b0b9",
)
PREVIOUS_BEFORE = (
    "b2ff4dde4f4e10e53b56741174fa8cc48088c5debd481917141c4b6bd96f9c3b",
    "8cf6201d9445a08292502bd87fe5815171ec01cfbb7984d97dc8fd2ca004776a",
)
PREVIOUS_WAKE = (
    "57a5097d34c17e1beda2216443e9d06dc9642158bf010fc6502d7cc0edc73ed0",
    "6c07ea397edf1ef7cbb3af10d49bc552653d533527613363cc66501ef073a01a",
)
FIFO_WAKE = "fifo-wake-v1"
WAKE_COST_SHA = "95a850e820bb8185d2c97cb103e084d0a1f8a1433aace2b0b0272ea115b5483a"
PREVIOUS_SHORT = (
    "a1262a08aeb33060ba8f726ad9394f4a21215177de7c514373a093c2c4729d50",
    "37ad9962c9884fef2523b1641cee6eb5b0b2d95702312602409a69d5c9e793e8",
    "54c19483cda6b36e523b3b1a6a9e4f242821be008bbc4c76747e8fed6ff7997b",
    "627ab68868f56c5c18d8c689269ab6977a328c3eef4c7fd6855631c08359e2d1",
)
SHORT_WAVE = "short-first-v1"
HEADER = "98d01cfee900d0e5ed0d1196c7dbbef865d7b6611a77eaf419373d574535f330"
BUILD = "c51ca9f072050f994bd3164b90c65a95db1db2e6b9b25aa84bb54d9dcd6fbac6"
PAIR_BUILD = "c1c9ad2f91791e1e9c1c5ba5abb945689f646fa20fa7ce83a62f72ecc6fddda4"
PRIOR = "a20b4443df3bb15817da7831a34ed0dd709141bf797596228a78dd9e58d5c57d"
REPEAT = "38f61415ebf083add432a86284d257cb9733496bd9d19332b6ef2e6c0e26de1d"
THIRD = "1287e0b219126094377ca840b8376f1d64d839d74fbf62f7a829bf9ff734da7f"
V24 = "a610e2419c98de2c80eee73542bea55795e8e629761f4bd3b0b97c69a99e5cc7"
V24_HEADER = "d137d31931bd1447209cc2dcc87a62212d8e4e72525db2e5c63402e15762846f"
STALE = (PRIOR, REPEAT, THIRD, V24)
V25 = ("b3b894b7e148d7e4a1435564a2b1cf189ced0cb25fde855112a300bb98912f8d",
       "c07139cd7f0466a669908e359c61c9d417f248a30fa561a550bb76486462acab")
PANEL_FIELD = "profile_mmq_panel"
FIELD = "profile_mmq_calls"
DIGEST_FIELD = "profile_mmq_sha256"
PAIR_FIELD = "profile_pair_calls"
PAIR_PANEL = "profile_pair_panel"
REGROUP_FIELD = "profile_pair_regroups"
SHORT_FIELD = "profile_pair_short"
PREFIX_FIELD = "profile_pair_prefix"
LAYERS = 39


class Activation(NamedTuple):
    mixed: list[list[int]]
    paired: list[list[int]]
    inactive_pair: bool


def _live_review(review, receipt, pair):
    if (type(review) is not dict or set(review) != {"version", "ticket", "study", "tip"}
            or review["version"] != "live-y-recheck-v1"):
        raise ValueError("unbound live MMQ review")
    ids = (review["ticket"], review["study"], review["tip"], receipt["device"], receipt["panel"], pair["panel"])
    excluded = STALE + V25 + PREVIOUS_SHORT + PREVIOUS_WAKE + PREVIOUS_BEFORE + PREVIOUS_LIVE
    if (not all(type(v) is str and DIGEST.fullmatch(v) for v in ids)
            or len(set(ids)) != len(ids)
            or set(ids).intersection(("0" * 64, LIVE_MARKER, LIVE_HEADER, LIVE_BUILD, LIVE_PAIR_BUILD, *excluded))):
        raise ValueError("ambiguous or stale live MMQ review")


def assigned(scope):
    runtime = scope.get("runtime")
    if not isinstance(runtime, dict) or {
            "profile_mmq", "profile_pair", "short_wave", "fifo_wake", "wake_costs", "before_send",
            "paired_prefix", "profile_live"}.isdisjoint(runtime):
        return False
    receipt = runtime.get("profile_mmq")
    hardware = scope["hardware"]
    prefix = "paired_prefix" in runtime
    live = "profile_live" in runtime
    if live and (not prefix or hardware.get("arch") != "x86_64"):
        raise ValueError("live MMQ requires a paired prefix on x86_64")
    if (type(receipt) is not dict or set(receipt) != {"version", "header", "build", "panel", "device"}
            or receipt["build"] != (LIVE_BUILD if live else PREFIX_BUILD if prefix else BUILD)
            or not all(type(receipt[k]) is str and DIGEST.fullmatch(receipt[k]) for k in ("panel", "device"))
            or hardware.get("gpu") != "NVIDIA RTX A6000" or hardware.get("cc") != "8.6"
            or receipt["device"] != hardware.get("device_sha256") or "width8" in runtime):
        raise ValueError("invalid MMQ profile receipt")
    short = "short_wave" in runtime
    wake = "fifo_wake" in runtime
    before = "before_send" in runtime
    if prefix and (not before or runtime["paired_prefix"] != PREFIX):
        raise ValueError("unbound paired prefix")
    if before and (runtime["before_send"] != BEFORE or wake or not short):
        raise ValueError("unbound pre-send admission")
    if (wake != ("wake_costs" in runtime) or wake and (
            not short or runtime["fifo_wake"] != FIFO_WAKE
            or sha(encode(runtime["wake_costs"])) != WAKE_COST_SHA)):
        raise ValueError("unbound FIFO wake history")
    if short:
        from ironmule import arrival_policy, mixed_policy

        if (runtime["short_wave"] != SHORT_WAVE or runtime.get("mixed_policy") != mixed_policy.VERSION
                or runtime.get("arrival_policy") != arrival_policy.DRAIN or not arrival_policy.enabled(scope)):
            raise ValueError("invalid short wave protocol")
    if receipt["version"] == "j8-fixed-depth-v1":
        # Read the one archived J=8 experiment without assigning any J=16 credit.
        if short or receipt["header"] != V24_HEADER or receipt["panel"] != V24 or "profile_pair" in runtime:
            raise ValueError("invalid historical MMQ profile receipt")
    else:
        pair = runtime.get("profile_pair")
        excluded = STALE + V25 if short else STALE
        if wake or before:
            excluded += PREVIOUS_SHORT
        if before:
            excluded += PREVIOUS_WAKE
        version = BEFORE_VERSION if before else WAKE_VERSION if wake else SHORT_VERSION if short else VERSION
        if prefix:
            version = LIVE_VERSION if live else PREFIX_VERSION
            excluded += PREVIOUS_BEFORE
        header = LIVE_HEADER if live else PREFIX_HEADER if prefix else HEADER
        if (receipt["version"] != version
                or receipt["header"] != header or receipt["panel"] in excluded
                or type(pair) is not dict or set(pair) != {"build", "panel"}
                or pair["build"] != (LIVE_PAIR_BUILD if live else PAIR_BUILD)
                or type(pair["panel"]) is not str or not DIGEST.fullmatch(pair["panel"])
                or pair["panel"] in excluded or pair["panel"] == receipt["panel"]):
            raise ValueError("invalid dual MMQ profile receipts")
        if live:
            _live_review(runtime["profile_live"], receipt, pair)
    if "strategy" not in scope:
        return False
    plan = scope["strategy"]
    zero = ("triple", "tile", "ordered", "gather") if short else ("triple", "tile")
    if (type(plan) is not dict or any(type(plan.get(k)) is not int or plan[k] for k in zero)
            or before and (type(plan.get("burst")) is not int or plan["burst"] != 1)
            or "layout" in plan):
        raise ValueError("unbound MMQ profile strategy")
    return True


def _regroup_enabled(scope):
    plan = scope["strategy"]
    return "profile_pair" in scope["runtime"] and all(
        type(plan.get(k)) is int and plan[k] == value for k, value in (("burst", 1), ("ordered", 0), ("gather", 0))
    )


def _reading(state, runtime, *, regroup=False):
    prefill = state.get("prefill") or {}
    fields = {k for k in prefill if k.startswith(("profile_mmq", "profile_pair"))}
    if runtime is None:
        if fields:
            raise ValueError("unexpected MMQ profile marker on control")
        return None
    receipt = runtime["profile_mmq"]
    expected = {FIELD, DIGEST_FIELD, PANEL_FIELD}
    if "profile_pair" in runtime:
        expected.update((PAIR_FIELD, PAIR_PANEL))
        if prefill.get(PAIR_PANEL) != runtime["profile_pair"]["panel"]:
            raise ValueError("invalid MMQ profile pair snapshot")
    if regroup:
        expected.add(REGROUP_FIELD)
    if "short_wave" in runtime:
        expected.add(SHORT_FIELD)
    if "paired_prefix" in runtime:
        expected.add(PREFIX_FIELD)
    if "profile_live" in runtime:
        expected.update((LIVE_TICKET, LIVE_PANEL, ROW_FIELD))
        rows = prefill.get(ROW_FIELD)
        if (prefill.get(LIVE_TICKET) != runtime["profile_live"]["ticket"]
                or prefill.get(LIVE_PANEL) != LIVE_MARKER
                or type(rows) is not dict or set(rows) != set(map(str, LIVE_ROWS))
                or any(type(n) is not int or not 0 <= n < 2**63 for n in rows.values())
                or sum(rows.values()) != prefill.get(FIELD)):
            raise ValueError("invalid live MMQ submission snapshot")
    pair = prefill.get(PAIR_FIELD, 0)
    deferrals = prefill.get(REGROUP_FIELD, 0)
    short = prefill.get(SHORT_FIELD, 0)
    prefix = prefill.get(PREFIX_FIELD, 0)
    if (fields != expected or prefill[DIGEST_FIELD] != receipt["header"]
            or prefill[PANEL_FIELD] != receipt["panel"] or "width8_calls" in prefill
            or not {"calls", "prompts", "rows"} <= prefill.keys()
            or "layout_calls" in prefill or "short_mmq_calls" in prefill
            or type(prefill[FIELD]) is not int or not 0 <= prefill[FIELD] < 2**63
            or type(pair) is not int or not 0 <= pair < 2**63
            or type(deferrals) is not int or not 0 <= deferrals < 2**63
            or type(short) is not int or not 0 <= short < 2**63
            or type(prefix) is not int or not 0 <= prefix <= short
            or state["argmax_on_device"] is not True or type(state["fallback"]) is not int or state["fallback"]
            or type(state["compact"]) is not int or not 0 <= state["compact"] < 2**63):
        raise ValueError("invalid MMQ profile snapshot")
    return prefill[FIELD], pair, deferrals, short, prefix


def snapshot(state, scope, name, count):
    """The idle worker has no per-request prefill telemetry before its first reply."""
    active = assigned(scope) and name == "B"
    if count or state.get("prefill"):
        counters = _reading(state, scope["runtime"] if active else None, regroup=active and _regroup_enabled(scope))
        if counters and count <= 2 and counters[2]:
            raise ValueError("unexpected regroup during startup")
        if counters and count <= 2 and counters[3]:
            raise ValueError("unexpected short wave during startup")


def _short_feasible(events, lengths, pairs, rows, deferred, short):
    """Reserve two different singleton lengths in each claimed cold FIFO group.

    Streamed arrivals can take part in the first poll. HTTP array order
    does not establish FIFO order. Each group can start only once.
    """
    from . import wave_watch

    eligible = []
    capacity = 0
    for i, event in enumerate(events):
        first = wave_watch._initial_width(event)
        total = first + event["streamed"]
        capacity += total // 2
        if first <= 2 <= total:
            eligible.append(i)
    if short > len(eligible) or short + pairs > capacity:
        return False
    # At most 16 jobs. Removing the chosen singletons must leave enough
    # equal-length pairs with exactly the reported number of token rows.
    for taken in set(combinations(sorted(lengths), 2 * short)):
        counts = Counter(taken)
        if max(counts.values()) > short:
            continue
        rest = list((Counter(lengths) - counts).elements())
        if not wave_watch._feasible(rest, pairs, 0, rows):
            continue
        if not deferred:
            return True
        for used in combinations(eligible, short):
            # Only a different command can start with a 6–8 job regroup.
            # Represent each remaining suffix solely by its pair capacity.
            remaining = []
            for i, event in enumerate(events):
                if i not in used:
                    remaining.append(event)
                    continue
                size = wave_watch._initial_width(event) + event["streamed"] - 2
                remaining.extend(dict(depth=min(2, n), joined=0, streamed=0)
                                 for n in range(size, 0, -2))
            if wave_watch._cohort_feasible(remaining, 7, rest, deferred, pairs, rows):
                return True
    return False


def _check_admission(previous, current, scope, wave, lengths, pairs, rows, deferred, short):
    """Reconstruct eligible prefixes in distinct FIFO groups."""
    from . import arrival_watch, wave_watch

    if not 0 <= deferred <= min(len(lengths) // 6, pairs):
        raise ValueError("impossible mixed FIFO regroup count")
    if not 0 <= short <= len(lengths) // 2 - pairs:
        raise ValueError("impossible short wave count")
    if not deferred and not short:
        return
    plan = scope["strategy"]
    for state in (previous, current):
        arrival_watch.snapshot(state, scope, plan, state["requests"]["completed"])
    arrival_watch.wave(previous, current, plan, len(lengths), len(lengths) - 2*pairs,
                       elapsed_s=wave["elapsed_s"], scope=scope)
    groups = current["arrivals"]["groups"] - previous["arrivals"]["groups"]
    events = current["arrivals"]["events"][-groups:]
    if short:
        if not _short_feasible(events, lengths, pairs, rows, deferred, short):
            raise ValueError("impossible short wave admission")
    elif not wave_watch._cohort_feasible(events, 7, lengths, deferred, pairs, rows):
        raise ValueError("impossible mixed FIFO regroup admission")


def _live_delta(before, after, lengths, pairs, rows, prefix):
    """Match submission shapes to a feasible partition of the observed prompts.

    Replays can omit host calls, so each observed shape needs a possible
    source. The cold prefix has a stronger, exact two-call requirement.
    """
    used = Counter()
    for size in LIVE_ROWS:
        delta = after[ROW_FIELD][str(size)] - before[ROW_FIELD][str(size)]
        if delta < 0 or delta % LAYERS:
            raise ValueError("impossible live MMQ submission delta")
        if delta:
            used[size] = delta // LAYERS
    if prefix:
        if used != Counter((52, 29)):
            raise ValueError("unmatched live MMQ prefix shapes")
        return
    if not used:
        return
    jobs = Counter(lengths)
    # At most sixteen requests. Enumerate counts of same-length pairs,
    # never permutations of individual arrivals.
    for counts in product(*(range(n // 2 + 1) for n in jobs.values())):
        groups = dict(zip(jobs, counts, strict=True))
        if sum(counts) != pairs or 2 * sum(n * c for n, c in groups.items()) != rows:
            continue
        possible = jobs.copy()
        for n, count in groups.items():
            possible[n] -= 2 * count
            possible[2 * n] += count
        if all(count <= possible[n] for n, count in used.items()):
            return
    raise ValueError("unmatched live MMQ submissions")


def _candidate(arm, seed, scope):
    from . import wave_watch

    result = arm["result"]
    if result["seed"] != seed:
        raise ValueError("MMQ profile candidate seed mismatch")
    paired_35b.replay(result)
    prev = arm["before"]
    runtime = scope["runtime"]
    regroup = _regroup_enabled(scope)
    calls, copies, deferred, short, prefix = _reading(prev, runtime, regroup=regroup)
    if deferred:
        raise ValueError("unexpected regroup during warmup")
    if short:
        raise ValueError("unexpected short wave during warmup")
    mixed, paired, regroups, shorts = [], [], [], []
    missing = False
    for section in ("copy_waves", "quality_waves"):
        for wave in result[section]:
            now = wave["worker"]
            new, copy, total, current, completed = _reading(now, runtime, regroup=regroup)
            delta, copy_delta = new - calls, copy - copies
            lengths = [r["prompt_tokens"] for r in wave["requests"]]
            size = len(lengths)
            if now["compact"] - prev["compact"] != sum(r["completion_tokens"] for r in wave["requests"]):
                raise ValueError("unmatched MMQ profile wave")
            before, after = prev["prefill"], now["prefill"]
            pairs = wave_watch._delta(before, after, "calls", size//2)
            prompts = wave_watch._delta(before, after, "prompts", size)
            rows = wave_watch._delta(before, after, "rows", sum(lengths))
            if prompts != 2*pairs or not wave_watch._group_shapes(lengths, pairs, 0, rows):
                raise ValueError("impossible MMQ profile group")
            # Serial short-first also submits 78 J8 launches. Only the extra
            # worker delta distinguishes the two compact prefix completions.
            if completed != prefix and (
                    completed - prefix != 1 or section != "quality_waves" or lengths != [55, 26]
                    or current - short != 1 or total != deferred or pairs or rows
                    or delta != 2 * LAYERS or copy_delta):
                raise ValueError("unmatched prefix dispatch")
            if "profile_live" in runtime:
                _live_delta(before, after, lengths, pairs, rows, completed != prefix)
            if section == "copy_waves":
                if delta or total or current or set(lengths) != {149}:
                    raise ValueError("unexpected MMQ profile copy activation")
                if "profile_pair" in runtime:
                    if not 0 <= copy_delta <= LAYERS*pairs or copy_delta % LAYERS:
                        raise ValueError("impossible MMQ profile pair count")
                    missing |= pairs > 0 and copy_delta == 0
                    paired.append(copy_delta)
            else:
                if copy_delta or any(not 26 <= n <= 55 for n in lengths):
                    raise ValueError("unexpected MMQ profile mixed wave")
                if not 0 <= delta <= LAYERS*(size - prompts + pairs) or delta % LAYERS:
                    raise ValueError("impossible MMQ profile launch count")
                _check_admission(prev, now, scope, wave, lengths, pairs, rows, total - deferred, current - short)
                if regroup:
                    regroups.append(total - deferred)
                if "short_wave" in runtime:
                    shorts.append(current - short)
                mixed.append(delta)
            calls, copies, deferred, short, prefix, prev = new, copy, total, current, completed, now
    final = _reading(arm["after"], runtime, regroup=regroup)
    if final != (calls, copies, deferred, short, prefix) or encode(arm["after"]) != encode(prev):
        raise ValueError("MMQ profile final wave differs from end snapshot")
    return mixed, paired, regroups, shorts, missing or ("profile_pair" in runtime and not any(paired))


def _inspect(archive):
    from .paired_watch import ORDERS

    try:
        scope = archive["scope"]
        active = assigned(scope)
        runtime = scope.get("runtime")
        marked = isinstance(runtime, dict) and "profile_mmq" in runtime
        parent = archive.get("champion")
        if active:
            if (not parent or "strategy" in parent or parent["hardware"] != scope["hardware"]
                    or parent["runtime"].get("profile_mmq") != runtime["profile_mmq"]
                    or parent["runtime"].get("profile_pair") != runtime.get("profile_pair")
                    or parent["runtime"].get("short_wave") != runtime.get("short_wave")
                    or parent["runtime"].get("fifo_wake") != runtime.get("fifo_wake")
                    or parent["runtime"].get("before_send") != runtime.get("before_send")
                    or parent["runtime"].get("paired_prefix") != runtime.get("paired_prefix")
                    or ("profile_live" in parent["runtime"]) != ("profile_live" in runtime)
                    or encode(parent["runtime"].get("profile_live")) != encode(runtime.get("profile_live"))
                    or encode(parent["runtime"].get("wake_costs")) != encode(runtime.get("wake_costs"))
                    or "profile_pair" in parent["runtime"] and "profile_pair" not in runtime):
                raise ValueError("missing MMQ profile G1 controls")
        elif marked and parent is not None:
            raise ValueError("missing MMQ profile candidate strategy")
        counts, paired, regroups, shorts = [], [], [], []
        inactive = False
        for period, seed, order in zip(archive["rounds"], paired_35b.SEEDS, ORDERS, strict=True):
            if active and (period["seed"] != seed or tuple(a["name"] for a in period["arms"]) != order):
                raise ValueError("invalid MMQ profile order")
            for arm in period["arms"]:
                if active and "short_wave" in runtime:
                    waves = arm["result"]["quality_waves"]
                    if (len(waves) != 2 or [w["width"] for w in waves] != [16, 2]
                            or [row["prompt_tokens"] for row in waves[-1]["requests"]] != [55, 26]):
                        raise ValueError("wrong short wave workload")
                if active and arm["name"] == "B":
                    mixed, copies, deferred, short, missing = _candidate(arm, seed, scope)
                    counts.append(mixed)
                    if copies:
                        paired.append(copies)
                    if deferred:
                        regroups.append(deferred)
                    if short:
                        shorts.append(short)
                    inactive |= missing
                else:
                    _reading(arm["before"], None)
                    _reading(arm["after"], None)
                    for section in ("copy_waves", "quality_waves"):
                        for wave in arm["result"][section]:
                            _reading(wave.get("worker", {}), None)
        return Activation(counts, paired, inactive), regroups, shorts
    except (AttributeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("incomplete MMQ profile evidence") from exc


def inspect(archive):
    """Separate malformed traces from valid inactivity, which vetoes qualification."""
    return _inspect(archive)[0]


def verify(archive):
    """Return J=8 submissions for each mixed wave in both trial orders."""
    return inspect(archive).mixed


def pair_deltas(archive):
    """Return J=16 host submissions for all fourteen copy waves per order."""
    return inspect(archive).paired


def regroup_deltas(archive):
    """Return both mixed-wave deferral counts per order, or [] when unassigned."""
    return _inspect(archive)[1]


def short_deltas(archive):
    """Return both mixed-wave short-first counts per order, or [] when unassigned."""
    return _inspect(archive)[2]


def wake_counts(arm):
    """Count newly joined requests per measured wave, excluding warmup and old events.

    Called after the FIFO watcher verifies every event and its predecessor.
    A registered pipe, an empty callback or a timer-driven join earns no credit.
    """
    previous = arm["before"]["arrivals"]
    counts = []
    for section in ("copy_waves", "quality_waves"):
        for wave in arm["result"][section]:
            current = wave["worker"]["arrivals"]
            n = current["groups"] - previous["groups"]
            if not 1 <= n <= len(current["events"]):
                raise ValueError("unverified FIFO wake boundary")
            counts.append(sum(size for event in current["events"][-n:] if event["wake"] is not None
                              for _, size in event["wake"]["joins"]))
            previous = current
    return counts


def before_counts(arm):
    """Reconstruct second-scan admissions from verified FIFO snapshots.

    Equal-length copy groups can form another pair only if the new
    prefix crosses an even boundary. This measures capacity, not GPU work.
    """
    previous = arm["before"]["arrivals"]
    admitted, capacity = [], []
    for section in ("copy_waves", "quality_waves"):
        for wave in arm["result"][section]:
            current = wave["worker"]["arrivals"]
            n = current["groups"] - previous["groups"]
            if not 1 <= n <= len(current["events"]):
                raise ValueError("unverified pre-send boundary")
            rows = current["events"][-n:]
            if any(r["joined"] or r["limit_ms"] or r["waited_us"] or "wake" in r for r in rows):
                raise ValueError("conflicting pre-send policy")
            admitted.append(sum(r["drained"] for r in rows))
            if section == "copy_waves":
                capacity.append(sum((r["depth"] + r["drained"]) // 2 - r["depth"] // 2 for r in rows))
            previous = current
    return admitted, capacity
