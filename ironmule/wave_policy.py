"""Local HTTP pairing evidence and bounded synthesis for multi-token CUDA decode."""
from __future__ import annotations

from statistics import mean

VERSION = "paired-waves-v1"
COLUMNS = (2, 4, 8)  # the pinned MMVQ implementation accepts at most eight columns


def enabled(scope):
    runtime = scope.get("runtime")
    if not isinstance(runtime, dict) or "wave_policy" not in runtime:
        return False
    if runtime["wave_policy"] != VERSION:
        raise ValueError("unknown HTTP wave policy")
    return True


def admission(history, active, baseline):
    """Choose one queue limit per search. Direct device probes cannot measure arrivals."""
    current = baseline["gather"]
    if not history or history[-1]["active"] != active:
        raise ValueError("missing active wave history")
    for row in reversed(history):
        if row["active"] != active or row["status"] == "revoked":
            break
        if row["status"] == "error":
            continue
        if row["status"] not in ("passed", "veto"):
            break
        report = row.get("pairing")
        if report is None:
            break
        if (type(report) is not dict or set(report) != {"orders", "gather"}
                or type(report["gather"]) is not int or report["gather"] not in (0, 2, 4)
                or type(report["orders"]) is not list or len(report["orders"]) != 2):
            raise ValueError("invalid local pairing evidence")
        prior = report["gather"]
        for order in report["orders"]:
            if (type(order) is not dict or set(order) != {"missed", "unmatched_waits"}
                    or any(type(n) is not int or not 0 <= n <= 88 for n in order.values())
                    or not prior and order["unmatched_waits"]):
                raise ValueError("invalid pairing order")
        # A repeatable shortage in homogeneous waves is the only reason
        # to introduce a wait. The mixed quality panel is ineligible.
        if all(order["missed"] > 0 for order in report["orders"]):
            if prior == 0:
                return 2
            if prior == 2 and all(order["unmatched_waits"] for order in report["orders"]):
                return 4
        # Do not repeat an ineffective longer wait on the next nomination.
        return current
    return current


def synthesize(rows, plan, controls):
    """Fit a per-column launch from measured decode times, holding other edits fixed.

    Retain the incumbent at measured widths unless the slower observed
    mean beats the faster incumbent reference by more than one percent.
    Leave unprobed widths on the native launch.
    Always probe the resulting combination twice before it may compete.
    """
    if (len(controls) != 2 or "layout" not in plan or plan["rows"] != 2
            or controls[0]["plan"] != controls[1]["plan"]):
        return None
    base = controls[0]["plan"]
    inherited = base.get("stripe_map", [base["stripe"]] * len(COLUMNS))
    if any(value not in (0, 8, 32) for value in inherited):
        return None
    reference = controls[0]["sample"]
    candidates = {8: [], 32: []}
    for row in rows:
        sample, stripe = row.get("sample"), row["plan"]["stripe"]
        if (stripe in candidates and row["plan"] == dict(plan, stripe=stripe) and sample
                and (sample["digest"], sample["compact"]) == (reference["digest"], reference["compact"])):
            candidates[stripe].append(sample)

    mapping = []
    for i, _ in enumerate(COLUMNS):
        def elapsed(s, pos=i * 2):
            return mean(s["decode"][pos:pos + 2])

        incumbent = min(elapsed(r["sample"]) for r in controls)
        choices = [(max(map(elapsed, samples)), stripe)
                   for stripe, samples in candidates.items() if samples]
        cost, selected = min(choices, default=(incumbent, 0))
        mapping.append(selected if cost * 1.01 < incumbent else inherited[i])
    if not any(mapping):
        return None
    return dict(plan, stripe=0, stripe_map=mapping)


def dispatch_delta(before, after, plan, width, *, require=False):
    """Count only actual multi-token CUDA launches with a nontrivial grid Z."""
    for values in (before, after):
        if (type(values) is not list or len(values) != 9
                or any(type(x) is not int or not 0 <= x < 2**63 for x in values)):
            raise ValueError("invalid per-column CUDA counters")
    selected = dict(zip(COLUMNS, plan["stripe_map"], strict=True))
    for column, (a, b) in enumerate(zip(before, after, strict=True)):
        if b < a or (not selected.get(column) and b) or (column > width and b > a):
            raise ValueError("unexpected per-column dispatch")
        if require and selected.get(column) and b == a:
            raise ValueError("inactive per-column CUDA dispatch")


LOAD = "load-aware-v1"
BINS = "late-bins-v1"


def load_enabled(scope, plan):
    """Validate the entire load profile before enabling an experimental worker."""
    from . import arrival_policy, load_memory, moe_codegen

    runtime = scope.get("runtime", {})
    if "load_dispatch" not in runtime:
        if plan and ("bins" in plan or 16 in plan.get("stripe_map", ())):
            raise ValueError("unbound load plan")
        return False
    if (runtime["load_dispatch"] != LOAD or runtime.get("parity_dispatch") != arrival_policy.PARITY
            or not arrival_policy.enabled(scope)):
        raise ValueError("unbound load profile")
    if runtime.get("load_advice") is not None:
        load_memory.validate_compact(runtime["load_advice"])
    arrival_policy.parity_dispatch(scope, plan)
    if not plan:
        return False
    if (type(plan.get("stripe")) is not int or plan["stripe"] != 0
            or "bins" in plan and (type(plan["bins"]) is not int or plan["bins"] != 1
                                   or "lead" in plan or "short" in plan or plan.get("triple"))):
        raise ValueError("invalid load-specific launch")
    moe_codegen.validate_map(plan.get("stripe_map"), dual=True)
    return True


def combine(pairs, controls):
    """Synthesize a column map from exact, repeated uniform-grid observations.

    The caller groups by packing, burst and layout, and discards both
    observations if either one disagrees with a control. Only use the
    slower of the two repeats against the faster of the two controls.
    """
    base = controls[0]["plan"]
    inherited = base.get("stripe_map", [base["stripe"]] * len(COLUMNS))
    mapping = []
    for i, _ in enumerate(COLUMNS):
        def cost(s, pos=2 * i):
            return mean(s["decode"][pos:pos + 2])

        parent = min(cost(row["sample"]) for row in controls)
        candidates = [(max(map(cost, samples)), stripe)
                      for stripe, samples in pairs.items() if len(samples) == 2]
        elapsed, stripe = min(candidates, default=(parent, 0))
        mapping.append(stripe if elapsed * 1.01 < parent else inherited[i])
    return mapping


STAGGER = "observed-split-v1"
STAGGER_RETRY = "observed-split-v2"
JOIN = "first-decode-v1"
TAIL = "late-first-v1"
EARLY = "pre-reader-v1"
ODD = "odd-triple-v1"
ODD_DIAGNOSIS = "odd-holdout-v1"
PACKET = "full-packet-v1"
LATE_PAIR = "after-first-pair-v1"
# One observed partial wave, always disjoint from the two fixed controls
# even with a one-request tolerance at execution.
PREFIXES = (5, 6, 7, 8)


def check_stagger_feedback(feedback, target, advice):
    """This compact input can only restrict a search. It carries no authority to activate code."""
    from . import load_memory

    load_memory.validate_compact(advice)
    if (type(feedback) is not dict or set(feedback) != {"source", "split", "mismatches"}
            or feedback["source"] != advice["source"]
            or type(feedback["split"]) is not int or feedback["split"] != target
            or type(feedback["mismatches"]) is not int or feedback["mismatches"] not in (8, 12)):
        raise ValueError("unbound stagger feedback")


def check_join_advice(advice, target, prior_sha):
    """Only spend a search slot on a repeated, independently observed timing pattern."""
    from ._experience_store import DIGEST

    if (type(advice) is not dict or set(advice) != {"source", "delayed", "full", "split"}
            or type(advice["source"]) is not str or not DIGEST.fullmatch(advice["source"])
            or advice["source"] == prior_sha
            or any(type(advice[k]) is not int for k in ("split", "full", "delayed"))
            or type(target) is not int or target not in PREFIXES or advice["split"] != target
            or min(advice["delayed"], advice["full"]) < 2 or advice["delayed"] + advice["full"] not in (4, 6)):
        raise ValueError("unbound first decode advice")


def check_tail_advice(advice, target, prior_sha):
    """Require a new mixed-tail observation in both orders and a four-way loss."""
    from ._experience_store import DIGEST

    if (type(advice) is not dict or set(advice) != {"source", "mixed_orders", "four_orders", "split"}
            or type(advice["source"]) is not str or not DIGEST.fullmatch(advice["source"])
            or type(prior_sha) is not str or not DIGEST.fullmatch(prior_sha) or advice["source"] == prior_sha
            or any(type(advice[k]) is not int for k in ("split", "mixed_orders", "four_orders"))
            or type(target) is not int or target not in PREFIXES or advice["split"] != target
            or advice["mixed_orders"] != 2 or advice["four_orders"] not in (1, 2)):
        raise ValueError("unbound mixed tail advice")


def supported_map(pairs, controls, advice, existing):
    """Try one more repeatable, isolated map on historically strong widths.

    Never transfer an old timing. Even a suggested stripe needs two valid
    uniform probes and the same 1% local margin used by combine(). Other
    columns inherit the parent's launch. Do not duplicate the main grid.
    """
    base = controls[0]["plan"]
    inherited = base.get("stripe_map", [base["stripe"]] * len(COLUMNS))
    proposals = []
    for i, width in enumerate(COLUMNS):
        hint = advice["loads"].get(str(width))
        if not hint or not hint["stripe"]:
            continue

        def cost(s, pos=2 * i):
            return mean(s["decode"][pos:pos + 2])

        parent = min(cost(row["sample"]) for row in controls)
        for stripe, samples in pairs.items():
            if len(samples) != 2 or stripe == inherited[i]:
                continue
            slow = max(map(cost, samples))
            mapping = list(inherited)
            mapping[i] = stripe
            if slow * 1.01 < parent and mapping not in existing:
                proposals.append((stripe != hint["stripe"], slow / parent, mapping))
    return min(proposals)[-1] if proposals else None


def odd_enabled(scope, plan):
    """Only enable an assigned selective triple on its validated staggered profile."""
    stagger_enabled(scope, plan)
    return plan is not None and "odd_triple" in plan


def _check_odd(runtime, plan):
    bound = isinstance(runtime, dict) and "odd_dispatch" in runtime
    if isinstance(runtime, dict) and "odd_diagnosis" in runtime and (
            not bound or runtime["odd_diagnosis"] != ODD_DIAGNOSIS):
        raise ValueError("unbound odd holdout diagnosis")
    if isinstance(runtime, dict) and ("odd_advice" in runtime or bound and (
            runtime["odd_dispatch"] != ODD or runtime.get("early_dispatch") != EARLY
            or runtime.get("stagger_prefix") != 7)):
        raise ValueError("unbound odd triple dispatch")
    if plan and "odd_triple" in plan and (
            not bound or type(plan["odd_triple"]) is not int or plan["odd_triple"] != 1
            or {"short", "lead", "bins", "cohort", "join"}.intersection(plan)
            or "stripe_map" not in plan or type(plan.get("triple")) is not int or plan["triple"] != 0):
        raise ValueError("incompatible odd triple strategy")


def check_packet_advice(runtime):
    """Make room for a different search only after repeated failed odd probes.

    The historical counts suggest an experiment. They never qualify a
    transport or a CUDA map, including on an otherwise identical device.
    """
    from ._experience_store import DIGEST

    packet = "packet_dispatch" in runtime or "packet_advice" in runtime
    advice = runtime.get("packet_advice" if packet else "narrow_advice")
    counts = {"attempts", "failed", "split"}
    if packet:
        counts.update(("pairs", "packets"))
    if (packet and (runtime.get("packet_dispatch") != PACKET or "narrow_advice" in runtime)
            or runtime.get("early_dispatch") != EARLY
            or runtime.get("stagger_prefix") != 7 or "odd_dispatch" in runtime
            or type(advice) is not dict or set(advice) != counts | {"source"}
            or type(advice["source"]) is not str or not DIGEST.fullmatch(advice["source"])
            or any(type(advice[k]) is not int for k in counts)
            or (advice["attempts"], advice["failed"], advice["split"]) != (3, 12, 7)
            or packet and not (2 <= advice["pairs"] <= 6 and 1 <= advice["packets"] <= 6)):
        raise ValueError("unbound full packet advice")
    for key in ("stagger_feedback", "partial_advice", "tail_advice"):
        previous = runtime.get(key)
        if type(previous) is not dict or previous.get("source") == advice["source"]:
            raise ValueError("missing or reused full packet evidence")


def late_pair_support(studies):
    """Use every measured order. A single unresolved control excludes the recheck."""
    if (type(studies) is not list or len(studies) != 2 or any(
            type(attempts) is not list or len(attempts) != 3 or any(
                type(pair) is not list or len(pair) != 2 or any(value is not None and type(value) is not bool
                                                            for value in pair) for pair in attempts)
            for attempts in studies)):
        raise ValueError("invalid four-way control coverage")
    support = []
    for attempts in studies:
        orders = []
        for pair in attempts:
            for i, isolated in enumerate(pair):
                if isolated is None:
                    return None
                if isolated:
                    orders.append(i)
        if not orders:
            return None
        support.extend(orders)
    if set(support) != {0, 1}:
        return None
    return {"studies": len(studies), "orders": len(support)}


def check_late_pair_advice(runtime):
    """Require independent earlier and current receipts for a fourth arrival."""
    from ._experience_store import DIGEST

    check_packet_advice(runtime)
    declined = "late_pair_abstention" in runtime
    advice = runtime.get("late_pair_abstention" if declined else "late_pair_advice")
    current = runtime.get("packet_advice", runtime.get("narrow_advice"))
    if (type(advice) is not dict or not {"source", "current"} <= advice.keys()
            or type(advice["source"]) is not str or not DIGEST.fullmatch(advice["source"])
            or advice["current"] != current["source"] or advice["source"] == advice["current"]
            or any(advice["source"] == runtime[k]["source"]
                   for k in ("stagger_feedback", "partial_advice", "tail_advice"))):
        raise ValueError("unbound four-way observations")
    if declined:
        if ({"late_pair_dispatch", "late_pair_advice"}.intersection(runtime)
                or set(advice) != {"source", "current", "observations"}
                or late_pair_support(advice["observations"]) is not None):
            raise ValueError("inconsistent four-way abstention")
        return
    if (runtime.get("late_pair_dispatch") != LATE_PAIR
            or set(advice) != {"source", "current", "studies", "orders"}
            or type(advice["studies"]) is not int or advice["studies"] != 2
            or type(advice["orders"]) is not int or not 2 <= advice["orders"] <= 12):
        raise ValueError("unbound late pair advice")


def stagger_enabled(scope, plan):
    """Bind the extra observation and any live action to the same local experiment."""
    runtime = scope.get("runtime", {})
    _check_odd(runtime, plan)
    if isinstance(runtime, dict) and {"late_pair_dispatch", "late_pair_advice", "late_pair_abstention"}.intersection(runtime):
        check_late_pair_advice(runtime)
    if isinstance(runtime, dict) and {"packet_dispatch", "packet_advice", "narrow_advice"}.intersection(runtime):
        check_packet_advice(runtime)
    if isinstance(runtime, dict) and ("early_advice" in runtime or "early_dispatch" in runtime and (
            runtime["early_dispatch"] != EARLY or runtime.get("tail_dispatch") != TAIL)):
        raise ValueError("unbound early stream dispatch")
    tail = isinstance(runtime, dict) and ("tail_dispatch" in runtime or "tail_advice" in runtime)
    if tail and (runtime.get("tail_dispatch") != TAIL or "partial_dispatch" not in runtime):
        raise ValueError("incompatible mixed tail trial")
    if isinstance(runtime, dict) and {"partial_dispatch", "partial_advice"}.intersection(runtime):
        from . import arrival_policy

        if (runtime.get("partial_dispatch") != arrival_policy.PARTIAL
                or runtime.get("stagger_dispatch") != STAGGER_RETRY
                or "join_dispatch" in runtime or "join_advice" in runtime
                or plan and "join" in plan):
            raise ValueError("incompatible partial stream trial")
    join = plan is not None and "join" in plan
    configured = isinstance(runtime, dict) and ("join_dispatch" in runtime or "join_advice" in runtime)
    if (join or configured) and (not configured or runtime.get("join_dispatch") != JOIN
                                or runtime.get("stagger_dispatch") != STAGGER_RETRY):
        raise ValueError("unbound first decode trial")
    if join and (type(plan["join"]) is not int or plan["join"] != 1 or "bins" in plan or "stripe_map" not in plan):
        raise ValueError("invalid first decode strategy")
    if not isinstance(runtime, dict) or "stagger_dispatch" not in runtime:
        if ((isinstance(runtime, dict) and ("stagger_prefix" in runtime or "stagger_feedback" in runtime))
                or plan and "cohort" in plan):
            raise ValueError("unbound cohort trial")
        return False
    target = runtime.get("stagger_prefix")
    if (type(target) is not int or target not in PREFIXES
            or runtime.get("load_dispatch") != LOAD or runtime.get("load_advice") is None):
        raise ValueError("invalid observed split")
    if runtime["stagger_dispatch"] == STAGGER_RETRY:
        check_stagger_feedback(runtime.get("stagger_feedback"), target, runtime["load_advice"])
        if "partial_dispatch" in runtime:
            arrival_policy.check_partial_advice(runtime.get("partial_advice"), target,
                                                runtime["stagger_feedback"]["source"])
            if tail:
                check_tail_advice(runtime.get("tail_advice"), target, runtime["partial_advice"]["source"])
                # The load advice and stagger feedback share one earlier source.
                if runtime["tail_advice"]["source"] == runtime["stagger_feedback"]["source"]:
                    raise ValueError("reused mixed tail evidence")
        if "join_dispatch" in runtime:
            check_join_advice(runtime.get("join_advice"), target, runtime["stagger_feedback"]["source"])
        if plan and "cohort" in plan:
            raise ValueError("cohort placement excluded by prior output mismatch")
    elif runtime["stagger_dispatch"] != STAGGER or "stagger_feedback" in runtime:
        raise ValueError("invalid observed split")
    load_enabled(scope, plan)
    if plan and ("lead" in plan or "short" in plan or plan.get("triple")
                 or "cohort" in plan and ("bins" in plan or type(plan["cohort"]) is not int
                                          or plan["cohort"] != target)):
        raise ValueError("incompatible cohort trial")
    return True
