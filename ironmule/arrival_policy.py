"""Learn bounded wait proposals from earlier matched HTTP waves, never from future width."""
from __future__ import annotations

from . import wave_policy

VERSION = "fifo-arrivals-v1"
QUEUED = "fifo-enqueue-v2"
# Same queue clock and fit as QUEUED, with a separately measured dispatch check.
DRAIN = "fifo-enqueue-v2-drain-v1"
# Separate runtime binding. Older FIFO traces cannot prove the command
# reached the backend pipe before the initial stream consumers started.
NATIVE_FIRST = "native-first-v1"
DUAL = "paired-first-v1"
PARITY = "odd-first-v1"
PARTIAL = "partial-stream-v1"
DEPTHS = tuple(range(1, 16, 2))
WINDOW = 8


def enabled(scope):
    runtime = scope.get("runtime")
    if not isinstance(runtime, dict) or "arrival_policy" not in runtime:
        return False
    if runtime["arrival_policy"] not in (VERSION, QUEUED, DRAIN) or not wave_policy.enabled(scope):
        raise ValueError("unsupported queue evidence protocol")
    return True


def native_first(scope, plan):
    """Only a measured dual layout may change the ordering of stream setup."""
    runtime = scope.get("runtime", {})
    if "stream_dispatch" not in runtime:
        return False
    from . import layout_policy, mixed_policy

    if (runtime["stream_dispatch"] != NATIVE_FIRST or runtime.get("arrival_policy") != DRAIN
            or runtime.get("mixed_lead") != mixed_policy.SPLIT
            or runtime.get("mixed_cuda") != layout_policy.SHORT_CUDA
            or runtime.get("group_equal_prompts") is not True):
        raise ValueError("unbound stream dispatch protocol")
    if not plan:
        return False
    if "short_bits" not in plan.get("layout", {}) or "gather_map" not in plan:
        raise ValueError("missing dual layout for stream dispatch")
    return True


def dual_enabled(scope):
    """Bind the two-slab generator and scheduler to the same trial profile."""
    runtime = scope.get("runtime", {})
    if "dual_dispatch" not in runtime:
        return False
    if (runtime["dual_dispatch"] != DUAL or runtime.get("prefill_rendezvous") != "first-long-v1"
            or runtime.get("stream_dispatch") != NATIVE_FIRST):
        raise ValueError("invalid paired dispatch profile")
    native_first(scope, None)
    return True


def dual_dispatch(scope, plan):
    """Only the successor with a bound two-slab kernel may prestart drained consumers."""
    layout = (plan or {}).get("layout", {})
    if not dual_enabled(scope):
        if "dual" in layout:
            raise ValueError("unexpected paired dispatch layout")
        return False
    if not native_first(scope, plan):
        return False
    if layout.get("dual") is not True:
        raise ValueError("missing paired dispatch layout")
    return True


def parity_dispatch(scope, plan):
    """Only try a worker-side odd prefix wait on plans with no scheduler wait."""
    runtime = scope.get("runtime", {})
    if "parity_dispatch" not in runtime:
        return False
    if runtime["parity_dispatch"] != PARITY or not dual_enabled(scope):
        raise ValueError("unbound odd admission protocol")
    if not dual_dispatch(scope, plan):
        return False
    validate(plan["gather_map"], plan.get("gather"))
    return not any(plan["gather_map"])


def check_partial_advice(advice, target, prior_sha):
    """Validate a learned prefix boundary without importing timings or scheduling authority."""
    from ._experience_store import DIGEST

    if (type(advice) is not dict or set(advice) != {"source", "split", "threshold", "mismatches"}
            or type(advice["source"]) is not str or not DIGEST.fullmatch(advice["source"])
            or advice["source"] == prior_sha or type(target) is not int or target not in wave_policy.PREFIXES
            or type(advice["split"]) is not int or advice["split"] != target
            or type(advice["mismatches"]) is not int or advice["mismatches"] != 12
            or type(advice["threshold"]) is not int or not 4 <= advice["threshold"] <= target):
        raise ValueError("unbound partial stream evidence")


def partial_threshold(scope, plan):
    """A no-wait HTTP candidate can leave an eligible suffix in FIFO for streaming."""
    runtime = scope.get("runtime", {})
    keys = {"partial_dispatch", "partial_advice", "early_dispatch", "early_advice"}
    if not isinstance(runtime, dict) or keys.isdisjoint(runtime):
        return 0
    wave_policy.stagger_enabled(scope, plan)
    if not plan:
        return 0
    if type(plan.get("burst")) is not int or plan["burst"] not in (0, 1):
        raise ValueError("unknown partial stream mode")
    if not plan["burst"] or not parity_dispatch(scope, plan):
        return 0
    return runtime["partial_advice"]["threshold"]


def early_dispatch(scope, plan):
    """Only a tail trial with an assigned no-wait partial strategy may send before reader startup."""
    runtime = scope.get("runtime")
    if not isinstance(runtime, dict) or {"early_dispatch", "early_advice"}.isdisjoint(runtime):
        return False
    return bool(partial_threshold(scope, plan))


HANDOFF = "cold-regroup-v1"


def cold_handoff(scope, plan):
    """Admit one short suffix only on the assigned private no-wait plan."""
    runtime = scope.get("runtime")
    if not isinstance(runtime, dict) or "cold_handoff" not in runtime:
        return False
    if (runtime["cold_handoff"] != HANDOFF or runtime.get("width_search") != "two-countermap-v1"
            or runtime.get("width8") != "exact-eight-v1" or runtime.get("early_dispatch") != wave_policy.EARLY
            or runtime.get("stagger_prefix") != 7 or runtime.get("tail_dispatch") != wave_policy.TAIL
            or runtime.get("partial_dispatch") != PARTIAL
            or any(k.startswith(("odd_", "packet_", "narrow_", "late_pair_", "join_")) for k in runtime)):
        raise ValueError("unbound cold handoff")
    if not early_dispatch(scope, plan):
        return False
    if (type(plan.get("ordered", 0)) is not int or plan.get("ordered", 0) not in (0, 1)
            or "stripe_map" not in plan or plan.get("triple", 0)
            or {"join", "cohort", "short", "lead", "odd_triple"}.intersection(plan)):
        raise ValueError("unsafe cold handoff strategy")
    return "bins" not in plan and not plan.get("ordered", 0)


def packet_dispatch(scope, plan):
    """Only an eligible short FIFO suffix can enter the full command trial."""
    runtime = scope.get("runtime")
    if not isinstance(runtime, dict) or {"packet_dispatch", "packet_advice"}.isdisjoint(runtime):
        return False
    wave_policy.stagger_enabled(scope, plan)
    return early_dispatch(scope, plan)


def late_pair_dispatch(scope, plan):
    """Recheck only a no-wait, burst-capable successor bound to both receipts."""
    runtime = scope.get("runtime")
    if not isinstance(runtime, dict) or {"late_pair_dispatch", "late_pair_advice"}.isdisjoint(runtime):
        return False
    wave_policy.stagger_enabled(scope, plan)
    if not early_dispatch(scope, plan):
        return False
    if type(plan.get("ordered", 0)) is not int or plan.get("ordered", 0) not in (0, 1):
        raise ValueError("invalid late pair execution order")
    return not plan.get("ordered", 0)


def queued(scope):
    """Only these observations time insertion into the scheduler's actual FIFO."""
    return enabled(scope) and scope["runtime"]["arrival_policy"] in (QUEUED, DRAIN)


def validate(mapping, limit):
    if (type(mapping) is not list or len(mapping) != len(DEPTHS)
            or any(type(x) is not int or x not in (0, 2, 4) for x in mapping)
            or type(limit) is not int or limit != max(mapping)):
        raise ValueError("invalid queue wait map")


def budget(mapping, depth, capacity):
    """Read once, before waiting. A future request cannot change this choice."""
    return mapping[depth // 2] if depth in DEPTHS and depth < capacity else 0


def _order(samples, totals, *, regression):
    if type(samples) is not list or len(samples) > 14:
        raise ValueError("invalid arrival order")
    for sample in samples:
        if (type(sample) is not list or len(sample) != 5 or any(type(x) is not int for x in sample)):
            raise ValueError("invalid arrival example")
        depth, action, gap_us, joined, missed = sample
        if (depth not in DEPTHS or action not in (0, 2, 4) or not 0 <= gap_us < 2**53
                or joined not in (0, 1) or joined and (not action or gap_us > 1000*action)
                or missed not in range(0, 17, 2)):
            raise ValueError("inconsistent arrival example")
        bucket = totals[depth//2]
        bucket[0] += 1
        # A transport join alone says nothing about actual grouped prefill.
        # A no-wait example needs both a late arrival and missed prompt pairs.
        # For a tried wait, a complete join supports the shortest possible
        # window. A later arrival can nominate a longer, still untried window.
        # A regressing wait supplies no positive evidence for either action.
        if action:
            support = not regression and ((joined and not missed) or (missed and gap_us > 1000*action))
        else:
            support = missed and gap_us > 0
        if support:
            bucket[1] += int(gap_us <= 2000)
            bucket[2] += int(gap_us <= 4000)


def _coverage(orders, counts):
    """Each of the two control workers gets one vote per depth per order."""
    if type(orders) is not list or len(orders) != 2:
        raise ValueError("missing FIFO control orders")
    for pair, totals in zip(orders, counts, strict=True):
        if type(pair) is not dict or set(pair) != {"A", "AA"}:
            raise ValueError("missing FIFO controls")
        for depths in pair.values():
            if (type(depths) is not list or len(depths) > 14
                    or any(type(depth) is not int or depth not in DEPTHS for depth in depths)):
                raise ValueError("invalid FIFO control depth")
            for depth in set(depths):
                totals[depth // 2] += 1


def fit(history, active, baseline, *, queued=False):
    """Smoothed opportunity rates per FIFO depth. Require support in both orders."""
    if not history or not active or history[-1]["active"] != active:
        raise ValueError("missing active arrival history")
    mapping = [0]*len(DEPTHS)
    if "gather_map" in baseline:
        validate(baseline["gather_map"], baseline.get("gather"))
        mapping = baseline["gather_map"].copy()
    counts = [[[0, 0, 0] for _ in DEPTHS] for _ in range(2)]
    coverage = [[0] * len(DEPTHS) for _ in range(2)]
    trials = 0
    for row in reversed(history):
        if row["active"] != active or row["status"] == "revoked":
            break
        if row["status"] in ("passed", "veto") and "arrival_orders" in row:
            if queued:
                _coverage(row.get("fifo_controls"), coverage)
            elif "fifo_controls" in row:
                raise ValueError("incompatible FIFO controls")
            orders = row["arrival_orders"]
            if type(orders) is not list or len(orders) != 2:
                raise ValueError("missing arrival counter-order")
            for samples, totals in zip(orders, counts, strict=True):
                _order(samples, totals, regression=row.get("performance_regression", False))
            trials += 1
        if row["status"] == "passed" or trials == WINDOW:
            break
    for index, pair in enumerate(zip(*counts, strict=True)):
        # With one positive and one negative prior, the smaller predicted
        # opportunity must reach 60% in each order. Prefer the shorter wait.
        if all(row[0] for row in pair):
            target = next((limit for col, limit in ((1, 2), (2, 4))
                           if all(5*(row[col]+1) >= 3*(row[0]+2) for row in pair)), 0)
            # A rare candidate-only depth may never occur in a fresh worker.
            # Opening or extending a wait requires independent coverage as well.
            if (not queued or target <= mapping[index]
                    or all(5*(order[index]+1) >= 3*(2*trials+2) for order in coverage)):
                mapping[index] = target
    return {"version": QUEUED if queued else VERSION, "trials": trials, "counts": counts,
            "gather_map": mapping, **({"control_workers": coverage} if queued else {})}
