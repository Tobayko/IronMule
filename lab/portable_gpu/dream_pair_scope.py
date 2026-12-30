"""Find costs outside a delayed prefill's reach. Offline only, no trial permissions."""

import argparse
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_pack106_memory as memory
from .dream_match import need


def bound(triple):
    """Necessary conditions for a speedup confined to the observed call.

    Hold everything else fixed. Give every later request clock the entire
    saving, even if some of those clocks would in fact be unaffected. This
    relaxation can disprove sufficiency but cannot establish it. Per-request
    dominance against each control implies dominance of all order statistics.
    """
    need([r["arm"] for r in triple] in (["A", "B", "AA"], ["B", "A", "AA"]), "order")
    arms = {r["arm"]: r for r in triple}
    b = arms["B"]
    initial = b["case"][2]
    n = len(b["requests"])

    def valid(t):
        return type(t) is int and t > 0

    need(type(initial) is int and 0 <= initial < n, "invalid split")
    for r in triple:
        wall, pair, release = r["wave_ns"], r["pair"]["ns"], r["release_ns"]
        need(
            r["case"] == b["case"] and r["inputs"] == b["inputs"], "changed comparison"
        )
        need(valid(pair) and valid(wall) and pair < wall, "pair interval")
        need(len(r["requests"]) == n, "missing clocks")
        if initial:
            need(valid(release) and release + pair < wall, "release interval")
        else:
            need(release is None, "unexpected release")
        for i, (first, last) in enumerate(r["requests"]):
            offset = release if initial and i >= initial else 0
            need(valid(first) and valid(last) and first < last < wall - offset, "clock")
            if i < initial:
                need(first < release < last, "first token not before admission")

    pair = b["pair"]["ns"]
    blocked = {}
    requirements = {}
    for arm in ("A", "AA"):
        r = arms[arm]
        # Both speed metrics require strict improvement, even in a tie.
        per_clock = {
            "pair": pair - r["pair"]["ns"] + 1,
            "wave": b["wave_ns"] - r["wave_ns"] + 1,
        }
        prefix = []
        for i, (observed, reference) in enumerate(
            zip(b["requests"], r["requests"], strict=True)
        ):
            if i < initial:
                if observed[0] > reference[0]:
                    prefix.append(i)
            else:
                per_clock[f"first_{i}"] = observed[0] - reference[0]
            per_clock[f"last_{i}"] = observed[1] - reference[1]
        blocked[arm] = prefix
        requirements[arm] = {k: v for k, v in per_clock.items() if v > 0}
    lower = max((x for v in requirements.values() for x in v.values()), default=0)
    return {
        "case": b["case"],
        "order": [r["arm"] for r in triple],
        "pair_ns": pair,
        "wave_ns": b["wave_ns"],
        "preexisting_losses": blocked,
        "outside_reach": any(blocked.values()),
        "optimistic_savings_needed_ns": requirements,
        "lower_bound_ns": lower,
        "wave_cost_exceeds_pair": any(
            v.get("wave", 0) > pair for v in requirements.values()
        ),
        "pair_alone_ruled_out": any(blocked.values()) or lower > pair,
    }


def diagnose(d):
    """Consume only verified, closed panels. Keep the two workloads distinct."""
    panels = {}
    for suffix in ("", "106"):
        raw = d["timed" + suffix]["records"]
        rows = [bound(raw[i : i + 3]) for i in range(0, 24, 3)]
        mixed = [x for x in rows if x["case"][2] > 0]
        panels[suffix or "105"] = {
            "source": memory.PINS["timed" + suffix + ".json"],
            "directions": rows,
            "mixed": len(mixed),
            "earlier_losses": sum(r["outside_reach"] for r in mixed),
            "wave_blocked": sum(r["wave_cost_exceeds_pair"] for r in mixed),
            "ruled_out": sum(r["pair_alone_ruled_out"] for r in mixed),
        }

    # Exclusive native node times from the separate fixed stock profile.
    shares = []
    for c in d["profile"]["diagnosis"]["clocks"]:
        ns = sum(
            v
            for k, v in c["ops"].items()
            if k.startswith(("MUL_MAT_ID/q4_K/", "MUL_MAT_ID/q5_K/"))
        )
        need(0 < ns < c["pair_ns"] < c["wave_ns"], "invalid exposure")
        shares.append(
            {"expert_ns": ns, "pair": ns / c["pair_ns"], "wave": ns / c["wave_ns"]}
        )

    tip = memory.diagnose(d)
    current = panels["106"]
    return {
        "parent_lesson": sha(encode(tip)),
        "fixed_other_work": True,
        "panels": panels,
        "experts_in_10_plus_6": shares,
        "observe": tip["next"],
        "include_first_group_and_decode": current["ruled_out"] == current["mixed"] > 0,
        "separate_prior_losses": True,
        "cause_confirmed": False,
        "advisory_only": True,
        **memory.p.plan.DENY,
    }


def report(folder):
    data = memory.reconcile(memory.read(folder))
    result = diagnose(data)
    need(
        encode(memory.diagnose(data)) + b"\n"
        == (folder / "lesson106.json").read_bytes(),
        "stale transfer lesson",
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(encode(report(parser.parse_args().evidence)).decode())
