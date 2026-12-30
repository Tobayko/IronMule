"""Use the full native ledger to distinguish token delivery from the final decode."""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_census338 as census
from . import dream_census339_memory as prefix
from .dream_match import need

audit = census.audit


def token(rows):
    """The first token is already delivered. No decode time can improve that timestamp."""
    exclusive = Counter()
    clocks = Counter()
    assignments = Counter()
    cpu = Counter()
    rest = Counter()
    for entry in rows:
        call = entry["trace"][-1]
        complete, _ = census.partition(entry)
        elapsed = call["elapsed"]
        need(
            sum(elapsed.values()) == complete["decode"]
            and call["down"]["small"] <= elapsed["down"],
            "invalid decode",
        )
        need(sum(call["down"].values()) <= elapsed["down"], "invalid expert nesting")
        detail = Counter(elapsed)
        down = detail.pop("down")
        detail["down_remaining"] = down - sum(call["down"].values())
        for part, count in call["down"].items():
            detail["down_" + part] = count
        need(
            sum(detail.values()) == complete["decode"]
            and all(n >= 0 for n in detail.values()),
            "double billing",
        )
        for key in ("one", "two"):
            clocks[key] += sum(call[key].values())
        exclusive.update(detail)
        assignments.update(call["routed"])
        cpu.update(call["cpu"])
        rest.update(complete)
    total = sum(exclusive.values())
    wall = sum(rest.values())
    need(
        0 < total == rest["decode"] < wall
        and sum(clocks.values()) + exclusive["native_other"] + exclusive["wrapper"]
        == total,
        "unbalanced decode wall",
    )
    return {
        "traces": len(rows),
        "wall_ns": wall,
        "decode_ns": total,
        "elapsed": dict(exclusive),
        "cpu": dict(cpu),
        "workers": dict(clocks),
        "assignments": dict(assignments),
        "rank": [k for k, _ in sorted(exclusive.items(), key=lambda z: (-z[1], z[0]))],
        "max_share": {k: x / wall for k, x in exclusive.items()},
        "decode_share": {k: x / total for k, x in exclusive.items()},
        "if_twice_wall": {k: x / 2 / wall for k, x in exclusive.items()},
        "if_twice_first": 0,
    }


def diagnose(raw):
    for k in ("attest338.json", *[f"wave336-timed-{i}.z" for i in range(5)]):
        need(sha(raw[k]) == prefix.PINS[k], "foreign graph")
    digests = audit.load(raw, "attest338")
    data = {}
    for part in range(5):
        d = audit.panel.unpack(raw[f"wave336-timed-{part}.z"])
        indices = audit.panel.SPLIT[part]
        for i, group in zip(indices, d["groups"], strict=True):
            need(group["sizes"] == list(audit.panel.CASES[i]), "wrong case")
            data[i] = [
                audit.panel.measure(group["records"][k], audit.panel.CASES[i], True, 1)
                for k in (1, 3)
            ]
    result = {}
    for k, indices in census.SPLITS.items():
        view = token([r for i in indices for r in data[i]])
        prior = digests["groups"][k]
        need(
            view["wall_ns"] == prior["wall_ns"]
            and view["decode_ns"] == prior["partition"]["decode"]
            and view["traces"] == prior["traces"],
            "mismatched baseline",
        )
        pair = prior["scenario"]["head"]["elapsed_ns"]
        wide = sum(
            r["trace"][-1]["elapsed"]["head"]
            for index in indices
            for r in data[index]
            if len(r["trace"][-1]["slots"]) >= 8
        )
        narrow = view["elapsed"]["head"] - wide
        need(
            narrow >= 0
            and 0 < pair + narrow <= pair + view["elapsed"]["head"] < view["wall_ns"],
            "wrong output regime",
        )
        view["head"] = {
            "prefill_ns": pair,
            "decode_under_eight_ns": narrow,
            "decode_wide_ns": wide,
            "eligible_share": (pair + narrow) / view["wall_ns"],
            "if_twice_wall": (pair + narrow) / 2 / view["wall_ns"],
            "if_twice_first": prior["scenario"]["head"]["if_twice_first"],
        }
        result[k] = view
    return {
        "scope": "retrospective_four_block_second_token_cpu",
        "source": prefix.PINS["attest338.json"],
        "windows": result["all"]["traces"],
        "groups": result,
        "adopt": False,
        "cause_confirmed": False,
        "training_labels": 0,
        "g2": False,
        "identity": sha(encode(result)),
    }
