"""One pre-registered 55/26 intervention. No live routing or cloud access."""

from . import dream_parent_replay, dream_take

DENY = dream_take.DENY
TRAIN = (44021, 44117)
VALIDATE = (69001, 69002)
TEST = (69003, 69004, 69005, 69006)
STAGES = (TRAIN, VALIDATE, TEST)
# First bit: simultaneous prefill. Second bit: simultaneous generation.
FACTORS = {"S": (0, 0), "P": (1, 0), "D": (0, 1), "B": (1, 1)}
ORDERS = ("ABXSPD", "DPSBAX")
CONTROL = ("A", "X")  # X denotes the second independent control AA.
PRIOR = "d298c101fc3b4f42db705d338b199ffe4f4ae0618914f341d456c42f1f625373"


def require(ok, label):
    if not ok:
        raise ValueError(f"invalid lane study ({label})")


def blocks(seeds):
    return [(s, i, j) for s in seeds for i in range(2) for j in (i, 1 - i)]


def intervention(previous):
    """Only try a non-waiting intervention on a recurring, two-sided conflict."""
    rows = dream_parent_replay.load()
    devices = set()
    trades = 0
    for row in rows:
        both = True
        for r in row["rounds"]:
            t = r["tail_55_26_ttft_ms"]
            opposite = all(
                t["B"][0] < t[c][0] and t["B"][1] > t[c][1] for c in ("A", "AA")
            )
            trades += opposite
            both &= opposite
        if both:
            devices.add(row["device"])
    require(
        previous["manifest_sha256"] == PRIOR
        and previous["outcome"] == "reject"
        and previous["remaining_sweeps"] == 0
        and len(devices) >= 2,
        "insufficient history",
    )
    return {
        "prior": PRIOR,
        "g1": dream_parent_replay.DIGEST,
        "conflicts": trades,
        "devices_both_orders": len(devices),
        "policy": "two-ready-only",
        "wait_ns": 0,
        "budget_cores": 2,
        "stages": [list(s) for s in STAGES],
        "orders": list(ORDERS),
        "factors": {a: list(v) for a, v in FACTORS.items()},
        "max_sweeps": 1,
        "probe_limit": 3,
        "charge_ns": 10_000_000_000,
        **DENY,
    }
