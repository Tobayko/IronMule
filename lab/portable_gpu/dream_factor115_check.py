"""Evaluate dedicated controls, order effects and negative controls independently."""

from itertools import permutations
from statistics import median

from . import dream_expert112_check as pair
from .dream_match import need

CASES = [
    [11501, 2, 55],
    [11507, 2, 47],
    [11513, 2, 64],
    [11519, 2, 42],
    [11527, 2, 53],
    [11533, 2, 55],
]
ARMS = ("10", "01", "11")
SLOTS = tuple(permutations(ARMS))
SCHEDULE = {
    "stock": (0,),
    "checked": (1,),
    "exact": (2, 3, 4, 5),
    "timed": tuple(v for k in (3, 4, 5) for v in (2, k, 2))
    + tuple(v for k in (5, 4, 3) for v in (k, 2, 2)),
}
SAN = "138cf0cb597021c139ecb03304bc757f5c673c624eb8dd3dc272ac939aad11c8"
RELEASE = "36f461c96d4f28caf196753ef8be309a670a1874d21787e4f9d89a3747317814"
CLOCKS = pair.METRICS + pair.SLOTS
EXTRA = (
    "expert",
    "head",
    "before_expert",
    "before_head",
    "decode",
    "prefill_other",
    "outer",
)


def measure(row):
    i = CASES.index(row["case"])
    mode = row["mode"]
    need(type(mode) is int and mode in range(6), "bad assignment")
    mask = ("00", "11", "00", *SLOTS[i])[mode]
    q4 = mode if mode < 2 else 3 if mask[0] == "1" else 5
    need(
        row["mask"] == mask and type(row["q4"]) is int and row["q4"] == q4, "wrong pair"
    )
    clocks, parts = pair.measure({**row, "mode": q4})
    head = row["head"]
    if not mode:
        need(head == [] and row["ops"] == [], "instrumented control")
        return clocks
    need(len(head) == 8 and all(type(v) is int for v in head), "missing projection")
    start, end = head[-2:]
    tail = max(lane[-1][3] for lane in row["ops"][-1])
    need(tail <= start < end <= row["window"][1], "misplaced projection")
    need(
        head[:6]
        == [1 + int(mask[1]), end - start, 496640, 496640 if mode == 1 else 0, 0, 0],
        "wrong projection",
    )
    if mode == 1:
        return clocks
    first = min(lane[0][2] for lane in row["ops"][0])
    clocks.update(
        expert=parts["dot"],
        head=end - start,
        before_expert=first - row["window"][0],
        before_head=start - row["window"][0],
        decode=parts["decode"],
        prefill_other=parts["prefill_other"] - (end - start),
        outer=parts["outer"],
    )
    need(
        0 < clocks["before_expert"] < clocks["before_head"]
        and clocks["prefill_other"] >= clocks["before_expert"]
        and sum(
            clocks[k] for k in ("expert", "head", "prefill_other", "decode", "outer")
        )
        == clocks["wall"],
        "double count",
    )
    return clocks


def validate(panel, stage, identity, stock=None):
    binary = {
        "stock": pair.op.base.STOCK,
        "checked": SAN,
        "exact": RELEASE,
        "timed": RELEASE,
    }[stage]
    pair.op.base.panel(panel, stage, identity, binary, CASES, SCHEDULE[stage], stock)
    cursor = 0
    values = []
    for row in panel["records"]:
        values.append(measure(row))
        need(cursor < row["run"][0], "overlap")
        cursor = row["run"][1]
    return values


def bounds(triple):
    a, b, c = triple
    return [b - max(a, c), b - min(a, c)]


def interaction(treatments):
    """Enclose all eight choices of reference, in nanoseconds."""
    x, y, both = [bounds(treatments[m]) for m in ARMS]
    return [both[0] - x[1] - y[1], both[1] - x[0] - y[0]]


def sign(interval, gap=0):
    return int(interval[0] > gap) - int(interval[1] < -gap)


def prefixes(case):
    alarms = []
    for key, arms in (("before_expert", ARMS), ("before_head", ("01",))):
        spread = max(
            abs(d[arm]["ns"][key][0] - d[arm]["ns"][key][2])
            for d in case
            for arm in arms
        )
        for arm in arms:
            ranges = [bounds(d[arm]["ns"][key]) for d in case]
            signs = [sign(r, spread) for r in ranges]
            alarms.append(
                {
                    "clock": key,
                    "arm": arm,
                    "gap_ns": spread,
                    "intervals": ranges,
                    "pause": abs(sum(signs)) == 2,
                    "reversal": sign(ranges[0]) * sign(ranges[1]) == -1,
                }
            )
    return alarms


def contrast(times):
    ns = {k: [t[k] for t in times] for k in CLOCKS + EXTRA}
    savings = {k: 1 - b / min(a, c) for k, (a, b, c) in ns.items() if k in CLOCKS}
    return {
        "ns": ns,
        "saving": savings,
        "misses": [k for k in CLOCKS if savings[k] <= 0],
    }


def analyse(values):
    need(len(values) == len(CASES) * 18, "incomplete trial")
    contrasts = []
    alarms = []
    both = []
    for i, case in enumerate(CASES):
        panel = values[i * 18 : (i + 1) * 18]
        directions = []
        for direction in (0, 1):
            arms = {}
            for slot, mask in enumerate(SLOTS[i]):
                j = slot * 3 if not direction else 15 - slot * 3
                indices = (j, j + 1, j + 2) if not direction else (j + 1, j, j + 2)
                arms[mask] = contrast([panel[v] for v in indices])
            directions.append(arms)
            contrasts.append({"case": case, "direction": direction, "arms": arms})
            both.append(
                {k: interaction({m: arms[m]["ns"][k] for m in ARMS}) for k in CLOCKS}
            )
        alarms.extend({"case": case, **a} for a in prefixes(directions))
    signals = {}
    for k in CLOCKS:
        signs = {sign(r[k]) for r in both}
        signals[k] = next(iter(signs)) if len(signs) == 1 else 0
    summary = {}
    for arm in ARMS:
        viewed = [c["arms"][arm] for c in contrasts]
        metrics = {}
        for k in CLOCKS:
            savings = [r["saving"][k] for r in viewed]
            metrics[k] = {
                "wins": sum(x > 0 for x in savings),
                "median": median(savings),
                "worst": min(savings),
            }
        summary[arm] = {
            "strict": sum(not r["misses"] for r in viewed),
            "metrics": metrics,
        }
    drift = any(a["pause"] for a in alarms)
    clean = summary["11"]["strict"] == len(contrasts)
    return {
        "contrasts": contrasts,
        "interaction_ns": both,
        "prefixes": alarms,
        "common_sign": signals,
        "summary": summary,
        "drift": drift,
        "forecast_hits": summary["11"]["metrics"]["first"]["wins"],
        "next": "pause"
        if drift
        else "fresh_holdout"
        if clean
        else "timing_diagnostics",
        "adopt": False,
        "service_transfer": None,
        "cause_confirmed": False,
    }


def assess(panel, identity, stock):
    return analyse(validate(panel, "timed", identity, stock))
