"""One bounded CPU mechanism study selected by the preceding Dream diagnosis."""

from ironmule._experience_store import encode, sha

from . import dream_noise as prior
from . import dream_noise_study as study

need, trace, DENY, ROOT = prior.need, prior.trace, prior.DENY, prior.ROOT
SEEDS = (73036, 73003)
LOADS = ("all_16", "55_26", "copy_2", "copy_4", "copy_8", "copy_16", "singleton")
SPLITS = {"R": (31,), "S": (26,), "U": (31, 26)}
DECISION = "a80006a3733243dd912942f749f24e3fedbeb0519439da9954e7425b0cfab940"


# The local journal id includes storage metadata. Pin the content for portable replay.
def tasks(seed, name):
    i = SEEDS.index(seed)
    need(name in LOADS, "load")
    if name in LOADS[:2]:
        return trace.prompts._workload(seed)[1][LOADS.index(name)]
    n = 1 if name == "singleton" else int(name.split("_")[1])
    out = []
    for j in range(n):
        long = (j % 2) ^ i
        five = ((j + 1) // 2) % 2
        value = str(10000 + seed + j if five else (j // 2 + 2 * i) % 9 + 1)
        prompt = f"Copy the value A. A = {value}."
        if not five:
            prompt += " Use digits only."
        if long:
            prompt += " Ignore B = " + "1" * 24 + "."
        out.append(trace.prompts.Task(f"{seed}:{name}:{j}", prompt, value, 32))
    return out


def schedule():
    for s, seed in enumerate(SEEDS):
        for direction in (s, 1 - s):
            for name in LOADS if not direction else LOADS[::-1]:
                order = "AFRPDUSX" if name == "all_16" else "APFDX"
                yield seed, name, direction, order[::-1] if direction else order


def scope():
    return {
        "source": {
            f: sha((ROOT / f).read_bytes())
            for f in ("dream_wave.py", "dream_wave_worker.py", "dream_wave_collect.py")
        }
    }


def record(db, kind):
    rows = list(db.entries(kind="wave." + kind))
    need(len(rows) <= 1 and all(not r["imported"] for r in rows), "wave history")
    return rows[0] if rows else None


def parent(db):
    row = prior.record(db, "decision")
    gpu = prior.record(db, "http")
    cpu = prior.record(db, "result")
    need(
        row and cpu and gpu and row["dependencies"] == [cpu["id"], gpu["id"]],
        "missing wave parent",
    )
    p = row["payload"]
    t = p["trace_plan"]
    need(
        encode(p) == encode(study.combine(cpu["payload"], gpu["payload"]))
        and sha(encode(p)) == DECISION
        and t["include"] == list(LOADS)
        and t["scope"] == "first16"
        and t["max_sweeps"] == 1
        and not t["read_future_outputs"]
        and not p["repeat_allowed"],
        "trace mandate",
    )
    return row["id"], {
        "decision": sha(encode(p)),
        "plan": t,
        "loads": {
            f"{s}.{name}": sha(
                encode([[x.key, x.prompt, x.expected, x.limit] for x in tasks(s, name)])
            )
            for s in SEEDS
            for name in LOADS
        },
        "blocks": [list(x) for x in schedule()],
        "split": {k: list(v) for k, v in SPLITS.items()},
        "deadline_ns": 30_000_000_000,
        "expected_split_effect": "later_first_55",
        "expected_critical_path": "shared_decode",
        "http_equivalent": False,
        "training_allowed": False,
        **DENY,
    }
