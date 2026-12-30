"""One stock-only falsification of the previous CPU timing signal."""

from pathlib import Path
from statistics import median

from ironmule._experience_store import encode, sha
from ironmule.factual_gate import FactCase

from . import dream_selective_meta as prior

trial = prior.trial
trace = trial.native.trace
need = trial.need
DENY = trial.DENY
SEEDS = tuple(range(72001, 72013))
COUNTRIES = (
    ("Belgium", "Brussels"),
    ("Russia", "Moscow"),
    ("Argentina", "Buenos Aires"),
    ("Mexico", "Mexico City"),
    ("Greece", "Athens"),
    ("Sweden", "Stockholm"),
    ("Norway", "Oslo"),
    ("Denmark", "Copenhagen"),
    ("Ireland", "Dublin"),
    ("Turkey", "Ankara"),
    ("Egypt", "Cairo"),
    ("Finland", "Helsinki"),
)
ARMS = "APXD"
ROOT = Path(__file__).absolute().parent


def tasks(seed):
    country, capital = COUNTRIES[SEEDS.index(seed)]
    case = FactCase(
        f"{seed}:capital",
        "facts",
        f"What is the capital city of {country}? Reply with the answer only.",
        capital,
        (
            f"The capital city of {country} is {capital}",
            f"The capital of {country} is {capital}",
            f"{capital} is the capital of {country}",
        ),
    )
    p = trace.prompts
    return (
        p._workload(seed)[1][-1][0],
        p.Task(case.key, case.prompt, case.expected, p.MAX_TOKENS, case),
    )


def schedule():
    for i, seed in enumerate(SEEDS):
        start = (i + i // 4) % 2
        order = "".join(ARMS[(i + k) % 4] for k in (0, 1, 3, 2))
        for lead in (start, 1 - start):
            yield seed, lead, order if not lead else order[::-1]


def fit(cells):
    """Use only the first event, before the V71 intervention can start."""
    need(
        [(r["seed"], r["lead"], r["order"]) for r in cells] == list(trial.schedule()),
        "old schedule",
    )
    samples = {0: [], 1: []}
    for r in cells:
        i = r["lead"]
        neutral = "SL"[i]
        need(
            not trial.POLICY[neutral][i] and r["arms"][neutral]["hits"][i] == 0,
            "prior event",
        )
        a, x, p = (
            r["arms"][k]["clock"]["first" + trial.WIDTHS[i]]
            for k in ("A", "X", neutral)
        )
        need(all(type(v) is int and v > 0 for v in (a, x, p)), "old times")
        samples[i].append((abs(a - x) / (a + x), int(p > min(a, x))))

    def summarize(rows):
        return {
            "n": len(rows),
            "margin": median(t for t, _ in rows),
            "loss_probability": (sum(v for _, v in rows) + 0.5) / (len(rows) + 1),
        }

    return {
        **{trial.WIDTHS[i]: summarize(v) for i, v in samples.items()},
        "pooled": summarize(samples[0] + samples[1]),
    }


def propose(result, diagnosis):
    need(
        diagnosis == prior.diagnose(result)
        and diagnosis["next_diagnostic"] == "measure_control_variation_before_dispatch"
        and diagnosis["routes"]["S"]["prior_losses"] > 0
        and result["receipts"] == prior.PIN,
        "prior diagnosis",
    )
    old = {t.prompt for s in trial.SEEDS for t in trial.tasks(s)}
    old.update(
        t.prompt for s in trial.native.pair.SEEDS for t in trial.native.pair.tasks(s)
    )
    fresh = {t.prompt for s in SEEDS for t in tasks(s)}
    need(len(fresh) == 2 * len(SEEDS) and not old & fresh, "task overlap")
    return {
        "parent": sha(encode(diagnosis)),
        "training_receipt": prior.PIN,
        "forecast": fit(result["report"]["cells"]),
        "prompts": {str(s): sha(encode([t.prompt for t in tasks(s)])) for s in SEEDS},
        "blocks": [list(x) for x in schedule()],
        "slot_ns": trial.LIMIT_NS,
        "max_sweeps": 1,
        "modified_arms": [],
        "unmetered": "D",
        "target": "first_leading_pick",
        "zero_change_loss_prior": [2, 3],
        "training_allowed": False,
        **DENY,
    }


def scope():
    return {
        "source": {
            filename: sha((ROOT / filename).read_bytes())
            for filename in (
                "dream_noise.py",
                "dream_noise_worker.py",
                "dream_noise_collect.py",
            )
        },
        "parent": prior.PIN,
    }


def record(db, kind):
    items = list(db.entries(kind="noise." + kind))
    need(len(items) <= 1 and all(not row["imported"] for row in items), "noise history")
    return items[0] if items else None


def parent(db):
    result = prior.study._record(db, "result")
    diagnosis = prior.study._record(db, "diagnosis")
    need(
        result
        and diagnosis
        and diagnosis["dependencies"] == [result["id"]]
        and sha(db.read_artifact(result["id"], "pairs.json")) == prior.PIN,
        "unbound history",
    )
    return diagnosis["id"], propose(result["payload"], diagnosis["payload"])
