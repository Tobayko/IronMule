"""Learn from all eight V416 images and preregister a six-build crossover."""

import json

from ironmule import matrix_experiment as experiment
from ironmule._experience_store import encode, sha

from . import dream_matrix410 as prior
from .dream_match import need

PROTOCOL = "94e89cdab1b1ad9c923c1e77de22f7f3a170e85f92c1cbc4a783068e6c90f47d"
PINS = {
    "machine416.json": "7243f3ab14e9173e799823bb19202a3316bc143bc90448c17bb0b6988cfb9c5e",
    "protocol417.md": PROTOCOL,
    "policy410.json": "0b65994749745288a3aa872109d9d198f10ef063d639692c0f7bbc059a5bfbdf",
}
METRICS = (
    "loop_sites",
    "registers",
    "shared_bytes",
    "forks",
    "extra_bank_rounds",
    "shared_waves",
    "matrix_loads",
    "scalar_loads",
    "consumer_half",
    "producer_half",
    "instructions",
    "address_slice",
    "store_sites",
)
PARENTS = ("lx", "x")
ACTIONS = ("m", "b", "mb")
ARMS = tuple(parent + action for parent in PARENTS for action in ACTIONS)


def learn(table, design):
    responses = {k: {m: row[m] for m in METRICS} for k, row in table.items()}
    contrast = experiment.factorial(responses, "lxy", prior.CONTROL)
    for k, row in table.items():
        spec = design["cases"][k]
        need(
            row["dynamic_execution"] is row["qualified"] is False
            and row["sum_order"] == list(range(8))
            and row["consumer_half"] == spec["consumer_half"]
            and row["producer_half"] == spec["producer_half"]
            and row["scalar_loads"] == spec["rhs_scalar"]
            and row["matrix_loads"] == 4 + spec["rhs_matrix"]
            and row["shared_bytes"] == spec["shared_bytes"],
            "disproved layout assumption",
        )
    candidates = [
        k for k, v in table.items() if v["straight_loop"] is True and v["forks"] == 0
    ]

    def pick(metric, secondary):
        return min(candidates, key=lambda k: (table[k][metric], table[k][secondary], k))

    by_length = pick("loop_sites", "registers")
    by_space = pick("registers", "loop_sites")
    primary = design["prediction_minimum_sites"]
    shortest = min(v["loop_sites"] for v in table.values())
    return {
        "factorial": contrast,
        "parents": [by_length, by_space],
        "omitted": [k for k in sorted(table) if k not in candidates],
        "predicted": primary,
        "static_regret_sites": table[primary]["loop_sites"] - shortest,
        "regret_ns": None,
        "register_delta_against_shortest": table[primary]["registers"]
        - table[by_length]["registers"],
    }


def plan(raw):
    for k, digest in PINS.items():
        need(type(raw[k]) is bytes and sha(raw[k]) == digest, "matrix frontier drift")
    table = json.loads(raw["machine416.json"])
    design = json.loads(raw["policy410.json"])
    need(encode(design) + b"\n" == raw["policy410.json"], "different first plan")
    learned = learn(table, design)
    need(tuple(learned["parents"]) == PARENTS, "frontier changed")
    cases = {}
    controls = {}
    for parent in learned["parents"]:
        row = table[parent]
        spec = design["cases"][parent]
        need(spec["x"] and not spec["y"], "different coefficient storage")
        schedule = experiment.producers(spec["row"])
        env = experiment.sm86(row["registers"], row["shared_bytes"])
        model = row["bank_model"]["write_D"]
        need(
            schedule["parent"]["extra_bank_rounds"]
            == model["extra_bank_rounds"]
            == row["extra_bank_rounds"]
            > 0
            and model["peak"] == schedule["parent"]["peak"]
            and schedule["selected"] is not None
            and env["next_min_blocks"] is not None,
            "no new probe",
        )
        controls[parent] = {
            "code": row["code"],
            "entry": row["entry"],
            "resources": env,
            "writers": schedule,
        }
        for action in ACTIONS:
            arm = parent + action
            mapped = "m" in action
            bounded = "b" in action
            writers = schedule["selected" if mapped else "parent"]
            cases[arm] = {
                **spec,
                "arm": arm,
                "parent": parent,
                "row_order": writers["row_order"],
                "mapping": writers["terms"] if mapped else [],
                "bounds": env["next_min_blocks"] if bounded else None,
                "prediction": {
                    "max_sites": row["loop_sites"] + 6 if mapped else None,
                    "max_registers": env["next_registers"] if bounded else None,
                    "extra_bank_rounds": writers["extra_bank_rounds"],
                },
            }
    return {
        "schema": "ironmule.matrix-frontier/1",
        "protocol": PROTOCOL,
        "inputs": PINS.copy(),
        "learned": learned,
        "controls": controls,
        "order": list(cases),
        "cases": cases,
        "evidence": "static_only",
        "adopt": False,
        "device_execution": False,
        "grant": False,
        "g2": False,
    }
