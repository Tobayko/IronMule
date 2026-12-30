"""Replay a finite off-device search with a separately verified worker ledger."""

import base64
import json

from ironmule import matched_search as selection
from ironmule import program_aliases as aliases
from ironmule import trial_transfer as prior
from ironmule._experience_store import encode, sha
from ironmule.fragment_contrast import WORK

from . import dream_fragments475_checks as audit
from .dream_match import need

gen = audit.gen
get = audit.study.get
PLAN = "c015eb2a4f316f45a41c58c0cf062c46bba800d46e972ca6114b5a8114a6db2d"


def costs(raw):
    a = get(raw, "attest471")
    b = get(raw, "attest473")
    c = get(raw, "result474")
    d = get(raw, "result475")
    jobs = get(raw, "jobs471")
    scripts = json.loads(audit.proof.text(raw["dispatch473.z"], 1 << 20))
    records = {k: base64.b64decode(v, validate=True) for k, v in scripts.items()}
    front = json.loads(audit.proof.text(raw["attest474.z"], 2 << 20))
    back = audit.docs(raw)
    total = (
        a["ledger"]["elapsed"] + b["duration"] + c["elapsed"] + d["cpu_worker_elapsed"]
    )
    runs = a["ledger"]["workers"] + b["checks"] + c["workers"] + d["workers"]
    projections = {
        k: jobs[f"answer470-{k}.json"]["stage"]["elapsed_ns"] for k in gen.CPU
    }
    individual = {}
    for arm in gen.ARMS:
        receipt = a["builds"][arm]
        langs = get(records, "record-" + arm)
        linked = sum(langs[key]["record"]["elapsed_ns"] for key in ("link", "probe"))
        pt = [m for m in front["steps"] if m["arm"] == arm and m["mode"] is None]
        sm = [
            m
            for m in back["steps"]
            if m["arm"] == arm and m["mode"] in ("stress", None)
        ]
        need(
            [v["index"] for v in pt]
            == (list(range(4)) if c["programs"][arm]["owner"] == arm else []),
            "repeated PTX",
        )
        need(
            [v["index"] for v in sm]
            == ([4, 0, 1, 2, 3] if d["programs"][arm]["owner"] == arm else []),
            "repeated SM86",
        )
        individual[arm] = {
            "compiler": receipt["compiler_ns"],
            "disassembly": receipt["disassembler_ns"],
            "fixture": linked,
            "ptx": sum(m["worker"]["elapsed_ns"] for m in pt),
            "sass": sum(m["worker"]["elapsed_ns"] for m in sm),
        }
    allocated = sum(projections.values()) + sum(
        sum(d.values()) for d in individual.values()
    )
    need(
        0 < allocated < total and len(projections) == 12 and len(individual) == 20,
        "unbalanced worker census",
    )
    return {
        "by_program": individual,
        "projection_ns": projections,
        "attributed_ns": allocated,
        "other_ns": total - allocated,
        "elapsed_ns": total,
        "worker_count": runs,
        "accounted_finished_workers_only": True,
        "interrupted_attempt": c["boot"]["interrupted"],
        "interrupted_elapsed_ns": c["boot"]["interrupted_elapsed_ns"],
        "complete_wall_cost": False,
        "recovery_worker_ns": sum(
            w["elapsed_ns"] for w in get(raw, "restoration474")["workers"]
        ),
        "setup_training_and_packaging_ns": None,
        "provider_charge": 0,
    }


def syntax(k):
    b, w, d = map(int, gen.flags(k))
    pref = int(k[-1] == "4")
    x = int(k[-2] == "x")
    coords = (int(d) + int(w), b)
    flags = (b, d, w, b * d, b * w)
    return coords, (
        1,
        *flags,
        x,
        pref,
        x * pref,
        *(x * y for y in flags),
        *(pref * y for y in flags),
    )


def panel(raw, report, account, axes):
    values = report["measures"]
    verdicts = report["decision"]["decisions"]
    rows = []
    for group, side in enumerate(axes):
        for j, k in enumerate(side):
            parent = gen.ancestor(k)
            direct = parent[:-1] + "0"
            stage, features = syntax(k)
            worker = account["by_program"][k]
            need(all(v > 0 for v in worker.values()), "missing independent execution")
            control = gen.cpu_control(k)
            r = prior.Case(
                k,
                get(raw, "attest471")["builds"][k]["code"],
                (group, j),
                features,
                (values[parent]["registers"], values[direct]["registers"]),
                (values[k]["registers"],) * 2,
                verdicts[k]["structural_hit"],
                sum(worker.values()),
            )
            rows.append(
                selection.Experiment(
                    r,
                    control,
                    account["projection_ns"][control],
                    (group, *stage),
                    tuple(
                        (values[parent][v], values[direct][v], values[k][v])
                        for v in WORK
                    ),
                )
            )
    return tuple(rows)


def review(raw, report):
    need(
        sha(raw["protocol476.md"]) == PLAN
        and sha(raw["identity476.md"]) == audit.pre.IDENTITY,
        "wrong design",
    )
    cells = tuple(tuple(prefix + k for prefix in gen.TREATMENTS) for k in gen.PARENTS)
    front = {k: v["owner"] for k, v in get(raw, "result474")["programs"].items()}
    back = {k: v["owner"] for k, v in get(raw, "result475")["programs"].items()}
    keep = aliases.rectangle(cells, front, back)
    account = costs(raw)
    info = {
        "study": sha(encode(report)),
        "plan": PLAN,
        "collision_rule": audit.pre.IDENTITY,
        "account": account,
        "work_targets": list(WORK),
        "full_design_unique": len(keep) == 5,
        "common_treatments": [gen.TREATMENTS[i] for i in keep],
        "excluded": [
            cell[i] for cell in cells for i in range(len(cell)) if i not in keep
        ],
        "primary_learning_advantage": False,
        "exploratory": None,
        "no_deployment": True,
        "no_cost_authority": True,
        "g2": False,
    }
    complete = report["fully_checked"]
    if len(keep) < 2 or not complete:
        return info
    menu = [tuple(cell[i] for i in keep) for cell in cells]

    def make(x, y):
        return panel(raw, report, account, (menu[x], menu[y]))

    result = selection.compare(
        {
            "layout": (make(0, 2), make(1, 3)),
            "phase": (make(0, 1), make(2, 3)),
        }
    )
    total = result["unique_worker_ns"]
    need(total <= account["attributed_ns"], "double charge")
    info["outside_panel_ns"] = account["elapsed_ns"] - total
    if len(keep) < 5 or not account["complete_wall_cost"]:
        info["exploratory"] = result
    else:
        info["primary"] = result
        info["primary_learning_advantage"] = result["within_panel_advantage"]
    return info
