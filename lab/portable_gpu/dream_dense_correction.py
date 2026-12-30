"""Admit fresh balanced calibration only after excluding the failed protocol."""

from ironmule._experience_store import encode, sha

from . import dream_dense_archive as prior
from . import dream_dense_study as study
from .dream_match import need

PLAN = "bd40a26756e43828b1eb213a0acfcf2a01bc29403d2f20859d58d4d9eb57a6af"
MODULE = "lab.portable_gpu.dream_dense_williams"
panel = prior.panel
same = prior.same
load = prior.load


def design(raw):
    need(sha(raw["plan342.json"]) == PLAN, "unknown corrective design")
    plan = load(raw, "plan342")
    invalid = prior.quarantine(raw)
    same(invalid, load(raw, "invalid340"))
    freeze = load(raw, "freeze341")
    last = panel.delivery.unpack(raw["monitor340.z"])
    need(
        max(r["end"]["end"] for r in last.values()) < plan["stamp"]
        and plan["order"] == sha(raw["order342.json"])
        and plan["invalid"] == sha(raw["invalid340.json"])
        and plan["analysis"] == sha(raw["freeze341.json"])
        and freeze["sha256"] == sha(raw["hypotheses341.md"])
        and freeze["analysis"] == plan["frozen"]["dream_dense_study.py"]
        and freeze["pilot"] == plan["prior"] == prior.PLAN
        and freeze["stamp"] < load(raw, "qualified340")["stamp"]
        and plan["runner"] == sha(raw["launch342.py"])
        and plan["sandbox"] == sha(raw["record342.py"]),
        "changed correction",
    )
    same(plan["sequence"], [v[2] for v in prior.sequence(True, 342)])
    same(plan["binaries"], panel.BINARY)
    same(plan["cases"], panel.CASES)
    same(plan["stress"], panel.SHAPES)
    for name, digest in plan["frozen"].items():
        need(sha((prior.ROOT / name).read_bytes()) == digest, "analysis changed")
    order = load(raw, "order342")
    same(
        order,
        [[panel.order(case, node, 8, 342) for node in range(4)] for case in range(6)],
    )
    panel.balanced([row[1::6] for group in order for row in group], 342)
    staged = load(raw, "staged340")
    for module, digest in (
        (prior.MODULE, load(raw, "plan340")["worker"]),
        (MODULE, plan["worker"]),
    ):
        need(
            sha((prior.ROOT / (module.split(".")[-1] + ".py")).read_bytes()) == digest,
            "changed worker",
        )
        staged[module.replace(".", "/") + ".py"] = digest
    return plan, sha(encode(staged)), invalid


def disjoint(raw):
    prompts = set()
    activations = set()
    for study_id in (340, 342):
        for i in range(2):
            wave = panel.delivery.unpack(raw[f"wave{study_id}-exact-{i}.z"])
            for sample in wave["panels"]:
                prompts.update(row["prompt"] for row in sample["inputs"])
                activations.update(node["witness"][1] for node in sample["probes"])
    need(len(prompts) == 20 and len(activations) == 48, "reused input or activation")


def evidence(raw, timed):
    plan, staged, invalid = design(raw)
    q, sessions, held, resources = prior._sessions(
        raw, timed, 342, plan, staged, 0, MODULE, PLAN
    )
    disjoint(raw)
    before = invalid["preflight"]["checked"]
    same(q["checked"], before | {"operands": q["checked"]["operands"]})
    need(q["checked"]["operands"] != before["operands"], "recycled operands")
    return q, panel.evaluate(sessions, held, revision=342) if timed else {}, resources


def score(raw):
    """Same frozen scoring functions, with a new study identity and inputs."""
    q, values, usage = evidence(raw, True)
    programs = load(raw, "programs340")["programs"]
    series = study.observations(values, programs)
    traces = {}
    for k in range(1, 9):
        selected = [s for s in series if s["program"] == k]
        traces[str(k)] = {
            "overall": study.aggregate(selected),
            "cases": [
                study.aggregate(v for v in selected if v["case"] == i) for i in range(6)
            ],
        }
    need(
        len(series) == 192
        and all(item["overall"]["n"] == 48 for item in traces.values()),
        "incomplete set",
    )
    passing = [int(k) for k, v in traces.items() if v["overall"]["passed"] == 48]
    usage.update(
        measured_wall_ns=sum(sum(r["overall"]["total"]) for r in traces.values()),
        measured_cpu_ns=sum(sum(r["overall"]["cpu"]) for r in traces.values()),
        windows=6 * len(series),
        outputs_tested=48 * q["checked"]["real_outputs_per_program"],
    )
    return {
        "protocol": PLAN,
        "checked": q["checked"],
        "ordered_results": sha(encode(series)),
        "traces": traces,
        "contrasts": study.contrasts(programs, series),
        "eligible_isolated_only": passing,
        "resource": usage,
        "no_training_on_future_service": True,
        "cpu_matrix_only": True,
        "adopt": False,
        "g2": False,
        "usd": 0,
    }, series
