"""Cross-check the arithmetic, independent machine inspections and transfer test."""

import json

from ironmule import expert_race as race
from ironmule import expert_study as study
from ironmule._experience_store import encode, sha

from . import dream_nibble520_search as search
from . import dream_nibble531_counters as counters
from . import dream_study_cost as timings
from .dream_match import need
from .dream_pairs494_counters import get, same, unpack

ROOT = "c25b4d014a563f1cd2870f3a0060b77de855dabe"


def guard(raw):
    parent = get(raw, "lesson512")
    restored = get(raw, "restored513")
    origin = get(raw, "root513")
    account = get(raw, "account474")
    need(
        sha(encode(parent)) == restored["lesson"] == origin["tip"]
        and parent["trial"] == sha(raw["report512.json"])
        and restored["identity"]
        and restored["entries"] == 391
        and parent["next"] == restored["next"] == "pause"
        and not restored["launch"]
        and not origin["device"]
        and parent["required"]
        == "estimate_transfer_regret_before_accepting_a_learned_prior"
        and not account["launch"]
        and account["release_cents"] == 0
        and len(account["sweeps"]) == 2
        and all(
            r["verified_shutdown"] and r["release_cents"] == 0 and not r["launch"]
            for r in account["sweeps"]
        ),
        "wrong predecessor or cost envelope",
    )
    retained = get(raw, "retained531")
    need(
        set(retained)
        == {
            "freeze515.err",
            "rules517.err",
            "trace517.err",
            "build525.err",
            "cli-test531.err",
        }
        and all(sha(raw[k]) == v[1] and v[1] != v[0] for k, v in retained.items()),
        "missing failed diagnostics",
    )
    scalar = get(raw, "identity514")
    vector = get(raw, "identity524")
    need(
        not any(x[k] for x in (scalar, vector) for k in ("grant", "device"))
        and scalar["coverage"]["accumulations"] == 109707264
        and scalar["coverage"]["finite_half"] == 63488
        and len(scalar["counterexamples"]) == 8
        and min(scalar["counterexamples"].values()) > 0
        and vector["mixed"] == 2097152
        and vector["wrong"] == 0
        and vector["mixed_high_failures"] == 36384
        and vector["checked_high"] == 65536,
        "unsupported numerical claim",
    )
    return {
        "scalar": scalar["coverage"],
        "vector": vector,
        "mutations": len(scalar["counterexamples"]),
    }


def prequential(raw, books, labels, old):
    prior = get(raw, "pre515")
    decision = get(raw, "begin521")
    need(
        sha(raw["pre515.json"]) == raw["decision515.sha"].decode().strip()
        and all(sha(raw[k + ".json"]) == v for k, v in prior["references"].items())
        and prior["digest"] == race.PRIOR
        and not prior["adopt"]
        and not prior["assumed_timing"]
        and decision["decision"] == sha(encode(decision["prior"]))
        and decision["previous"] == sha(raw["begin516.json"])
        and decision["protocol"] == search.PLAN,
        "unfrozen prediction",
    )
    idea = search.propose(books["517"], raw["plan520.md"])
    same(idea, decision["prior"])
    groups = {}
    extra = {}
    for ver, stamp in (("517", "518"), ("522", "523")):
        panels = {}
        for key in race.PANELS:
            paired = key[1] == "p"
            rows = tuple(labels[ver][a.key] for a in race.choices(paired, key[0]))
            cost = books[ver]["work"]["slot_ns"]
            if ver == "517":
                group, record = race.evaluate(old, paired, key[0], rows, cost)
            else:
                group, base, added, runs = search.compare(
                    old, idea, books["517"], key, rows, cost
                )
                extra[key] = added
                record = base | runs
            panels[key] = group
            same(group, get(raw, "summary" + stamp + key))
            need(
                encode(record) == unpack(raw["trace" + stamp + key + ".z"]),
                "changed forecasts",
            )
            for name in race.DREAM:
                initial = prior["plans"][key][name]
                first = record[name]["purchases"][0]
                same(
                    initial["forecast"], record[name]["trace"]["history"][0]["forecast"]
                )
                need(
                    initial["action"] == first["action"]
                    and initial["ticket"] == first["ticket"],
                    "retrospective choice",
                )
        groups[ver] = panels
    first = race.summarize(groups["517"])
    last = search.judge(groups["522"], extra)
    same(first, get(raw, "decision518"))
    same(extra, get(raw, "adaptive523"))
    same(last, get(raw, "decision523"))
    return first, last


def published(raw, first, last, books, coverage, view):
    data = get(raw, "input531")
    reply = json.loads(raw["reply531.json"])
    need(
        study.INPUT == sha(raw["input531.json"]) == reply["input_sha256"]
        and not any(
            reply[k]
            for k in (
                "stored",
                "service",
                "grant",
                "g2",
                "device",
                "usd",
                "production_labels",
            )
        )
        and reply["replayed"] == 256
        and reply["historical_observations"] == 62
        and data["context"]["origin"] == ROOT
        and data["context"]["previous"] == get(raw, "root513")["tip"],
        "incorrect study scope",
    )
    same(data["training"], get(raw, "pre515")["training"])
    for k, ver in (("mask", "517"), ("lift", "522")):
        entry = books[ver]
        same(
            data["steps"][k],
            {
                "records": entry["labels"],
                "source": sha(encode(entry)),
                "slot_ns": entry["work"]["slot_ns"],
                "selected": entry["selected"],
                "failures": entry["veto"],
            },
        )
        summary = reply["structural"][k]
        group = first["policies"] if k == "mask" else last["area_and_slot_eight"]
        need(
            set(summary["policies"]) == set(group) and not summary["strict_advantage"],
            "biased comparison",
        )
        for policy, result in group.items():
            value = summary["policies"][policy]
            need(result["area"] == value["area"], "different utility")
            same(
                value["last"],
                {p: w["best"]["8"] for p, w in result["panels"].items()}
                if k == "mask"
                else result["last"],
            )
    scheduled = [
        point["before"]
        for item in books["522"]["details"].values()
        for point in item["scheduled"].get("pair", [])
    ]
    same(scheduled, data["header"]["scheduled"])
    advice = study._advice(
        *(
            {
                r.action.key: r
                for g in race.PANELS
                for r in study._cohort(data["steps"][k], g)
            }
            for k in ("mask", "lift")
        ),
        scheduled,
    )
    same(advice, reply["diagnosis"])
    proof = data["proof"]
    need(
        proof["image"] == advice["isolated_single"]["code"]
        and proof["arithmetic"] == sha(encode(get(raw, "attested529")))
        and proof["actual"] == coverage["actual"]
        and proof["synthetic"] == coverage["synthetic"]
        and not advice["paired_eligible"]
        and advice["pair_best_minimum_lead"] < advice["pair_minimum_required"]
        and not last["adopt"]
        and not last["further_study"],
        "unsupported transfer",
    )
    same(
        proof["primary"],
        {
            k: view["comparisons"][k]["primary"]["total"]
            for k in ("control", "single", "mixed")
        },
    )
    need(
        set(view["comparisons"]) == set(proof["primary"]) | {"coupled"}
        and view["comparisons"]["coupled"]["primary"]["total"]["delta"]["issued"]
        == -18251450,
        "lost older paired control",
    )
    return advice


def pack(raw):
    arithmetic = guard(raw)
    workers = timings.verified_cost(raw, "531", 662, 33)
    books, labels, old = counters.screen.panels(raw, workers)
    first, last = prequential(raw, books, labels, old)
    coverage, mutants, view = counters.replay(raw)
    advice = published(raw, first, last, books, coverage, view)
    return {
        "source_tree": ROOT,
        "predecessor": sha(raw["report512.json"]),
        "previous_goal": get(raw, "lesson512")["required"],
        "compiler": "CUDA 12.8 / sm_86, offline",
        "reader": "Q4_K J8 K2048, gate/up before GLU",
        "target": "direct_unsigned_high_nibble_with_exact_binary_compensation",
        "workers": workers,
        "arithmetic": arithmetic,
        "coverage": coverage,
        "mutations": mutants,
        "costed_slots_ns": {k: b["work"]["slot_ns"] for k, b in books.items()},
        "vetoes": {k: b["veto"] for k, b in books.items()},
        "prior_examples": len(old),
        "images": sum(len(b) for b in labels.values()),
        "decision": last,
        "diagnosis": advice,
        "comparisons": view["comparisons"],
        "service": False,
        "grant": False,
        "g2": False,
        "next_experiment": advice["next"],
        "new_gpu_actions": 0,
        "usd": 0,
        "learning_advantage": False,
        "hardware_transfer": False,
        "adopt": False,
        "cause_confirmed": False,
        "device_execution": False,
        "ttft": None,
        "tokens_per_second": None,
        "vllm": None,
    }
