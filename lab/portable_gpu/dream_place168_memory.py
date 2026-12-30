"""Persist a diagnostic exclusion and audit predictions without changing the ranker."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_charge165 as charge
from . import dream_ggml164_memory as prior
from . import dream_place166 as zone
from . import dream_place166_build as build
from . import dream_place167 as study
from .dream_match import need

p = prior.p
source = prior.source
PARENT = "500bcd8ac12f8cd4e1b12bd1560a04e62ba9e3ecf46e37424e3cc65e19f44e92"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    k: prior.PINS[k] for k in ("study163.json", "ablation.txt", "receipts161.json")
}
PINS = {
    "pre165.md": "df14863f0b293b9e36ceea1887923949cd71202201601884c1816f923bd55336",
    "backlog165.md": "a0b4aa6473d4680f129766989e0f9b01cee401db94437e96e63536d12606ac72",
    "pre166.md": "1389596b47d61f605b1edeefaceb8bdb3e9f2117c44e94536c9904b10cd160a3",
    "preflight.md": "94f88739a9c07fc6ef4ed5e062022f6452655a5912dfff853de728714e2f8df7",
    "lesson164.json": "56397616f387686c6a646e694a5a5b307e6b0ea2a58e7566a7bffb3afd44b731",
    "charge165.json": "53bc21dfd75432f64e3f905045af23e7cdafdbfc49bdf1b1b5ff72ffed1ec81f",
    "topology166.json": "03532fecc1621080bb5485a1b0b609736b601cd352c8aa4099bfc02c1161faba",
    "receipts166.json": "e87a33e6cfa54cd4796363119f59a685412c5f42cc1f9a0f3f422fe63344620a",
    "stock.txt": "080422f902ca8db579b7abaab782075aa410ed495a050e05833823816da1719a",
    "check.txt": "ac34289c1d7bd57f90ecfe3782c34f1cff50f81657a93467e4bc14a13181da74",
    "lifecycle.txt": "b7ece8701018426afe6e4d86a96ea5e5a41699b43df1937cfd8b97f6750e0a2d",
    "run.txt": "fce171059e78148dc6f788c63c7cbecf472db84dc883b71638d8b35a4eb00de1",
    "study167.json": "3da7a93a9d5460a11a84445783f3f5f22652438227ff731a5cdd80facc1646d4",
}
OTHER = {
    "tests/engine/test_dream_place166.py": "c2b23537f6f7c2f1d289607506eb98f006a70c27096110afec07dbd8d792b29a",
    "lab/portable_gpu/dream_ggml161.cpp": "d8f85482f7555b96b0ff6ae3eeb7ee0fbf7982db787687aa90cf494abfe3a95f",
    "lab/portable_gpu/dream_ggml161.hpp": "5810103088f3af317d976cbf8655d67fa2cd0551e1c7c35848ada9c5fb71caac",
    "lab/portable_gpu/dream_worker160.hpp": "ebed44695b5ff9687fd33ce6b2c4667ec45b87d321a69809d6bae05b8b7971ce",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def refusals(data):
    """Check individual structural faults independently of the outer hash."""
    lines = data.splitlines(keepends=True)

    def change(n, index, value):
        cols = lines[n].split()
        cols[index] = str(value).encode()
        return b" ".join(cols) + b"\n"

    edits = {
        "crossed": {1: lines[9], 9: lines[1]},
        "duplicate": {9: lines[1]},
        "missing": {1: b""},
        "stale": {18: lines[1]},
        "ticket": {1: change(1, 7, 0)},
        "worker": {1: change(1, 12, 0)},
        "wrong_helper": {9: change(9, 13, 0)},
        "wrong_team": {17: change(17, 7, 10)},
        "switched_lead": {0: change(0, 8, 2)},
        "wrong_mode": {0: change(0, 5, 3)},
        "bind_overlaps_graph": {0: change(0, 15, lines[0].split()[12].decode())},
        "misordered": {0: lines[34]},
        "quant": {1: change(1, 14, 55)},
        "cross_lane_cpu": {1: change(1, 17, 0)},
        "pulse": {1: change(1, -1, 1)},
        "shutdown": {len(lines) - 1: b""},
        "extra": {len(lines) - 1: lines[-1] + lines[-1]},
    }
    for name, e in edits.items():
        bad = b"".join(e.get(k, line) for k, line in enumerate(lines))
        need(bad != data, "ineffective fault")
        try:
            zone.parse(bad, "run")
        except ValueError:
            continue
        raise ValueError("unrejected fault " + name)
    return sorted(edits)


def attest(raw, receipts):
    """Separate execution identity, transport, protocol and the V166 exclusion."""
    expected = {
        "driver": build.BASE_DRIVER,
        "life-driver": build.DRIVER,
        "exe-stock": build.IMAGES["stock"],
        "exe-check": build.EXCLUDED,
        "life-exe-lifecycle": build.IMAGES["lifecycle"],
        "life-exe-run": build.IMAGES["run"],
    }
    need(
        {k: v["digest"] for k, v in receipts["objects"].items()} == expected
        and all(min(v["ns"], v["bytes"]) > 0 for v in receipts["objects"].values())
        and receipts["source"]
        == [sha(zone.source(flag)) for flag in (False, True)]
        == [build.BASE_SOURCE, build.SOURCE],
        "changed inputs",
    )
    programs = {**build.IMAGES, "check": build.EXCLUDED}
    need(
        set(receipts["stages"]) == set(programs)
        and "check" not in build.MENU
        and build.EXCLUDED not in build.IMAGES.values(),
        "wrong study",
    )
    counts = {}
    for name, bundle in receipts["stages"].items():
        data = raw[name + ".txt"]
        start = {
            "program": programs[name],
            "menu": zone.schedule(name).decode(),
            "prior": PINS["pre166.md"],
            "guest": PINS["topology166.json"],
        }
        if name in ("lifecycle", "run"):
            start["lifecycle"] = PINS["preflight.md"]
        excluded = name == "check"
        need(
            bundle["start"] == start
            and bundle["stderr"] == "repack: repack tensor  with q4_K_8x8\n"
            and bundle["transport"]
            == {
                "stdout": sha(data),
                "stderr": sha(bundle["stderr"].encode()),
                "children": [-9] if excluded else [0],
            },
            "unexpected exit or unregistered session",
        )
        rows = zone.parse(data, name)
        if excluded:
            need(
                "record" not in bundle and len(rows) == 32,
                "technical failure was admitted",
            )
            continue
        record = bundle["record"]
        need(
            record["digest"] == sha(data)
            and record["start"] == sha(encode(start) + b"\n")
            and record["binary"] == programs[name]
            and record["references"] == build.REFS
            and record["ns"] > 0,
            "changed reference or process",
        )
        counts[name] = len(rows)
    need(counts == {"stock": 4, "lifecycle": 32, "run": 192}, "missing panel")
    return counts


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    need(
        all(
            sha((Path(__file__).parents[2] / name).read_bytes()) == digest
            for name, digest in OTHER.items()
        ),
        "changed supporting source",
    )

    def parse(name):
        return source.PARSE(raw[name + ".json"])

    parent = parse("lesson164")
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["forecast_rejected"] is True
        and not any(parent[k] for k in p.plan.DENY)
        and parent["trial"]
        == INPUTS["ablation.txt"]
        == parse("receipts161")["ablation"]["record"]["digest"]
        and parent["observation"] == parse("study163")["decision"],
        "missing veto",
    )
    before = charge.audit(raw["ablation.txt"], raw["study163.json"])
    need(
        encode(before) + b"\n" == raw["charge165.json"]
        and before["equal_controls_possible"] == 0,
        "wrong charge model",
    )
    guest = parse("topology166")
    need(
        guest["virtual"] is True
        and guest["affinity"][:4] == list(range(4))
        and [
            [c["shared_cpu_list"] for c in cpu["cache"] if c["level"] == "2"]
            for cpu in guest["cpus"][:4]
        ]
        == [["0-1"], ["0-1"], ["2-3"], ["2-3"]],
        "foreign topology",
    )
    receipts = parse("receipts166")
    counts = attest(raw, receipts)
    report = study.audit(raw["run.txt"])
    need(encode(report) + b"\n" == raw["study167.json"], "changed analysis")
    return before, counts, report, refusals(raw["run.txt"]), receipts


def diagnose(reports):
    before, counts, report, rejected, receipts = reports
    cases = report["rows"][1::2]
    totals = {
        k: sum(r[k] for r in cases)
        for k in ("prepare", "sync", "evaluate", "post", "other", "wall", "bind_ns")
    }
    need(len(cases) == 96 and all(t["trial"] % 2 for t in cases), "wrong subset")
    both = sum(
        all(c["primary"]["both"] for c in report["comparisons"][j : j + 2])
        for j in range(0, 32, 2)
    )
    scores = report["forecast"]
    robust = report["hypothesis_supported"]
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["run.txt"],
        "level": "isolated_real_cpu_backend_synthetic_tensors",
        "scope": {
            "guest": PINS["topology166.json"],
            "placements": [list(x) for x in zone.PAIRS],
            "cases": [list(x) for x in zone.CASES],
            "repack": build.b.OBJECTS["hook-profile"],
        },
        "hypothesis": "moving_helper_across_guest_cache_groups_robustly_shortens_graph",
        "equal_control_charge_feasible": before["equal_controls_possible"],
        "observation": report["all"],
        "both_orders": both,
        "unknown_clocks": report["unknown_clocks"],
        "forecast": scores,
        "forecast_rejected": not robust,
        "rows": counts,
        "metric_deltas": [t["primary"] for t in report["comparisons"]],
        "partition_ns": totals,
        "integrity_refusals": rejected,
        "process_ns": {
            k: v["record"]["ns"] for k, v in receipts["stages"].items() if k in counts
        },
        "technical_failure": "excluded_check_adopted_child_sigkill",
        "unresolved": [
            "physical_topology",
            "time_variability",
            "model_transfer",
            "gpu_effect",
            "http_effect",
        ],
        "training_labels": 0,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "independent_fixed_work_arithmetic_vs_streaming_diagnostic"
        if not robust
        else "independent_guest_replication",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "ggml164_memory",
        "charge165",
        "place166",
        "place166_build",
        "place167",
        "place168_memory",
        "ggml161",
        "ggml161_build",
        "ggml162",
        "ggml163",
        "worker160",
        "charge117",
        "native_cpu",
        "expert111_build",
        "expert111_codegen",
        "expert110_profile",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "ggml164_lesson")
        proof = p.plan.record(db, "ggml164_evidence")
        need(
            parent
            and proof
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == PARENT
            and proof["payload"]["pins"] == prior.PINS
            and all(db.read_artifact(proof["id"], k) == raw[k] for k in INPUTS),
            "missing previous study",
        )
        tip = parent
        for key in ("place168_evidence", "place168_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "place168_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "place168_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["run.txt"] and encode(identity) == encode(INPUTS),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "diagnostic_only": tip["required"],
        "avoid": digest,
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": 0,
        **p.plan.DENY,
    }
