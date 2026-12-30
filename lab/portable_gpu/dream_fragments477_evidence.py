"""Join the four paired J16 interventions without attributing device latency."""

from ironmule._experience_store import encode, sha

from . import dream_fragments476_study as logic
from .dream_match import need

gen = logic.gen
same = logic.same
get = logic.get


def records(raw, report, learning):
    plan = get(raw, "policy469")["trials"]
    source = get(raw, "begin469")["sources"]
    build = get(raw, "attest471")["builds"]
    previous = get(raw, "attest448")["images"]
    routed = get(raw, "attest473")["rows"]
    ptx = get(raw, "result474")["programs"]
    machine = get(raw, "result475")["programs"]
    decision = report["decision"]
    forecasts = report["forecasts"]["all"]
    tests = learning["account"]["by_program"]
    table = {}
    for k in gen.ARMS:
        proposal = plan[k]
        parent = gen.ancestor(k)
        direct = parent[:-1] + "0"
        refs = decision["decisions"][k]
        effects = decision["groups"][parent]["effects"]
        evidence = report["evidence"][k]
        checks = {name: forecasts[k + "/" + name] for name in proposal["forecast"]}
        same(proposal["forecast"], {i: v["predicted"] for i, v in checks.items()})
        same(
            [refs["comparisons"][j]["from"] for j in ("matched", "direct")],
            [parent, direct],
        )
        questions = [i for i, x in enumerate(effects) if k in (x["from"], x["to"])]
        need(
            questions
            and proposal["parent"] == parent
            and proposal["direct"] == direct
            and build[k]["header"] == source[k]["header"]
            and machine[k]["owner"] in (parent, *gen.ARMS)
            and ptx[k]["values"] == machine[k]["fused"] == 835584
            and not routed[k]["actual_device"]
            and refs["structural_hit"] is (not refs["vetoes"])
            and machine[k]["strict"] == (k not in get(raw, "result475")["vetoed"]),
            "inconsistent J16 experience",
        )
        need(
            machine[k]["strict"] or not refs["structural_hit"],
            "unqualified physical result",
        )
        table[k] = {
            "code_parent": parent,
            "previous_code": previous[parent]["section"],
            "direct": direct,
            "code": build[k]["code"],
            "header": build[k]["header"],
            "bound": proposal["bound"],
            "steps": proposal["steps"],
            "window": proposal["window"],
            "changed_schedule": proposal["schedule"],
            "expected": checks,
            "misses": [q for q, x in checks.items() if x["miss"]],
            "cpu_owner": proposal["cpu"],
            "ptx_owner": ptx[k]["owner"],
            "machine_owner": machine[k]["owner"],
            "physical_evidence": sha(encode(evidence)),
            "issued_name_record": routed[k]["digest"],
            "new_addresses_checked": evidence["direct_witness"],
            "private_traffic": [evidence["local_stores"], evidence["local_loads"]],
            "measured_counts": report["measures"][k],
            "references": refs["comparisons"],
            "partition_deltas": refs["partitions"],
            "interventions": questions,
            "hard_vetoes": refs["vetoes"],
            "status": "blocked" if refs["vetoes"] else "static_candidate_only",
            "worker_ns": tests[k],
            "service_reward": None,
            "transfer": None,
            "latency_attribution": None,
            "adopt": False,
        }
    return table


def pack(raw):
    report = get(raw, "result476")
    learning = get(raw, "learned476")
    earlier = get(raw, "report467")
    exposure = get(raw, "exposure468")
    built = get(raw, "attest471")
    first = get(raw, "result474")
    second = get(raw, "result475")
    linked = get(raw, "linked476")
    programs = records(raw, report, learning)
    comp = report["decision"]
    same(learning["study"], sha(encode(report)))
    same(
        sorted(comp["hits"]),
        sorted(k for k, v in programs.items() if not v["hard_vetoes"]),
    )
    same(earlier["cpu_capture"]["evidence"], sha(raw["expected414.json"]))
    same(
        [
            len(programs),
            len(comp["groups"]),
            first["repeated_successes"],
            exposure["pair55"]["exposed_ns"],
        ],
        [20, 4, 0, 0],
    )
    need(
        not learning["primary_learning_advantage"]
        and not learning["full_design_unique"]
        and learning["no_deployment"]
        and not learning["account"]["complete_wall_cost"]
        and not second["service"]
        and not report["device_execution"]
        and report["fully_checked"],
        "incorrect trial classification",
    )
    return {
        "schema": "ironmule.fragment-interventions/1",
        "scope": "CPU projections, compiled SM86 objects and correlated instruction simulations",
        "lineage": {
            "journal_parent": sha(encode(get(raw, "lesson467"))),
            "compiler_parent": sha(encode(get(raw, "lesson449"))),
            "local_service_generation": None,
            "hardware_qualification": False,
        },
        "device_requested": "SM86 offline",
        "operator": "Q4_K gate/up projection",
        "width": 16,
        "cpu_capture": earlier["cpu_capture"],
        "compiler": get(raw, "begin469")["toolchain"],
        "historical_exposure": exposure,
        "hypothesis": "shorter_fragment_lifetimes_or_register_cap_allow_second_resident_block",
        "attribution": "compiler output and instruction counts at fixed inputs only",
        "device_cause": None,
        "controls": report["controls"],
        "programs": programs,
        "cpu_values": built["host"]["oracle"]
        * len({x["cpu_owner"] for x in programs.values()}),
        "ptx_values": first["values"],
        "sm86_values": second["fused"],
        "preactivation_commitment": linked["binding"],
        "independent_replications": 0,
        "activation_math": False,
        "physical_vetoes": second["vetoed"],
        "ablations": comp["groups"],
        "static_only": comp["hits"],
        "misses": report["forecasts"]["misses"],
        "explicit_errors": report["forecasts"]["explicit_errors"],
        "budget": learning["account"],
        "exploratory_search": learning["exploratory"],
        "full_learning_comparison": False,
        "recovery": first["boot"],
        "rejected_negative": first["missed_negative"],
        "new_gpu_actions": 0,
        "watcher": "no qualifying service run",
        "adopt": False,
        "g2": False,
        "predicted_speed": None,
        "throughput": None,
        "ttft": None,
        "service": False,
        "next": "pause",
    }
