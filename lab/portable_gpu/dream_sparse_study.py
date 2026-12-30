"""Matched interventions and predeclared research routing from verified expert clocks."""

from collections import defaultdict
from itertools import combinations, product
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_dense_study as stats
from . import dream_sparse_valid as archive
from .dream_match import need

FULL = "full"
LAST = "last"
DOMAINS = {FULL: 36, LAST: 12}
LEVELS = ("share", "dot4", "shift")


def charges(experts):
    """Integer work and compulsory source-operand bytes, excluding cache effects."""
    small = [v for v in experts if 0 < v < 8]
    assignments = sum(small)
    groups = len(small)
    blocks_per_output = 2
    multiplier = 2048 * blocks_per_output
    split = sum((v + 3) // 4 for v in small)
    return {
        "histogram": [small.count(i) for i in range(1, 8)],
        "experts": groups,
        "activations": assignments,
        "tiled": sum(experts) - assignments,
        "unique_bytes": 176 * multiplier * groups + 292 * 2 * assignments,
        "weight_decodes_once": assignments * multiplier,
        "weight_decodes_shared": split * multiplier,
        "fewer_decodes": 1 - split / assignments,
    }


def samples(panels):
    """Preserve both directions. No reordering, averaging, or removal of outliers."""
    need(set(panels) == set(range(6)), "missing sparse case")
    tests = []
    for case in range(6):
        group = panels[case]
        for j, block in enumerate(group["values"]):
            schedule = archive.panel.dense.order(case, j, 8, 342)
            archive.same([v[0] for v in block], schedule)
            work = charges(group["witnesses"][j]["assignments"])
            archive.same(
                group["shapes"][j][1:],
                [work["experts"], work["activations"], work["tiled"]],
            )
            for i in range(0, len(block), 6):
                a, b, aa, other, control, second = block[i : i + 6]
                tests.append(
                    {
                        "case": case,
                        "layer": j,
                        "domain": FULL if j < 3 else LAST,
                        "slot": i // 6,
                        "program": b[0],
                        "width": group["shapes"][j][0],
                        "work": work,
                        "directions": [
                            stats.row((a, b, aa)),
                            stats.row((control, other, second)),
                        ],
                    }
                )
    need(len(tests) == 192, "incomplete sparse screen")
    return tests


def combinations_table(programs):
    table = {}
    for arm, p in enumerate(programs, 1):
        need(
            p["reuse"] in (1, 4)
            and p["dot"] in ("signed_pairs", "four_byte_dot")
            and p["fifth_bit"] in ("predicate", "shift"),
            "invalid paired intervention",
        )
        key = (
            int(p["reuse"] == 4),
            int(p["dot"] == "four_byte_dot"),
            int(p["fifth_bit"] == "shift"),
        )
        need(key not in table, "duplicate intervention")
        table[key] = arm
    need(
        sorted(table) == list(product(range(2), repeat=3)),
        "incomplete sparse factorial",
    )
    return table


def effects(table, tests):
    observations = defaultdict(dict)
    for record in tests:
        for i, v in enumerate(record["directions"]):
            context = (record["case"], record["layer"], i)
            arm = record["program"]
            need(arm not in observations[context], "reused sparse observation")
            observations[context][arm] = v["saved"]
    result = {}
    for d in range(1, 4):
        for dims in combinations(range(3), d):
            values = defaultdict(list)
            for (case, _, _), cost in observations.items():
                effect = sum(
                    (-1) ** sum(1 - key[i] for i in dims) * cost[arm]
                    for key, arm in table.items()
                ) / (2 ** (3 - d))
                values[case].append(effect)
            family = [median(values[i]) for i in range(6)]
            label = "_and_".join(LEVELS[i] for i in dims)
            result[label] = {
                "case_medians": family,
                "median": median(family),
                "positive": sum(v > 0 for v in family),
                "negative": sum(v < 0 for v in family),
            }
    return result


def decide(reports, domain):
    """No individual case exceptions. If no program clears the domain, keep GGML."""
    required = DOMAINS[domain]
    need(set(reports) == set("12345678"), "incomplete sparse selection")
    queue = []
    facts = {}
    for arm, report in sorted(reports.items()):
        summary = report["overall"]
        cases = report["cases"]
        need(
            summary["n"] == required
            and len(cases) == 6
            and all(
                item["n"] * 6 == required
                and 0 <= item["passed"] <= item["n"]
                and (item["passed"] == item["n"]) == (item["saved"]["minimum"] > 0)
                and item["saved"]["minimum"] <= item["saved"]["median"] < 1
                for item in cases
            )
            and sum(c["passed"] for c in cases) == summary["passed"],
            "bad sparse research coverage",
        )
        floor = min(v["saved"]["median"] for v in cases)
        signed = min(v["median"] for v in summary["each_order"])
        need(
            len(summary["each_order"]) == 2 and summary["drift"]["median"] >= 0,
            "missing sparse comparison",
        )
        failures = []
        if summary["passed"] != required:
            failures.append("regression_or_tie")
        if floor < 0.04:
            failures.append("insufficient_family_effect")
        if signed <= summary["drift"]["median"]:
            failures.append("control_spread")
        if not failures:
            queue.append((floor, summary["saved"]["median"], -int(arm)))
        facts[arm] = {
            "minimum_median": floor,
            "order_floor": signed,
            "failures": failures,
        }
    return {"research_arm": -max(queue)[-1] if queue else 0, "reasons": facts}


def analyze(panels, programs):
    tests = samples(panels)
    table = combinations_table(programs)
    reports = {}
    decisions = {}
    contrasts = {}
    for category in ("all", *DOMAINS):
        batch = [v for v in tests if category == "all" or v["domain"] == category]
        by_arm = {}
        for arm in range(1, 9):
            probes = [v for v in batch if v["program"] == arm]
            by_arm[str(arm)] = {
                "overall": stats.aggregate(probes),
                "cases": [
                    stats.aggregate([v for v in probes if v["case"] == i])
                    for i in range(6)
                ],
            }
        reports[category] = by_arm
        contrasts[category] = effects(table, batch)
        if category != "all":
            decisions[category] = decide(by_arm, category)
    universal = [
        int(i) for i, v in reports["all"].items() if v["overall"]["passed"] == 48
    ]
    return {
        "observations": tests,
        "universal": universal,
        "domains": decisions,
        "reports": reports,
        "interventions": contrasts,
    }


def score(raw):
    q, values, resources = archive.evidence(raw, True)
    result = analyze(values, archive.load(raw, "programs350")["programs"])
    receipts = {"criteria": q, "resources": resources}
    archive.same(receipts, archive.load(raw, "receipts352"))
    elapsed = sum(
        row[1] for v in values.values() for rows in v["values"] for row in rows
    )
    cpu = sum(row[2] for v in values.values() for rows in v["values"] for row in rows)
    outputs = q["checked"]["outputs_per_program"] * 8 * 6
    need(
        0 < elapsed < resources["process_wall_ns"] and 0 < cpu <= elapsed * 2,
        "bad sparse clocks",
    )
    return result | {
        "protocol": archive.PLAN,
        "observations_sha": sha(encode(result["observations"])),
        "criteria": q["checked"],
        "physical": resources
        | {
            "measured_wall_ns": elapsed,
            "measured_cpu_ns": cpu,
            "outputs_tested": outputs,
            "windows": 1152,
        },
        "scope": "captured_cpu_expert_operands_only",
        "level": "observed",
        "cause_confirmed": False,
        "hardware_limit": False,
        "adopt": False,
        "g2": False,
        "usd": 0,
    }
