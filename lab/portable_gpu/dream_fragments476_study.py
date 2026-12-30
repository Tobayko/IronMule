"""Independent per-epoch J16 proof and structural controls. No GPU timings."""

from ironmule import fragment_contrast as grid
from ironmule._experience_store import sha

from . import dream_fragments475_bound as audit
from . import dream_fragments476_fold as symbolic
from .dream_match import need

study = audit.study
tr = study.tr
gen = tr.gen
get = study.get
same = study.same


def fresh(program, owner, items, measure, routes):
    samples = {
        x["index"]: x
        for x in items
        if x["arm"] == owner and x["mode"] in (None, "stress")
    }
    need(sorted(samples) == list(range(5)), "incomplete machine evidence")
    raw = [study.unpack(samples[i]["trace"], program) for i in range(5)]
    same([sha(x) for x in raw], measure["traces"])
    parts = [
        list(tr.contract.TRACE.iter_unpack(x[tr.ptx.REPORT.size + 4 :])) for x in raw
    ]
    need(all(len(v) == len(program.entries) for v in parts), "missing program counters")
    signatures = {x["routes"] for x in samples.values()}
    need(len(signatures) == 1, "changing dynamic routes")
    return parts, routes[signatures.pop()]


def stages(raw):
    result = get(raw, "result475")
    table = audit.docs(raw)
    spec = table["freeze"]["design"]
    routes = study.routes.unpack(raw["routes475.z"], table["steps"])
    archive, inputs = study.parents(raw)
    observations = {}
    cells = {}
    for parent in gen.PARENTS:
        prog, ins, parts, cols, image = study.original.bundle(archive, *inputs, parent)
        for i, k in enumerate(
            [parent] + [prefix + parent for prefix in gen.TREATMENTS]
        ):
            row = result["programs"][k]
            meta = spec["inputs_by_arm"][k]
            p, body, info = tr.bundle(raw, k)
            path = gen.base.path(parent) if i == 0 else gen.path(k)
            root = row["owner"]
            need(
                meta["owner"] == root
                and meta["code"] == info["code"]
                and row["parent"] == parent
                and len(p.entries) == row["sites"]
                and meta["step"] == row["period"]
                and info["registers"] == meta["pressure"]["allocated"],
                "different treatment",
            )
            if root == parent:
                need(
                    (p, body) == (prog, ins) and image["code"] == info["code"],
                    "changed parent",
                )
                hist, witness = parts, None
            else:
                hist, witness = fresh(p, root, table["steps"], row, routes)
            semantic = symbolic.prove(path, p, body, hist, cols, witness)
            used = [sum(v[2] for v in sample) for sample in hist]
            loop = [sum(v[2] for v in sample[p.begin : p.leave + 2]) for sample in hist]
            same(used, row["warp_sites"])
            same(loop, row["loop_sites"])
            need(
                semantic["extra_words"] == row["extra_words_per_cta"]
                and semantic["roots"]["matrix_total"] == 128
                and semantic["roots"]["roots"] == 8
                and semantic["roots"]["fmas_each_lane"] == 1024
                and len(semantic["exits"]) == 4,
                "incomplete reduction",
            )
            windows = semantic["windows"]
            n = sum(s["header_minus_wait"] > 0 for s in windows)
            need(
                n * row["stress"]["blocks"] == row["header_late"],
                "inconsistent header stage",
            )
            h = semantic["traffic"]
            need(
                len(set(h["wave_counts"])) == len(set(h["extra_rounds"])) == 1,
                "unexpected bank variation",
            )
            work = (sum(used[:4]), used[4], sum(loop[:4]), loop[4])
            out = grid.Outcome(
                k,
                info["code"],
                int(parent[-2] == "x"),
                path.prefetched,
                i // 2,
                1 + i % 2,
                info["registers"],
                meta["pressure"]["region_peak"],
                path.allocation,
                len(body),
                work,
                h["wave_counts"][0],
                h["extra_rounds"][0],
                row["extra_words_per_cta"],
                tuple((v["matrix"], v["fmas"]) for v in windows),
                n,
                row["private_access"],
                True,
            )
            if i == 0:
                reference = get(raw, "attest448")["images"][parent]
                historic = reference["measurements"]
                same(reference["window_map"], windows)
                same(
                    [
                        historic["registers"],
                        historic["allocated"],
                        historic["sites"],
                        historic["ceiling"],
                        historic["banks_per_k"],
                        historic["rounds"],
                        historic["late_headers"],
                    ],
                    [
                        out.registers,
                        out.allocation,
                        out.sites,
                        out.blocks,
                        out.waves,
                        out.bank_rounds,
                        out.late,
                    ],
                )
                same(
                    [
                        historic["all_warp_sites"],
                        historic["stress_warp_sites"],
                        historic["all_reduction"],
                    ],
                    [work[0], work[1], work[2]],
                )
                need(
                    historic["stress_reduction"] * row["stress"]["blocks"] == work[3],
                    "wrong parent stress",
                )
            observations[k] = {
                "owner": root,
                "semantic": semantic,
                "body": out.body,
                "executed": k == root,
                "direct_witness": witness is not None,
                "profile": meta["pressure"],
                "work_parts": list(zip(used, loop, strict=True)),
                "local_loads": row["private_loads"],
                "local_stores": row["private_stores"],
            }
            cells[k] = out
    need(
        len(observations) == 24 and all(x.verified for x in cells.values()),
        "lost trials",
    )
    return observations, cells


def matched(cells, observations):
    full = tuple(
        tuple(cells[lead + parent] for lead in ("", *gen.TREATMENTS))
        for parent in gen.PARENTS
    )
    design = grid.assess(full)
    for k, item in design["decisions"].items():
        subgroups = {}
        for kind, ref in item["comparisons"].items():
            candidate = observations[k]["work_parts"]
            control = observations[ref["from"]]["work_parts"]
            deltas = [
                [x - a, y - b]
                for (x, y), (a, b) in zip(candidate, control, strict=True)
            ]
            need(
                len(deltas) == 5
                and deltas[-1][0] == ref["delta"]["stress"]
                and deltas[-1][1] == ref["delta"]["stress_reduction"]
                and sum(v[0] for v in deltas[:-1]) == ref["delta"]["main"]
                and sum(v[1] for v in deltas[:-1]) == ref["delta"]["main_reduction"],
                "inconsistent partition comparison",
            )
            subgroups[kind] = deltas
            if any(max(diff) > 0 for diff in deltas):
                item["vetoes"].append(kind + "_partition")
                item["structural_hit"] = False
        item["partitions"] = subgroups
    design["hits"] = [k for k, v in design["decisions"].items() if v["structural_hit"]]
    return design


def predictions(cells, plan):
    statements = {}
    for k in gen.ARMS:
        proposal = plan["trials"][k]
        parent = cells[proposal["parent"]]
        treatment = cells[k]
        phase = cells["d" + parent.name] if k[0] == "w" else parent
        realized = {
            "reduced_allocation": treatment.registers < parent.registers,
            "reduced_peak": treatment.peak < phase.peak,
            "two_blocks": treatment.blocks >= 2,
            "extra_reduction_work": treatment.work[2] > parent.work[2],
            "extra_reads": treatment.extra_read_words > 0,
            "spills": treatment.local_access,
            "overlap_preserved": treatment.overlap,
        }
        need(set(realized) == set(proposal["forecast"]), "changed forecasts")
        for key, actual in realized.items():
            predicted = proposal["forecast"][key]
            # The prose only asserts the positive flags on pressure and residency.
            explicit = (
                key not in ("reduced_allocation", "reduced_peak", "two_blocks")
                or predicted
            )
            statements[k + "/" + key] = {
                "predicted": predicted,
                "actual": actual,
                "explicit": explicit,
                "reference": phase.name if key == "reduced_peak" else parent.name,
                "miss": predicted != actual,
            }
    explicit = [k for k, v in statements.items() if v["explicit"]]
    return {
        "all": statements,
        "count": len(statements),
        "misses": [k for k, v in statements.items() if v["miss"]],
        "explicit_count": len(explicit),
        "explicit_errors": [k for k in explicit if statements[k]["miss"]],
    }


def evaluate(raw):
    same(get(raw, "policy469"), gen.recipe(raw))
    same(get(raw, "result474"), study.continuation.replay(raw))
    evidence = audit.replay(raw)
    same(get(raw, "result475"), evidence)
    observations, cells = stages(raw)
    design = matched(cells, observations)
    ok = len(cells) == 24 and all(v.verified for v in cells.values())
    need(
        ok
        and len(design["decisions"]) == 20
        and len(design["groups"]) == 4
        and design["distinct_bodies_including_controls"]
        == len({v["body"] for v in observations.values()}),
        "incomplete comparisons",
    )
    return {
        "schema": "ironmule.fragment-study/1",
        "fully_checked": ok,
        "decision": design,
        "measures": {k: x.measures for k, x in cells.items()},
        "forecasts": predictions(cells, get(raw, "policy469")),
        "controls": list(gen.PARENTS),
        "evidence": observations,
        "distinct_machine_executions": evidence["distinct_new"],
        "syntax_faults": get(raw, "result474")["syntax_faults"],
        "physical_faults": len(evidence["faults"]),
        "forecast_fault_misses": evidence["missed_predictions"],
        "launch_authorized": False,
        "adopt": False,
        "g2": False,
        "throughput": None,
        "ttft": None,
        "activation_checked": False,
        "device_execution": False,
    }
