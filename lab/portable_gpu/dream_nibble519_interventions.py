"""Interventions on exact offline programs with fixed layout and dispatch.

All deltas are in instruction sites or registers. No inferred device time,
hardware portability, service label or optimizer permission.
"""

from collections import Counter

from ironmule.expert_transfer import Action, require, space

MODES = ("legacy", "x", "y")


def observation(arm, body, timing):
    paths = ("single", "pair")[: 1 + int(arm.program.paired)]
    require(
        set(body["loops"]) == set(timing) == set(paths)
        and not body["frame"]
        and not body["stack"]
    )
    result = {"registers": body["registers"], "image": body["sites"]}
    for kind in paths:
        loop = body["loops"][kind]
        ops = loop["counts"]
        plan = timing[kind]
        require(
            sum(ops.values()) == loop["sites"]
            and len(plan["steps"]) == 2
            and plan["lead"] == min(step["delta"] for step in plan["steps"])
        )
        for key, v in (
            ("sites", loop["sites"]),
            ("lead", plan["lead"]),
            ("late", plan["late"]),
            ("shifts", ops["SHF.R.U32.HI"]),
            ("multiply", ops["FMUL.FTZ"]),
            ("shuffles", ops["SHFL.IDX"]),
            ("conversions", ops["HADD2.F32"]),
            ("loads", ops["LDG.E.128"]),
            ("matrix", ops["LDSM.16.M88.4"]),
            ("dots", sum(n for op, n in ops.items() if op.startswith("IMMA."))),
        ):
            result[kind + "_" + key] = v
    require(all(type(v) is int for v in result.values()))
    return result


def difference(first, last):
    require(set(first) == set(last))
    return {k: last[k] - v for k, v in first.items()}


def effect(rows):
    require(bool(rows))
    return {
        k: {str(t): n for t, n in sorted(Counter(v[k] for v in rows).items())}
        for k in rows[0]
    }


def analyze(old, schedule, results):
    corpus = space.corpus()
    require(set(old) == set(schedule) == set(corpus) and len(results) == 128)
    table = {}
    identities = set()
    for name, p in corpus.items():
        bases = {}
        for mode in MODES:
            action = Action(p, mode)
            source = (
                {"body": old[name], "schedule": schedule[name]}
                if mode == "legacy"
                else results[action.key]
            )
            record = source["body"]
            identities.add(record["code"])
            bases[mode] = observation(action, record, source["schedule"])
        table[name] = bases
    require(
        set(results) == {Action(p, k).key for p in corpus.values() for k in MODES[1:]}
    )
    blocked = {}
    for paired in (False, True):
        kind = "paired" if paired else "single"
        arms = [p for p in corpus.values() if p.paired == paired]
        require(len(arms) == 32)
        contrasts = {}
        for first, last in (("legacy", "x"), ("legacy", "y"), ("y", "x")):
            pairs = {
                p.key: difference(table[p.key][first], table[p.key][last]) for p in arms
            }
            for p in arms:
                values = pairs[p.key]
                require(
                    all(
                        v == 0
                        for k, v in values.items()
                        if k.endswith(
                            ("_matrix", "_loads", "_dots", "_shuffles", "_conversions")
                        )
                    )
                )
            contrasts[first + "_to_" + last] = {
                "changes": pairs,
                "counts": effect(list(pairs.values())),
            }
        interaction = {}
        for count in range(3):
            values = [
                contrasts["y_to_x"]["changes"][p.key]
                for p in arms
                if (p.mask & 10).bit_count() == count
            ]
            interaction[str(count)] = {"n": len(values), "counts": effect(values)}
        layouts = {}
        for mode in MODES:
            values = [
                difference(
                    table[p.key][mode],
                    table[space.Program(paired, True, p.mask).key][mode],
                )
                for p in arms
                if not p.segmented
            ]
            layouts[mode] = {"n": len(values), "counts": effect(values)}
        blocked[kind] = {
            "contrasts": contrasts,
            "by_available_high_source": interaction,
            "full_to_segmented": layouts,
        }
    return {
        "by_dispatch": blocked,
        "sources": len(table) * 3,
        "images": len(identities),
        "scope": "matched offline compiler intervention",
        "hardware_cause": None,
        "wall_time_effect": None,
        "transfer": None,
        "activation": False,
        "grant": False,
    }
