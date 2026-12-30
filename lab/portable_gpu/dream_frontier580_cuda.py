"""Synthesize the two missing cells of a paired depth-stage ablation."""

from ironmule._experience_store import encode, sha

from . import dream_frontier577_cuda as before
from .dream_match import need

g = before.g
code = before.code
PINS = (
    "7336c532c9ce5733c5ea23fe6a1cb7471c949e5fa6753fc000276acf6d9f636d",
    "6cde98230232b89fda88efa6a16c9433a183dc56f03ac4422946d1beb5d73855",
    "b6dc8e440c7c30a2343c80f37033f680de5980411b28480ea13a4689d28b51e4",
    "db3de57df3c7814d5c11ad380668c9e3390f9eb7164441026e37bdd863df1162",
    "5f172ae1ac5563d78135961b789140ea78dabfda3a2442e2ee80a9e2664d8979",
)
CALL = "im480_issue(x,x_gate,offset_x,y,origin577,ncols_y,tile_y_j_sup,stride_row_x,kb0,base480);"
OTHER = CALL.replace("y,origin577,", "y+origin577*36,0,")


def leads(row):
    raw = row["schedule"]["pair"]
    result = [item["wait"] - item["header"] for item in raw["steps"]]
    need(len(result) == 2 and raw["lead"] == min(result), "changed header view")
    return result


def proposal(design, census, scores, verdict, protocol, old_design, old, old_scores):
    need(
        tuple(sha(encode(v) + b"\n") for v in (design, census, scores, verdict))
        + (sha(protocol),)
        == PINS
        and verdict["proof"] == sha(encode(scores))
        and not scores["eligible"]
        and scores["predict"]["supported"],
        "unsupported ablation",
    )
    need(
        tuple(sha(encode(v) + b"\n") for v in (old_design, old, old_scores))
        == before.PINS[:3],
        "missing diagonal",
    )
    plan = design["plan"]
    rows = {}
    minimum = plan["baseline"]["pair_lead"]
    for key, summary in scores["by_cell"].items():
        tag = plan["variants"][int(key[0])] + key[1:]
        l = leads(old[tag])
        r = leads(census[key])
        need(
            r[0] < minimum
            and "lead_pair" in summary["label"]["veto"]
            and scores["contrasts"][key]["source"] == tag
            and scores["contrasts"][key]["delta"]["pair_sites"] == -10,
            "unexpected diagonal",
        )
        rows[key] = {"without": l, "both": r, "parent": tag}
    predicted = [
        key
        for key, v in rows.items()
        if v["without"][0] >= minimum
        and v["both"][1] >= minimum
        and scores["by_cell"][key]["strict"] == ["pair_lead"]
    ]
    need(len(rows) == 16 and predicted, "no separable lead")
    return plan | {
        "next": "depth_stage_ablation",
        "corners": rows,
        "inputs": list(PINS),
        "variants": [[str(i), stage] for i in range(2) for stage in range(2)],
        "forecast": predicted,
    }


def lower(source, pin, stage):
    need(
        type(stage) is int and stage in (0, 1) and sha(source) == pin["full"],
        "wrong treatment",
    )
    text = source.decode()
    need(
        text.count(CALL) == 2
        and text.count(OTHER) == 0
        and text.count("origin577") == 5
        and text.count("y+(origin577*36+1*(") == 1,
        "unrecognized pair copy",
    )
    parts = text.split(CALL)
    need(
        all(f"const int kb0=index459+{n};" in p for n, p in enumerate(parts[:2])),
        "changed stage order",
    )
    out = (
        parts[0]
        + (CALL if stage == 0 else OTHER)
        + parts[1]
        + (CALL if stage == 1 else OTHER)
        + parts[2]
    )
    need(
        g.CHANGE(out, OTHER, CALL) == text and out.count(CALL) == 1,
        "more than one displacement",
    )
    return out.encode()


def parent(action, base, pin, design, old_design, group):
    variant = design["plan"]["variants"][int(group)]
    k = action.key
    value = old_design["plan"]["variants"][int(variant)]
    start = before.first.lower(base, pin, value)
    full = before.lower(
        start, old_design["entries"][variant][k], before.space.Index(**value)
    )
    entry = design["entries"][group][k]
    need(
        sha(start) == entry["previous"] and sha(full) == entry["full"], "wrong diagonal"
    )
    return full, entry


def batches(stock, raw, parents, design, plan, produce, total):
    recipe = g.base.compile_steps(raw, False)
    key = g.base.INSTANTIATION
    need(
        sha(encode(recipe)) == design["recipe"] and sha(stock[key]) == g.g.UNIT,
        "different recipe",
    )
    entries, units, files = {}, {}, {}
    for i, choice in enumerate(plan["variants"]):
        arm = str(i)
        entries[arm] = {}
        parts = []
        for name in plan["arms"]:
            action, base, pin = parents[name]
            previous, content = produce(action, base, pin, choice)
            stub = code.wrap(content, action)
            parts.append(stub)
            entries[arm][name] = {
                "name": previous["name"],
                "full": sha(content),
                "previous": previous["full"],
                "stub": sha(stub.encode()),
            }
        body = g.CHANGE(
            stock[key].decode(), "DECL_MMQ_CASE(GGML_TYPE_Q4_K);", "\n".join(parts)
        )
        need(
            body.count("<<<") == 8
            and all(body.count(x["name"]) == 2 for x in entries[arm].values()),
            "changed dispatch",
        )
        src = body.encode()
        supplied = stock | {key: src}
        units[arm] = {
            "source": sha(src),
            "files": sha(encode({k: sha(v) for k, v in supplied.items()})),
            "arms": plan["arms"],
        }
        files[arm] = supplied, recipe
    seen = {x["full"] for group in design["entries"].values() for x in group.values()}
    need(
        len({x["full"] for group in entries.values() for x in group.values()} - seen)
        == total,
        "duplicate program",
    )
    return files, {
        "entries": entries,
        "units": units,
        "previous": plan["inputs"][0],
        "plan": plan,
        "recipe": design["recipe"],
        "toolchain": design["toolchain"],
        "shared_bytes": 18720,
        "device": False,
        "service": False,
        "grant": False,
    }


def prepare(stock, raw, parents, data):
    plan = proposal(*data)
    design = data[0]

    def produce(a, b, p, choice):
        group, stage = choice
        header, entry = parent(a, b, p, design, data[5], group)
        return entry, lower(header, entry, stage)

    return batches(stock, raw, parents, design, plan, produce, 32)
