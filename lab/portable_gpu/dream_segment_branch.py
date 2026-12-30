"""Post-hoc risk guard. A group win cannot authorize a per-request policy."""

import json
from collections import Counter
from io import BytesIO
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_output_scope as scope
from . import dream_segment_memory as memory
from .dream_match import need

p = memory.p
predict = memory.study.predict
PARENT = "6df530923fbc590ce1bc897185ba0ba6ed5b56757cba659503db287a3b332cee"


def cost(wave):
    result = []
    symbols = wave["symbols"]
    for batch in wave["batches"]:
        n = batch["prompt"]
        if not n:
            continue
        scope.delta._batch(batch, symbols)
        tile = 16 if n == 298 else 8
        target = scope.delta.prompt.SYMBOL.replace("12, 8,", f"12, {tile},")
        launches = 0
        totals = Counter()
        for _, ns, index in batch["events"]:
            name, grid, block = symbols[index]
            tag = name.split("(", 1)[0]
            if name.startswith("void mul_mat_q<(ggml_type)12,"):
                need(
                    name.startswith(target + "(")
                    and grid == [256 + n * 8 // tile, 8, 1]
                    and block == [32, 8, 1],
                    "unexpected Q4 geometry",
                )
                tag = "q4"
                launches += 1
            totals[tag] += ns
        need(launches == 39 and totals["q4"] > 0, "partial projection")
        result.append([n, batch["logits"], tile, totals["q4"], sum(totals.values())])
    return result


def archived(path):
    raw = scope.delta.generation_bundle._read(path.absolute(), 4 << 20)
    need(sha(raw) == scope.delta.CAPTURE, "unmatched capture")
    original = scope.archived(path)
    groups = {}
    with ZipFile(BytesIO(raw)) as z:
        for name, expected in original["by_wave"].items():
            calls = cost(json.loads(z.read(name + ".json")))
            need([x[:2] for x in calls] == expected["calls"], "wrong prompts")
            groups[name] = calls
    need(
        len(groups) == 12
        and original["whole_segmented_sequence"] == 0
        and all(
            [x[:2] for x in groups[f"{seed}-tail2"]] == [[55, 1], [26, 1]]
            for seed in (44021, 44117)
        ),
        "unmatched original calls",
    )
    return {
        "capture": scope.delta.CAPTURE,
        "prompt_events": groups,
        "timing_is_latency": False,
    }


def risk(report):
    f = report["forecast"]
    train = [[bool(z) for z in bytes.fromhex(x)] for x in f["labels"]]
    need(encode(f) == encode(predict.fit(train)), "unverified prior")
    chosen = predict.estimate(f["rule"], train)
    baseline = predict.estimate("pooled", train)
    results = []
    for row in report["cases"]:
        bits = bytes.fromhex(row["rank_changes"])
        need(set(bits) <= {0, 1}, "invalid switches")
        a = predict.brier(chosen, bits)
        b = predict.brier(baseline, bits)
        results.append(
            {
                "case": [row["i"], row["cut"]],
                "chosen": str(a),
                "pooled": str(b),
                "better": a < b and 7 in row["matched_ids"],
            }
        )
    need(
        [v["case"] for v in results] == [[i, c] for i in range(4) for c in (26, 29)],
        "incomplete risk review",
    )
    return results


def derive(lesson, evidence, archive):
    need(
        sha(encode(lesson)) == PARENT
        and lesson["evidence"] == sha(encode(evidence))
        and lesson["next"]["target"] == "avoid_split_preserve_complete_prompt"
        and not lesson["native_common"]
        and archive["capture"] == scope.delta.CAPTURE,
        "wrong segmentation decision",
    )
    table = risk(evidence["report"])
    losses = [v["case"] for v in table if not v["better"]]
    totals = {}
    for seed in (44021, 44117):
        for wave in ("copy2", "copy4", "mixed16", "2+14", "7+9", "tail2"):
            name = f"{seed}-{wave}"
            calls = archive["prompt_events"][name]
            totals[name] = {
                "q4_ns": sum(x[3] for x in calls),
                "all_ns": sum(x[4] for x in calls),
                "calls": len(calls),
            }
    return {
        "post_hoc": True,
        "forecast_group_win": lesson["forecast_supported"],
        "scores": table,
        "exceptions": losses,
        "individual_transfer_blocked": bool(losses),
        "archive": archive,
        "prefill": totals,
        "next": {
            "target": "full_prompt_projection_controls",
            "keep_shapes": [[55, 1], [26, 1], [298, 2]],
            "keep_original": True,
            "require": [
                "native_dispatch",
                "q4_expert_ids",
                "full_context",
                "both_g1_controls",
                "unseen_device",
            ],
            "use_cpu_threshold_on_gpu": False,
            "use_position_rule": False,
            "split": False,
            "fresh_only": True,
            "max_plans": 1,
            "allow_payment": False,
            "execute": False,
        },
        "gpu": False,
        "timing_eligible": False,
        "service_change": False,
        **p.plan.DENY,
    }


def remember(store, path):
    archive = archived(path)
    with p.locked(store) as db:
        proof = p.plan.record(db, "segment_evidence")
        lesson = p.plan.record(db, "segment_lesson")
        need(
            proof and lesson and lesson["dependencies"][0] == proof["id"],
            "missing segmentation history",
        )
        result = derive(lesson["payload"], proof["payload"], archive)
        p.plan.save(
            db,
            "segment_branch",
            p.scope("segment_branch"),
            result,
            [lesson["id"], proof["id"]],
        )
    return result
