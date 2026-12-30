"""V440 precommitted pairs. Keep instruction evidence separate from time.

Compare execution traces only within one width, over the complete V446
descriptor stress and the four disjoint original-input sections. No count
is a time measurement. In particular a matrix instruction between copy
commit and wait does not establish that the copy overlaps arithmetic.
"""

from collections import Counter

from ironmule import matrix_experiment
from ironmule._experience_store import sha

from . import dream_pipeline447_audit as proof
from . import dream_pipeline448_memory as storage
from .dream_match import need

si = proof.si
data = storage.data
link = proof.link
get = proof.get
METRICS = (
    "registers",
    "allocated",
    "live_bytes",
    "loops",
    "sites",
    "active",
    "predicated",
    "stress_warp_sites",
    "stress_reduction",
    "all_warp_sites",
    "all_reduction",
    "static_branches",
    "guarded_k",
    "banks_per_k",
    "rounds",
    "merged_stages",
    "fences",
    "ceiling",
    "late_headers",
    "shared_scalar_reads",
    "header_distance",
    "staged_mmas",
    "staged_fmas",
)
PARENT = "8d4084b1ad5d4e2d1e3eae440eaa193968157ccbf4df0997cc8e9d52f4153529"


def windows(p, path, body):
    """Count complete staged operations, including fill but no fictitious drain."""
    v = data.View(body, p, path)
    stream = [p.entries[i] for i in v.static]

    def positions(op):
        return [i for i, x in enumerate(stream) if x == op]

    commits = positions("Commit")
    waits = positions("Wait")
    headers = positions("Header")
    need(len(commits) == len(waits) == len(headers) == 8, "wrong stage cycle")
    n = path.local.width
    rows = []
    for i, (c, w, h) in enumerate(zip(commits, waits, headers, strict=True)):
        need(
            c < w
            and (not i or waits[i - 1] < c)
            and v.regions[i][0] <= min(h, w)
            and max(h, w) < v.regions[i][1],
            "unmatched copy interval",
        )
        issue = Counter(stream[c + 1 : w])
        want = n * int(i > 0 and path.prefetched)
        need(
            issue["Dot"] == want
            and issue["Fused"] == 8 * want
            and not issue["Wait"]
            and not issue["Commit"],
            "lost staged schedule",
        )
        rows.append(
            {
                "commit": v.static[c],
                "wait": v.static[w],
                "sites_between": w - c - 1,
                "matrix": issue["Dot"],
                "fmas": issue["Fused"],
                "header_minus_wait": h - w,
            }
        )
    return rows


def inspect(raw, inputs, k):
    p, body, tr, cols, image = proof.bundle(raw, *inputs, k)
    path = si.ir.gen.path(k)
    n = path.local.width
    positive, reads = proof.finish.prove(k, p, body, tr, cols)
    certified = get(raw, "attest447")["programs"][k]
    earlier = get(raw, "attest446")["programs"][k]
    need(
        positive == certified["bindings"] and image["code"] == certified["section"],
        "operand provenance",
    )
    bank = storage.pressure(path, p, body, reads)
    resource = matrix_experiment.sm86(image["registers"], path.allocation)
    checks = windows(p, path, body)
    first = p.begin
    stop = p.leave + 2
    ops = Counter(o.split(".")[0] for _, o, _ in body)
    observed = earlier["stress"]
    unresolved = []
    if ops["LDL"] or ops["STL"] or b".local" in link.unpack(raw["entry-" + k + ".z"]):
        unresolved.append("local_access")
    if ops["RED"] or ops["ATOM"] or ops["TRAP"]:
        unresolved.append("side_effect")
    if not earlier["counts_match"]:
        unresolved.append("payload_words")
    warps = observed["reduction_warp_sites"]
    blocks = observed["stats"]["blocks"]
    late = observed["header_after_wait"]
    need(
        blocks == 96
        and warps % blocks == 0
        and late % blocks == 0
        and late == sum(x["header_minus_wait"] > 0 for x in checks) * blocks
        and earlier["late_headers"] == late * 8,
        "changed execution mask",
    )
    guards = sum(p.entries[i] == "Jump" for i in range(first, p.leave))
    need(
        guards == int(path.prefetched) and p.entries.count("Escape") == 1,
        "loop unrolling",
    )
    windows_total = sum(x["matrix"] > 0 for x in checks)
    summary = {
        "registers": image["registers"],
        "allocated": path.allocation,
        "live_bytes": path.local.dynamic,
        "loops": stop - first,
        "sites": len(body),
        "active": observed["observed_sites"],
        "predicated": sum(bool(x) and x != "@!PT" for x, _, _ in body[first:stop]),
        "stress_warp_sites": observed["active_warp_sites"],
        "stress_reduction": warps // blocks,
        "all_warp_sites": earlier["active_warp_sites"],
        "all_reduction": earlier["reduction_warp_sites"],
        "static_branches": ops["BRA"],
        "guarded_k": guards,
        "banks_per_k": bank["waves"],
        "rounds": bank["extra_rounds"],
        "merged_stages": windows_total,
        "fences": observed["effective_fences"] // blocks,
        "ceiling": resource["modeled_block_limit"],
        "late_headers": late // blocks,
        "shared_scalar_reads": sum(x == "Scalar" for x in p.entries[first:stop]),
        "header_distance": checks[0]["header_minus_wait"],
        "staged_mmas": sum(x["matrix"] for x in checks),
        "staged_fmas": sum(x["fmas"] for x in checks),
    }
    need(
        tuple(summary) == METRICS
        and summary["all_reduction"] == warps * 8
        and summary["merged_stages"] == int(path.prefetched) * 7,
        "mismatched populations",
    )
    pre = observed["stats"]
    forecast = {
        "weight_vectors": (pre["x_vectors"], 1024 * 768),
        "activation_vectors": (pre["y_vectors"], 18 * n * 768),
        "matrix_instructions": (p.entries.count("Dot"), n),
        "matrix_reads": (p.entries.count("Matrix"), 4 + n // 2),
        "commit_epochs": (len(checks), 8),
        "waits": (pre["waits"], 768),
        "barriers": (summary["fences"], 8 * (1 + int(path.final_fence))),
        "shuffle_sites": (p.entries.count("Shuffle"), 16),
        "logical_payload_words": (
            pre["payload_words"],
            (1024 * (4 + n // 2) + 512 * n) * 768,
        ),
    }
    return {
        "section": image["code"],
        "width": n,
        "state": path.state,
        "measurements": summary,
        "window_map": checks,
        "bank_model": bank,
        "static_ceiling": resource,
        "ptx_local": b".local" in link.unpack(raw["entry-" + k + ".z"]),
        "local_loads": ops["LDL"],
        "local_stores": ops["STL"],
        "predictions": {
            name: {"predicted": b, "observed": a, "matched": a == b}
            for name, (a, b) in forecast.items()
        },
        "unresolved": unresolved,
    }


def delta(a, b):
    need(a["width"] == b["width"], "unmatched width")
    return {f: b["measurements"][f] - a["measurements"][f] for f in METRICS}


def pairs(raw, rows):
    table = []
    pairs = get(raw, "next438")["contrasts"]
    need(len(pairs) == 17 and len(set(map(tuple, pairs))) == 17, "incomplete contrasts")
    layouts = {}
    for label, control, treatment in pairs:
        a, b = rows[control], rows[treatment]
        diff = delta(a, b)
        table.append(
            {
                "contrast": label,
                "control": control,
                "treatment": treatment,
                "difference": diff,
                "same_code": a["section"] == b["section"],
                "failed_checks": [
                    k for k in (control, treatment) if rows[k]["unresolved"]
                ],
            }
        )
        if label == "pitch_and_allocation":
            layouts[control] = diff
        if label == "footprint":
            need(
                a["section"] == b["section"]
                and diff["allocated"] > 0
                and all(
                    not v for k, v in diff.items() if k not in ("allocated", "ceiling")
                ),
                "different code in reservation pair",
            )
    interactions = []
    for x in table:
        lo, hi = x["control"], x["treatment"]
        if lo in layouts and hi in layouts:
            y = [
                z
                for z in table
                if z["contrast"] == x["contrast"]
                and z["control"] == lo.replace("p", "x")
                and z["treatment"] == hi.replace("p", "x")
            ]
            need(len(y) == 1, "missing interaction")
            diffs = {k: layouts[hi][k] - layouts[lo][k] for k in METRICS}
            need(
                diffs
                == {k: y[0]["difference"][k] - x["difference"][k] for k in METRICS},
                "unpaired contrasts",
            )
            interactions.append(
                {
                    "contrast": x["contrast"],
                    "linear": [lo, hi],
                    "xor": [y[0]["control"], y[0]["treatment"]],
                    "xor_minus_linear_effect": diffs,
                }
            )
    need(len(interactions) == 5, "incomplete interactions")
    return table, interactions


def review(raw):
    need(sha(raw["attest447.json"]) == PARENT, "unbound structural obligations")
    inputs = proof.integrity(raw)
    rows = {k: inspect(raw, inputs, k) for k in proof.ARMS}
    table, interactions = pairs(raw, rows)
    inherited = get(raw, "attest436")["analysis"]["images"]["lxmh1"]
    parent = {
        k: inherited[k]
        for k in (
            "shared_bytes",
            "registers",
            "loop_sites",
            "shared_waves",
            "shuffle_sites",
        )
    }
    predictions = [
        (k, name)
        for k, row in rows.items()
        for name, item in row["predictions"].items()
        if not item["matched"]
    ]
    return {
        "schema": "v448/SM86_pipeline_contrasts",
        "parent_j8_static_only": parent,
        "images": rows,
        "contrasts": table,
        "interactions": interactions,
        "predictions_checked": sum(len(r["predictions"]) for r in rows.values()),
        "prediction_errors": [list(x) for x in predictions],
        "unique_bodies": len({r["section"] for r in rows.values()}),
        "actual_overlap_ns": None,
        "ttft": None,
        "throughput": None,
        "inference": False,
        "g2": False,
        "training_rewards": [],
        "adopt": False,
    }
