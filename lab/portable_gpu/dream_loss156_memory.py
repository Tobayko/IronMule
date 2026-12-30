"""Separate absence of observed loss from evidence of capture completeness."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_edges155 as edges
from . import dream_fixup152_memory as prior
from . import dream_loss153 as history
from . import dream_sdk154 as sdk
from . import dream_sim155 as sim
from .dream_match import need

p = prior.p
source = prior.source
PARENT = "2c23d9340f9e9ccbcdc122add78653f1bef476b0d5ad69e94cb7c4e145518f66"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    "reference.json": prior.INPUTS["reference.json"],
    "account151.json": prior.PINS["account151.json"],
}
PINS = {
    "pre156.md": "1f4de6338f4af24e9807418ffedea460b642480a4b3515275651f7629222c47d",
    "gap156.json": "fb0b95d6aaf5a05eee12c46448ed0b358974f367d5ab5edf2c9f75395d9d17d9",
    "pre153.md": "2e93aa6aa2e7e95a0e4f31f9ed9e1773b9462e4f78a547dd56a992020d0b8a8a",
    "pre155.md": "bbde67319b63c039d73db5586fb0d1665819f562a04127f4a9db0e765243fa62",
    "backlog153.md": "610c5dab009667bfbc6c981994ba47b2cbc85e003cf2c320bebb9e1990b97612",
    "lesson152.json": "7f3cfb0d77cbc91c899971745d923379119e40fa4ae29e43b4bf1e2703f8adc7",
    "kernels.txt": "9b3e27725d61887abfab2aecbd7b27042f8748370d928526b9ad6a69842fb75f",
    "tiles.txt": "cd4038661f0daeb1a423d6f0215dc112012f402d1bcb5a04703bac662f475a25",
    "history153.json": "83168714cee67991a3e727dc83c27030548fd872ce6585d4f38e2cf96d5ec8b4",
    "witness154.json": "cef3d7a188178c461f15b7159713905db566dd2e548f48ed503ea7b727deae44",
    "ledger154.txt": "44ab5a3505655ef42ca3aaf485784e88d64ffb093f4761cdec16cf63735f4b76",
    "rebuild154.json": "2b326addbf8ecc22eda74d198822488cc9055f9c731c97c5f99e0436ebf1cec3",
    "decode138.json": "623d1ab3666fb3e254805cc3f01722d4d019caae2efb7c1b2eea77fb3127549f",
    "simulation155.json": "0777841776779d37e5e42e40d4fb0a349b9b0cf78cf9230f71085cd1372767b5",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def ledger(raw):
    lines = raw.decode("ascii").splitlines()
    need(lines and lines[0] == "sdk 26 0 208", "different SDK receipt")
    records = {}
    for line in lines[1:]:
        key, *values = line.split()
        need(key not in records and len(values) == 7, "duplicate counter fixture")
        records[key] = list(map(int, values))
    failures = {
        "baseline": 2,
        "first": 2,
        "empty": 2,
        "tail": 2,
        "two": 2,
        "read_error": 1,
        "foreign_context": 32,
        "foreign_stream": 32,
        "foreign_device": 32,
        "bad_time": 32,
        "missing": 128,
        "duplicate": 8,
        "unowned": 136,
        "reused": 16,
        "late": 4,
        "oversized": 80,
        "no_sync": 1,
        "disable": 1,
        "flush": 1,
        "parser": 96,
        "no_kernels": 64,
        "shared": 4,
        "bad_global": 8,
        "partial": 0,
        "double_end": 4,
        "allocation": 16,
        "over_limit": 16,
    }
    need(
        records.pop("clean", None) == [1, 0, 2, 2, 4, 1, 0]
        and set(records) == set(failures),
        "missing controls",
    )
    for key, code in failures.items():
        need(records[key][:2] == [0, code], "wrong failure reason")
    lost = {k: v[-1] for k, v in records.items() if v[-1]}
    need(
        lost == {"baseline": 1, "first": 3, "empty": 4, "tail": 5, "two": 8}
        and records["missing"][2:5] == [2, 1, 3]
        and records["partial"][4] == 3,
        "lost interval",
    )
    return {
        "api_version": 26,
        "counter_call_succeeded_without_subscriber": True,
        "kernel_record_bytes": 208,
        "synthetic_refusals": len(failures),
        "interval_sums": lost,
        "device_measurement": False,
        "live_callback_coverage": None,
    }


def replay(data):
    clean, changed = data["clean"], data["shifted"]
    extended = data["extended"]
    need(
        data["kind"] == "simulation"
        and data["case"] == sim.label
        and data["old_completed"]
        and data["protocol"] == edges.bias.protocol()
        and data["next"] == "pause"
        and data["rejected"] == [1, 3, 5]
        and data["both_phases_changed"]
        and not data["common_loss_excluded"]
        and not extended["event_loss_excluded"]
        and extended["control_and_passes"] == 7
        and extended["calls_per_run"] == 17
        and not any(
            data[k]
            for k in ("device_execution", "performance_evidence", "training_labels")
        )
        and all(
            len(set(items)) == len(items) == 6
            for items in (
                data["equal_compact_records"],
                data["prior_pins"],
                extended["api_pins"],
                extended["host_receipts"],
            )
        )
        and sim.compare(clean) == extended["api"],
        "incorrect series",
    )
    positions = []
    for i, (before, after) in enumerate(zip(clean, changed, strict=True)):
        need(
            before["counts"] == after["counts"]
            and before["counts"]["nested"] == 2
            and before["probe"] == after["probe"],
            "unmatched intervention",
        )
        if i not in data["rejected"]:
            need(before == after, "wrong control")
            continue
        moved = [
            j
            for j, (a, b) in enumerate(zip(before["body"], after["body"], strict=True))
            if a != b
        ]
        need(len(moved) == 2, "wrong number of swaps")
        try:
            sim.compare(clean[:i] + [after] + clean[i + 1 :])
        except ValueError as exc:
            need("underlying launch API drift" in str(exc), "wrong refusal")
            positions.append(moved)
        else:
            raise ValueError("missed API drift")
    need(
        len(positions) == 3 and positions[0] == positions[1] == positions[2],
        "inconsistent shifts",
    )
    return {
        "timing": "synthetic",
        "host_scheduler": "cpu",
        "wave": sim.label,
        "steps": list(edges.bias.SCHEDULE),
        "changed_markers": positions[0],
        "refused": data["rejected"],
        "previous_completed": True,
        "matched_totals": True,
        "common_loss_excluded": False,
        "api": extended["api"],
    }


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    parent = source.PARSE(raw["lesson152.json"])
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["forecast_rejected"] is True
        and not any(parent[k] for k in p.plan.DENY),
        "missing previous veto",
    )
    prior_windows = source.PARSE(raw["account151.json"])
    hist = source.PARSE(raw["history153.json"])
    need(
        hist["series"] == [history.KERNELS, history.TILES]
        and hist["prior_kernels"] == [8964, 8964]
        and hist["prior_groups"]
        == [len(history.parse(raw[k])) for k in ("kernels.txt", "tiles.txt")]
        == [30, 7]
        and hist["profile"]
        == prior_windows["profile"]
        == parent["profile"]
        == history.cov.PROFILE
        and hist["scope"]["model"] == parent["model"]
        and not hist["event_loss_excluded"]
        and hist["historical_loss"] is hist["buffer_coverage"] is None
        and hist["reported_drops"] == [0, 0]
        and hist["proof_of_final_read"] is False
        and hist["clock_transfer"] is None,
        "different archive",
    )
    rows = hist["rows"]
    need(
        len(rows) == 6
        and all(r["matches_30"] and r["matches_7"] and r["count"] == 2241 for r in rows)
        and [(r["label"], r["marker"]) for r in rows]
        == [
            (r["label"], r["marker"])
            for r in prior_windows["rows"]
            if r["width"] == 298
        ],
        "different marker",
    )
    receipt = source.PARSE(raw["witness154.json"])
    fresh = source.PARSE(raw["rebuild154.json"])
    need(
        receipt["sdk"] == sdk.SDK
        and receipt["flags"] == sdk.FLAGS
        and receipt["source"] == sdk.FILES
        and all(
            sha(Path(__file__).with_name(k).read_bytes()) == v
            for k, v in sdk.FILES.items()
        )
        and fresh["wheels"] == sdk.WHEELS
        and receipt["binary"] == fresh["binary"]
        and receipt["result"] == fresh["result"] == sha(raw["ledger154.txt"])
        and not any(receipt[k] for k in ("device", "subscriber", "model"))
        and sha(raw["decode138.json"]) == edges.host.check.TRACE,
        "unverified isolation",
    )
    test = source.PARSE(raw["simulation155.json"])
    drift = replay(test)
    waves = history.cov.routes._reference(raw["reference.json"])["waves"]
    calls = history.cov.trace.calls(waves[sim.label])
    need(
        [bool(calls[i]["prompt"]) for i in drift["changed_markers"]] == [True, False],
        "incomplete coverage",
    )
    bound = source.PARSE(raw["gap156.json"])
    need(
        bound["profile"] == hist["profile"]
        and bound["serial_missing_only"]
        and bound["event_loss_excluded"] is False
        and bound["gain"] is None
        and bound["next"] == "pause"
        and len(bound["rows"]) == 76,
        "invalid gap account",
    )
    for a, b in zip(bound["rows"], prior_windows["rows"], strict=True):
        need(
            (a["label"], a["marker"], a["width"])
            == (b["label"], b["marker"], b["width"])
            and a["recorded_ns"]["q8_with_fixup"]
            == sum(v["matrix_ns"] + v["fix_ns"] for v in b["times"].values())
            and sum(a["recorded_ns"].values()) + a["uncovered_ns"] <= b["span_ns"],
            "invalid exposure",
        )
    return hist, ledger(raw["ledger154.txt"]), drift, bound


def diagnose(reports):
    history_data, counters, drift, bound = reports
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["simulation155.json"],
        "level": "historical_group_census_plus_cpu_abi_and_synthetic_intervention",
        "hypothesis": "matching_api_counts_are_sufficient_for_equal_per_kernel_coverage",
        "finding": "disproved_by_position_swap_in_simulation",
        "scope": history_data["scope"],
        "profile": history_data["profile"],
        "earlier_profiles": history_data["series"],
        "matched_298_markers": len(history_data["rows"]),
        "earlier_aggregate_drops": history_data["reported_drops"],
        "historical_loss": None,
        "pair55_serial_sensitivity": bound["widths"]["110"],
        "pair55_seed_bounds": bound["pair_seeds"],
        "assumption": "missing_work_only_in_disjoint_gaps_no_concurrency_or_clock_error",
        "counter_check": counters,
        "intervention": drift,
        "device_execution": False,
        "avoid_inference": "a_counter_read_can_succeed_without_a_session_and_it_resets_the_queue",
        "unknown": [
            "loss_shared_across_passes",
            "device_delivery",
            "ttft_effect",
            "timing_cause",
        ],
        "training_labels": 0,
        "forecast_rejected": True,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "check_independent_clock_enclosures_and_unobserved_intervals_without_reusing_timing_as_labels",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "fixup152_memory",
        "loss153",
        "gap156",
        "sdk154",
        "consumer150",
        "edges155",
        "sim155",
        "loss156_memory",
        "capture143",
        "host142",
        "decode139",
        "sim139",
        "sim135",
        "bias131",
        "coverage134",
        "reap115",
        "inner105_sandbox",
    )
    scope.update({"lab/portable_gpu/" + k: v for k, v in sdk.FILES.items()})
    with p.locked(store) as db:
        parent = p.plan.record(db, "fixup152_lesson")
        proof = p.plan.record(db, "fixup152_evidence")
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
        for key in ("loss156_evidence", "loss156_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "loss156_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "loss156_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["simulation155.json"] and encode(identity) == encode(INPUTS),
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
