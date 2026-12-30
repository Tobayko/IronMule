"""Keep clock, shape and worker diagnostics separate from performance labels."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_loss156_memory as prior
from . import dream_mapper159 as native
from . import dream_payload160 as payload
from . import dream_tilings158 as t
from . import dream_worker160 as worker
from .dream_match import need

p = prior.p
source = prior.source
PARENT = "31c82ffd20030b386bdd0f046009277a444241810f9cdeb614240001dd01beee"
EXTERNAL = prior.EXTERNAL
INPUTS = {
    "reference.json": prior.INPUTS["reference.json"],
    "account151.json": prior.INPUTS["account151.json"],
    "gap156.json": prior.PINS["gap156.json"],
}
PINS = {
    "pre157.md": "5a81c73e1c0bcdf6cf7fdfead7b9295978b9b84ffc9b49adb208aae426a223ca",
    "pre158.md": "862aa21f57594904780001a376fe51912fe5793777d09f03c20f2c17ab56ab52",
    "pre160.md": "0fda82a3ae56d491f41c9803968bf6c1ce147171a3647cb5f984985eb738d35e",
    "pre-worker160.md": "d51fa29e9c891f50dc5d4a2039e92a22aeaef58dbb2a868e78202ee68711cfef",
    "backlog157.md": "3d7f3bb3221c70048d473ffb4195ce1bd97036032a73e180440300632e24bcb8",
    "lesson156.json": "aca164e79bdef713babf0020883c59627ec8e1113ac7c8df971337392f682033",
    "origin157.json": "8b9558e2a76951ef1eb875ff4f967020b70f75464fa6ac246ea95e16d22e53d4",
    "lane160.json": "ad33917367789df59f034a3003378a220261e2625a267e6ab6874ded6e4f50b8",
    "clock157.json": "4abe6023c324933f469447948acf1e2f60ae6520bb5de514a98b759e86f7ad9a",
    "routes158.json": "3069bce6a4dbf34711e5de1f24e0c9e84a301799406f6c71d0736a14ae94650c",
    "cpu110.json": "69d20051ac17a1ee94fe6cd8e6bdedc32ac1baef3e984e527229e0653348a15c",
    "bounds158.json": "a9bae15a8dcee52a805ad7f2f563f18daa874c63963ab336296bf0a3313918b5",
    "witness158.bin": "56b0232db0aa981a6fc7d8a7a3ca2ee26558d46a85f6d294a2eb651a8e4e24c9",
    "native159.json": "dad7a86e42470e2dc0072a9140d15dced0fcd56d6cd23c2706fd39276fad2a39",
    "payload160.json": "5db74f6b4af238300b2a08a00cec72da4aa71862fe5028eaabbc3079f1a2f67b",
    "stock115.json": "2bf88527380e6f13350f42593fdb72f6d054944462212b333b753671a0a10ab1",
    "timed115.json": "03382e13a02f80d3c89d470cb63f24c4e24fbebbfe1f4f18b46f6e10d4fb09e8",
    "summary115.json": "a1d53e1218c521977dcbcbde28b613290df69500f8064096ae835a7d0f101b73",
    "worker160.json": "32b20a400befca3d90e06951a0d7fb503619202648091f89dc8e545c50f82ddd",
    "hook160.json": "5053265354e7e44b14230bb9e3902e2524d0a2e9ded41237ce7a62b14313add5",
    "calibration160.json": "ec63ef63a183445f1cd32a14f793312ec84a21d2bd3047789cc9c0c054291845",
    "counters160.txt": "772ea1065496bcca0db3722256adf7112b30dcc0ad058c7ca8bb5cdded8d4b25",
    "repair.md": "d8d63bc9a67d5e9f3d00ff75cbcd87bfe5c2f8b7d45b0c2dd0e01b29b9798d6f",
}
OTHER = {
    "lab/portable_gpu/dream_mapper159.cpp": "dc0d37a301837dc428cc9a215068f7c7e3b18cce1417cf913a29952c5e1f5487",
    "tests/engine/test_dream_clock157.py": "614583f4b52067505cd6f0d5f58f6c75dfeca53cf5ab2add5129ecf0de0d7cdb",
    "lab/portable_gpu/dream_worker160.hpp": "ebed44695b5ff9687fd33ce6b2c4667ec45b87d321a69809d6bae05b8b7971ce",
    "lab/portable_gpu/dream_worker160.cpp": "604e217cce904ce9b6843eef02b73f03caccf406f170e9a5ba5401d331a4c1d5",
    "tests/engine/test_dream_worker160.py": "ea4d69409d3f13a37cfbbdf919d00c82f58b5798b697ef58b522aa1d4a51dc2b",
    "lab/portable_gpu/route_fixture.py": "1a6482d5016dde615dc8df4cb7275c0ef3ea4de20f3c87422714b7f9481c2dd6",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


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

    parent = parse("lesson156")
    need(
        sha(encode(parent)) == PARENT
        and parent["next"] == "pause"
        and parent["forecast_rejected"] is True
        and not any(parent[k] for k in p.plan.DENY),
        "missing veto",
    )
    origin = parse("origin157")
    lane = parse("lane160")
    need(
        origin["upstream"] == lane["upstream"]
        and origin["files"].items() <= lane["files"].items()
        and origin["files"]["ggml/src/ggml-cuda/mmid.cu"] == native.MAPPER
        and origin["route_capture"]["routes.json"] == t.LABELS
        and origin["changed"] == ["_run"],
        "changed mapper or trace",
    )
    current = parse("clock157")
    bounds = parse("bounds158")
    previous = parse("gap156")
    need(
        parent["profile"]
        == current["profile"]
        == bounds["profile"]
        == previous["profile"]
        == t.cov.PROFILE
        and len(current["rows"]) == 76
        and not current["clock_calibrated"]
        and not current["event_loss_excluded"]
        and current["gain"] is current["ttft"] is None
        and current["training_labels"] == 0
        and current["next"] == "pause",
        "changed profile",
    )
    pair = current["widths"]["110"]
    proof = pair["interior"]
    markers = [r for r in current["rows"] if r["width"] == 110]
    need(
        len(markers) == pair["windows"] == 12
        and proof["recorded_ns"] == previous["widths"]["110"]["recorded_ns"]
        and pair["left"] + pair["right"] + proof["uncovered_ns"]
        == previous["widths"]["110"]["uncovered_ns"]
        and all(
            r["interior"]["leaders"] == ["q4"]
            and all(x["lower_margin_half_ns"] > 0 for x in r["ideal_rounding"].values())
            for r in markers
        ),
        "insufficient margin",
    )
    receipt = parse("native159")
    stream = raw["witness158.bin"]
    need(
        receipt
        == native.record(
            receipt["compiled"], native.expected(stream, raw["routes158.json"])
        )
        and bounds["labels"] == t.LABELS
        and bounds["witness"] == native.SCHEDULE
        and bounds["controls"] == {"110": 468, "298": 234}
        and bounds["timing"] is None
        and not bounds["transfer"]
        and not bounds["adoption"]
        and bounds["histograms"] == t.cpu(raw["cpu110.json"])
        and len(bounds["rows"]) == 234
        and bounds["summary"] == t.summary(bounds["rows"]),
        "unverified scope",
    )
    loads = parse("payload160")
    need(
        loads == payload.review(bounds, stream)
        and all(half["forced_more"] == 117 for half in loads["halves"].values()),
        "unsupported word estimate",
    )
    workers = parse("worker160")
    hook = parse("hook160")
    calibration = parse("calibration160")
    need(
        workers == worker.recheck(raw)
        and hook["program"] == native.HOOK
        and hook["flags"] == native.FLAGS
        and hook["output"] == sha(raw["counters160.txt"])
        and hook["timed_model"] is False
        and calibration == worker.calibration(raw["counters160.txt"]),
        "unverified CPU windows",
    )
    return parent, current, bounds, loads, workers, calibration


def diagnose(reports):
    parent, current, bounds, loads, workers, calibration = reports
    width = current["widths"]["110"]
    control = [
        r["after_removing_solo"]
        for r in workers["rows"]
        if r["same_before_head"] and r["case"][0] == 11501
    ]
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["bounds158.json"],
        "level": "archive_observation_and_isolated_cpu_controls",
        "hypothesis": "fewer_columns_imply_fewer_source_words_in_both_loops",
        "finding": "refuted_for_all_234_j16_route_maps_no_device_timing",
        "scope": parent["scope"],
        "profile": parent["profile"],
        "pair": {
            "markers": width["windows"],
            "span": width["span"],
            "leading": width["left"],
            "trailing": width["right"],
            "holes": width["interior"]["uncovered_ns"],
            "assumption": "serial_internal_gaps_only_no_unknown_overlap",
            "q4_lower_margin_half_ns": width["ideal_rounding"]["q8_with_fixup"][
                "lower_margin_half_ns"
            ],
        },
        "routes": bounds["labels"],
        "source_words": loads["halves"],
        "y_ambiguous": sum(
            r["y_word_sign"]["both_signs"] for r in bounds["summary"].values()
        ),
        "prefix": {
            "trial": PINS["timed115.json"],
            "controls": workers["negative_controls"],
            "still_behind_both": workers["still_behind_both"],
            "seed_11501_ns": control,
        },
        "model_free_controls": {
            k: calibration[k]
            for k in (
                "both_compute_supported",
                "sleep_detected",
                "runnable_channel_supported",
                "serialized_clock_excess_ns",
            )
        },
        "technical_failure": "thread_creation_first_harness_preserved_process_limits",
        "unknown": [
            "physical_traffic",
            "matching_110_gpu_routes",
            "worker_time_during_v115",
            "clock_alignment",
            "service_gain",
        ],
        "training_labels": 0,
        "forecast_rejected": True,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "bind_worker_clocks_to_exact_ggml_boundaries_without_model_or_performance_retest",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "loss156_memory",
        "clock157",
        "tilings158",
        "mapper159",
        "payload160",
        "worker160",
        "clock160_memory",
        "gap156",
        "consumer150",
        "shape121",
        "coverage134",
        "factor115_memory",
        "factor115_check",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "loss156_lesson")
        proof = p.plan.record(db, "loss156_evidence")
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
        for key in ("clock160_evidence", "clock160_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "clock160_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "clock160_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["bounds158.json"] and encode(identity) == encode(INPUTS),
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
