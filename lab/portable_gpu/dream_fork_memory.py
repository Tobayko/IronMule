"""One local causal diagnostic. Retain the interrupted wave and the rejected forecast."""

from ironmule._experience_store import encode, sha

from . import dream_fork_bounds as bounds

review, need = bounds.review, bounds.need
capture, p = review.capture, review.p
plan = capture.plan
PINS = {
    "experiment.json": "12650ab9d385c7fc1211e8cbb28cc08fa0b35b27a751f2d4c1bc60e436e7371e",
    "review.json": "a2e0584f482981d1040ee18088300ce797c7140c9b2329c8442ad4a4997754af",
    "limits.json": "b14337ec8bf8673ee08632991a7ab7e8a598f1d7e4b59fad9f64e065b9938f03",
    "boundary.md": bounds.PLAN,
    "check_selector.py": "fdf89ab18db773290bd25c4cd6db6c922ed58ce3c7b242fa958ada50b35e8a38",
    "independent.json": "036e76c27a80ff9c2f7353a2c8913d3c856e316dc402125258715f04d6d52722",
}


def read(folder):
    blobs = {k: plan.proof.pinned(folder, k, v) for k, v in PINS.items()}
    for key, pin in {
        **capture.INTERRUPTION,
        "protocol.md": plan.PIN,
        "design.md": capture.DESIGN,
        "serial.json": capture.SERIAL,
        "oracle.py": capture.ORACLE,
    }.items():
        blobs[key] = plan.proof.pinned(folder, key, pin)
    return blobs


def reconcile(blobs):
    pins = {
        **PINS,
        **capture.INTERRUPTION,
        "serial.json": capture.SERIAL,
        "protocol.md": plan.PIN,
        "design.md": capture.DESIGN,
        "oracle.py": capture.ORACLE,
    }
    need({k: sha(v) for k, v in blobs.items()} == pins, "unrecognized worker evidence")
    parse = plan.proof.training_history._json
    serial = parse(blobs["serial.json"])
    data = parse(blobs["experiment.json"])
    result = review.review(data, serial)
    limits = bounds.analyze(data, result)
    independent = parse(blobs["independent.json"])
    need(
        encode(result) + b"\n" == blobs["review.json"]
        and encode(limits) + b"\n" == blobs["limits.json"]
        and encode([b["effects"] for b in result["blocks"]])
        == encode(independent["comparisons"])
        and independent["metrics"].keys() == result["scores"].keys()
        and all(
            abs(v - independent["metrics"][k]) <= 1e-12
            for k, v in result["scores"].items()
        ),
        "unreconciled worker result",
    )
    return serial, data, result, limits


def diagnose(serial, data, result, limits):
    """Scope every exclusion to this exact execution support, never to another device."""
    blocks = result["blocks"]
    same = all(x["dynamic_equals_vector"] for x in limits["blocks"])
    starts = [r["workers"]["D"]["first_already_seen"] for r in blocks]
    windows = [x for r in limits["blocks"] for x in r["stock"].values()]
    need(
        len(blocks) == 4 and len(windows) == 8 and len(starts) == 4, "missing controls"
    )
    too_late = all(n == 16 for n in starts)
    bounded = limits["below_control_gap"] == 4
    return {
        **result["lesson"],
        "source": PINS["experiment.json"],
        "cpu": sha(encode(serial["cpu"])),
        "training": data["fit"]["training"],
        "duplicate_of": "V" if same else None,
        "first_tokens_already_visible": starts,
        "read_bound_below_drift": bounded,
        "largest_free_read_gain": max(w["rate_ceiling_gain"] for w in windows),
        "require_fresh_inputs": True,
        "probe_before_first": too_late,
        "next_observation": "native_decode_return" if bounded and too_late else None,
        "applies_to_gpu": False,
    }


def remember(store, folder, *, restore=False):
    blobs = read(folder)
    serial, data, result, limits = reconcile(blobs)
    scope = p.scope(
        "fork_memory",
        "fork_review",
        "fork_bounds",
        "fork_capture",
        "fork_worker",
        "fork_fit",
    )
    lesson = diagnose(serial, data, result, limits)
    with p.locked(store) as db:
        rid, registered = capture.bind(db, folder, restore=restore)
        need(encode(serial) == encode(registered), "changed enrollment")
        need(
            restore or all(p.plan.record(db, k) for k in ("fork_resume", "fork_fit")),
            "uncommitted worker run",
        )
        resume, _ = capture.continuation(db, folder, serial, rid, restore=True)
        fit = p.plan.save(
            db, "fork_fit", capture.mandate()["scope"], data["fit"], [resume, rid]
        )
        evidence = p.plan.save(
            db,
            "fork_evidence",
            scope,
            {
                "pins": PINS,
                "source": plan.PARENT,
                "interrupted_after": 1,
                "retained": 28,
                **p.plan.DENY,
            },
            [resume, fit, rid],
            {k: blobs[k] for k in PINS},
        )
        p.plan.save(db, "fork_lesson", scope, lesson, [evidence, fit, resume])
    return lesson


def next_probe(store, folder, cpu, trial):
    """Suggest observation only for the locally committed trial on its original setup."""
    with p.locked(store) as db:
        evidence, fit, resume, lesson = [
            p.plan.record(db, "fork_" + k)
            for k in ("evidence", "fit", "resume", "lesson")
        ]
        need(
            evidence
            and fit
            and resume
            and lesson
            and lesson["dependencies"] == [evidence["id"], fit["id"], resume["id"]],
            "missing verified lesson",
        )
        known = lesson["payload"]
        need(
            trial == known["source"] and sha(encode(cpu)) == known["cpu"],
            "foreign trial or hardware",
        )
    replayed = remember(store, folder)
    need(encode(replayed) == encode(known), "changed timing lesson")
    return {
        "observe": known["next_observation"],
        "before_first": known["probe_before_first"],
        "avoid_duplicate": known["duplicate_of"],
        "require_fresh_inputs": True,
        **p.plan.DENY,
    }
