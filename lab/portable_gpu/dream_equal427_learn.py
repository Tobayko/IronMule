"""Fresh forecast on unseen input shapes. Timing and success remain separate."""

from ironmule import trial_repeats as replay
from ironmule._experience_store import encode, sha
from ironmule.trial_evidence import Pair
from ironmule.trial_history import Conditions, History

from . import dream_equal426_study as study
from .dream_match import need

PROTOCOL = "5c7cbc89912d2daf9b44718cc0f9986eb9037cd72933abfc7f8fd86e23494b74"
CPU = sha(encode(study.check.identity("stock")))
DESIGN = sha(encode([study.DESIGN, study.SOURCE, PROTOCOL]))
CONTROL = sha(encode([study.probe.BINARY["exact"], 3, "unmodified_q8_parent"]))
same = study.same


def features(fold):
    return tuple(
        Conditions(
            sha(encode([DESIGN, "task", fold, i, sizes])),
            sha(encode([DESIGN, "text_family", fold, i % 4])),
            (1, sum(sizes) / 320, 2 * len(sizes) - 3, (-sum(sizes) % 6) / 5),
            20_000_000 + 4_800_000 * sum(sizes),
        )
        for i, sizes in enumerate(study.probe.CASES[fold])
    )


def labels(report, tasks, fold):
    need(
        sha(encode(tasks)) == report["task_digest"]
        and report["samples"] == 1152
        and report["held_out"] is bool(fold)
        and not report["adopt"]
        and not report["g2"],
        "unbound examples",
    )
    programs = [sha(study.gen.ir.emit(p).encode()) for p in study.gen.ir.search()[0]]
    panels = []
    for i, (example, target) in enumerate(zip(tasks, features(fold), strict=True)):
        same([example["case"], example["sizes"]], [i, study.probe.CASES[fold][i]])
        responses = []
        for arm, item in enumerate(example["arms"], 1):
            same(item["program"], arm)
            complete = True
            sequence = []
            for pair in item["pairs"]:
                series = pair["runs"]
                same([v[0] for v in series], [0, arm, 0, arm, 0, 0])
                complete = complete and all(series[k][5] == 1 for k in (1, 3))
                sequence.append(
                    Pair(
                        CONTROL,
                        tuple(v[1] for v in series),
                        tuple(v[6] for v in series),
                    )
                )
            witness = sha(
                encode([example["input"], example["projection"], item["pairs"]])
            )
            response = replay.Repeats(
                programs[arm - 1], witness, complete, tuple(sequence)
            )
            label = response.label()
            need(
                label.success == item["eligible"]
                and label.elapsed == item["charged_ns"]
                and label.saving == item["summary"]["median"]
                and label.worst == item["summary"]["worst"],
                "different experimental label",
            )
            responses.append(response)
        panels.append(replay.Panel(target, tuple(responses)))
    return tuple(panels)


def freeze(report, tasks):
    training = labels(report, tasks, 0)
    bank = replay.history(training, hardware=CPU, design=DESIGN)
    blob = bank.dump()
    restored = History.restore(
        blob, expected=sha(blob), hardware=CPU, design=bank.design
    )
    need(restored == bank, "history did not survive restart")
    plan = replay.curve.freeze(restored, features(1))
    return {
        "protocol": PROTOCOL,
        "hardware": CPU,
        "design": DESIGN,
        "attest426": sha(encode(report) + b"\n"),
        "training": report["task_digest"],
        "nominee": report["nominee"],
        "plan": plan,
        "plan_sha256": sha(encode(plan)),
        "history": sha(blob),
        "launch": False,
        "adopt": False,
    }, blob


def verify(raw, training, validation):
    report = study.load(raw, "attest426")
    result = study.load(raw, "attest427")
    bound = study.load(raw, "forecast427")
    expected, blob = freeze(report, training)
    same(expected | {"stamp": bound["stamp"]}, bound)
    need(
        sha(raw["protocol427.md"]) == PROTOCOL and raw["policy426.bin"] == blob,
        "replay forecast mismatch",
    )
    return replay.assess(
        labels(report, training, 0),
        labels(result, validation, 1),
        hardware=CPU,
        design=DESIGN,
        plan=bound["plan"],
        expected=bound["plan_sha256"],
    )
