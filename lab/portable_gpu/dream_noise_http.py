"""Reproducible, diagnostic-only transfer of the measured HTTP control variation."""

import json
from itertools import chain

from ironmule._experience_store import encode, sha

from . import dream_noise as plan
from . import dream_noise_stage as stage
from . import dream_noise_veto as veto

margin = veto.margin
archive = margin.archive
need = archive.need
ROOT = plan.ROOT / "results"
PINS = "0cbfe733d87a7ff59d0a057dc858459122d678ab5b8ef96e06866bbdd1fd8625"
HISTORY = "e6825a6bfd5e7e728a74c28cbbecc20e3fee413fedb9360d08c71600017eeb0e"


def read(name, pin):
    raw = archive.bundle._read(ROOT / (name + "-20261226.json"), 2 << 20)
    need(sha(raw) == pin, "receipt pin")
    doc = json.loads(raw)
    need(encode(doc) + b"\n" == raw, "noncanonical receipt")
    return doc


def inputs():
    return read("rtx-a6000-noise-sources", PINS)


def history():
    return read("rtx-a6000-noise", HISTORY)


def validate(data, pins, parents):
    need(set(data) == set(pins) == {"main", "separate"}, "archive coverage")
    expected = {
        r["observation"]: r["device"] for r in parents if r["watcher"] == "passed"
    }
    need(
        len(expected) == 18
        and {s["parent"]: s["device"] for s in data["main"]} == expected,
        "G1 parent mismatch",
    )
    need(
        not {r["device"] for r in parents}.intersection(
            r["device"] for r in data["separate"]
        ),
        "external host",
    )
    for group, n, m, devices in (("main", 18, 52, 16), ("separate", 2, 4, 2)):
        rows = data[group]
        need(
            len(rows) == n
            and sum(len(r["attempts"]) for r in rows) == m
            and len({s["device"] for s in rows}) == devices
            and [row["bundle"] for row in rows]
            == [pins[group][s] for s in sorted(pins[group])],
            "archive coverage",
        )
    all_rows = list(chain(*data.values()))
    for key in ("bundle", "parent"):
        need(len({r[key] for r in all_rows}) == len(all_rows), "duplicate transfer")
    observed = set()
    for study in all_rows:
        need(study["attempts"], "missing trial")
        for a in study["attempts"]:
            need(
                a["trial"] not in observed and a["status"] == "veto",
                "duplicate or unexpected result",
            )
            observed.add(a["trial"])
            for p, order, seed in zip(
                a["rounds"], margin.ORDERS, archive.paired_35b.SEEDS, strict=True
            ):
                need(
                    p["seed"] == seed
                    and p["order"] == order
                    and type(p["mixed_tps_gated"]) is bool,
                    "order or study mismatch",
                )
                need(set(p["values"]) == set(margin.METRICS), "metric coverage")
                veto.bounds.check(p)


def analyze(data):
    parents = archive.origin.load()
    archive.origin.parent.analyze(parents)
    validate(data, inputs(), parents)
    main, other = data["main"], data["separate"]
    first = margin.parent_test(parents)
    first["update"] = False
    base = next(r for r in parents if r["bundle"] == archive.LAST)
    first["vetoes"] = [
        {
            k: veto.compare(
                k, [r["performance"]["2"][k][key] for key in ("A", "candidate", "AA")]
            )
            for k in archive.origin.parent.TAILS
        }
        for r in base["rounds"]
    ]
    return {
        "g1": first,
        "g2_controls": margin.transfer(main, other),
        "primary": veto.describe(main),
        "older_external": veto.describe(other),
        "targets": veto.propose(main, other),
        "wave_diagnosis": stage.recommend(main, other),
        "post_hoc": True,
        "rank_change": False,
        "cause_proven": False,
        **plan.DENY,
    }


def verify_private(root):
    """Optional raw verification in a private study directory. No networking."""
    data = archive.extract(root, inputs())
    for group, entries in inputs().items():
        for name, study in zip(sorted(entries), data[group], strict=True):
            folder = (
                root / name / ("pilot/observation" if group == "main" else "analysis")
            )
            filename = "g2.zip" if name in ("mixed-35b", "a6000-retest") else "last.zip"
            veto.bounds.attach(folder / filename, study)
    need(encode(data) == encode(history()), "measurement extraction")
    return analyze(data)


if __name__ == "__main__":
    print(encode(analyze(history())).decode())
