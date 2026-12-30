"""Independent byte reconstruction and a bounded cold-journal rehearsal.

The archived statements attest to local checks. Their public replay checks
the committed inputs, coverage and scope. No private value, key or transfer
of authorization is needed for that replay.
"""

from ironmule._experience_store import encode, sha

from . import dream_coverage595_numerics as direct
from .dream_match import need
from .dream_pairs494_counters import get, same

PRE = {
    "before594.json": "e25346d77836d685818c7006b1e5fd30159d5f6887399a9cd101589b1aeac955",
    "reference592.json": "55dc63fa5db8df609cd42a39093e06f5d29202856192e1f6699455c3e293107d",
    "linked595.json": "f8eccea8d9ce3460155fee131d9da463ca635804861d1a302a7f9a1ce957bdc4",
    "forecast593.json": "de206af16a25893b5e9f3c0333adf857f758b489899c1b0aed53ca25c9e395f7",
}
EXTRA = {
    "restored591.json": "ae2513f418d648eaa25f73035ae021e8ea5bbe8332a77a9b4e2e7aebcf0ab651",
    "segment596.json": "f30c0de5fe1d8f82e95f96e7da95797e64ad33a7b4deb34e0df706316c49683d",
    "segment596preview.json": "1ba2a3151697cccc9fe0b3a312b2a58e1dc8b845cf92b3b9812d283ab2a9bf2a",
    "independent596.json": "151cac23ff97ff83af5e08cb4cbb93fe07f2d80a9e4cff6142ecf0f79df6ffb3",
}


def pinned(raw):
    for k, v in (PRE | EXTRA).items():
        need(sha(raw[k]) == v, "changed prospective inputs or supplementary checks")


def independent(raw, inventory):
    data = get(raw, "independent596")
    dt = data["duration_ns"]
    need(type(dt) is int and dt > 0, "invalid replay interval")
    same(
        data,
        dict(
            work={
                "subgroups": inventory["assigned"] * 8,
                "zero": 0,
                "halves": 68,
                "jobs": inventory["batches"],
                "words": inventory["words"],
                "columns": inventory["assigned"],
                "input_bytes": inventory["in_bytes"],
                "output_bytes": 4 * inventory["words"],
                "groups": inventory["groups"],
                "inactive": inventory["idle"],
            },
            plans=sha(raw["forecast593.json"]),
            oracle=sha(raw["reference592.json"]),
            method=sha(raw["batch596.py"]),
            duration_ns=dt,
            **direct.SHADOW,
        ),
    )
    return data


def rehearsal(raw):
    before = get(raw, "restored591")
    preview = get(raw, "segment596preview")
    after = get(raw, "segment596")
    restore = {k: before[k] for k in ("restoration_ns", "lookup_ns")}
    intervals = {
        k: after[k]
        for k in ("elapsed_ns", "check_ns", "saved_ns", "restore_ns", "recall_ns")
    }
    need(
        all(
            type(v) is int and v > 0
            for v in (*intervals.values(), *restore.values(), preview["elapsed_ns"])
        )
        and sum(intervals.values()) < 2 * intervals["elapsed_ns"]
        and type(after["end_bytes"]) is int
        and preview["bytes"] <= after["end_bytes"] <= 64 << 20,
        "unbounded or incomplete restart",
    )
    need(
        get(raw, "base591")["memory"] == sha(raw["dream_frontier590_memory.py"]),
        "unexpected cold journal",
    )
    same(
        before,
        dict(
            artifacts=12481,
            entries=399,
            identity=True,
            launch=False,
            lesson=direct.PARENT,
            count=1896,
            next="pause",
            size=236027904,
            **restore,
        ),
    )
    same(
        preview,
        dict(
            source="26a0a76e0db135ac2d18d6696a1c1f0431f6dcac05b4cb006abcee939fca166c",
            stamp="52f7570574b1552453efb9396e61243840c5f75e4dd6a0b60f8ceb1c49666b0a",
            blobs=3596,
            bytes=33087201,
            fields=4,
            elapsed_ns=preview["elapsed_ns"],
            **direct.SHADOW,
        ),
    )
    modules = [
        "lab/portable_gpu/dream_journal_segment.py",
        "lab/portable_gpu/dream_journal_segment_source.py",
        "tests/engine/test_dream_cold_segment.py",
    ]
    same(
        after,
        dict(
            parent=direct.PARENT,
            original_entries=before["entries"],
            original_bytes=before["size"],
            end_bytes=after["end_bytes"],
            transfer=preview["blobs"],
            payload=preview["bytes"],
            carried=preview["fields"],
            verified=before["count"],
            rows=1 + preview["fields"],
            identity=True,
            source_unchanged=True,
            advisory=True,
            temporary=True,
            modules={k: sha(raw[k.rsplit("/", 1)[1]]) for k in modules},
            labels=0,
            published=False,
            **intervals,
            **direct.SHADOW,
        ),
    )
    return after


def rejections(raw, report):
    """Distinguish exhaustive interruption cases from actual completed outputs."""
    pauses = get(raw, "gaps596")
    mutations = get(raw, "mutate596")
    lengths = []
    count = 0
    for layer in get(raw, "bound591")["records"]:
        count += layer["batches"] * 3 + 1
        lengths.append(count)
    expected = report["inventory"]["batches"]
    need(
        len(lengths) == 159 and expected == 4104 and count == 12471,
        "incomplete restart proof",
    )
    same(
        pauses,
        dict(
            tests={
                **dict.fromkeys(("opened", "monitored", "checked"), expected),
                **dict.fromkeys(
                    ("alien", "lost_marker", "lost_worker", "lost_open", "lost_result"),
                    159,
                ),
            },
            accepted=160,
            order=get(raw, "forecast593")["order"],
            lengths=lengths,
            units="synthetic_enumeration",
            duration_ns=pauses["duration_ns"],
            method=sha(raw["gaps596.py"]),
            **direct.SHADOW,
        ),
    )
    rejected = dict.fromkeys(
        (
            "input",
            "binary",
            "program",
            "seed",
            "plan",
            "answers",
            "carries",
            "words",
            "device",
            "end",
            "stdout",
            "children",
            "status",
            "stderr",
            "elapsed_ns",
            "extra",
            "net",
            "collision",
            "failed",
            "signal",
            "boolean",
            "duplicate_pid",
            "overlap",
        ),
        expected,
    )
    rejected.update(
        dict.fromkeys(("short", "duplicate", "reorder", "trailing", "cut"), 159)
    )
    same(
        mutations,
        dict(
            rejected=rejected,
            verified=sha(encode(report)),
            evidence=sha(raw["witness595.json"]),
            method=sha(raw["challenge596.py"]),
            normal_ns=mutations["normal_ns"],
            fault_ns=mutations["fault_ns"],
            **direct.SHADOW,
        ),
    )
    need(
        all(
            type(v) is int and v > 0
            for v in (
                pauses["duration_ns"],
                mutations["fault_ns"],
                mutations["normal_ns"],
            )
        ),
        "missing audit time",
    )
    return {
        "actual_receipt_mutations": sum(rejected.values()),
        "interruption_cases": sum(pauses["tests"].values()),
        "valid_prefixes": pauses["accepted"],
    }
