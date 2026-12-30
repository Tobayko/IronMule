"""Independent replay of J8 receipts, compiler bodies and control failures."""

import json
import struct
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_pairs482_image as im
from . import dream_pairs483_image as compact
from . import dream_pairs487_binding as original
from . import dream_pairs488_check as oracle
from . import dream_pairs489_defer as delayed
from . import dream_pairs490_review as selection
from . import dream_pairs492_observer as diagnostic
from .dream_match import need
from .dream_pairs494_counters import digest, get, same, unpack


def all_steps(raw):
    steps = {}

    def append(row):
        if type(row) is list:
            for x in row:
                append(x)
        if type(row) is dict:
            if "monitor" in row and "tag" in row:
                same(steps.setdefault(row["tag"], row), row)
            for x in row.values():
                append(x)

    for k in get(raw, "inventory494"):
        if k.endswith(".json"):
            append(json.loads(raw[k]))
    return steps


def workers(raw):
    monitors = get(raw, "monitors494")
    steps = all_steps(raw)
    withheld = {"alter488missing", "direct492"}
    need(
        len(steps) == 342
        and len(monitors) == 344
        and {k + ".monitor" for k in set(steps) | withheld} == set(monitors),
        "incomplete worker set",
    )
    times = Counter()
    for name, value in monitors.items():
        key = name[:-8]
        lines = value.splitlines()
        need(
            len(lines) == 2 and len(value) <= 4096 and value.endswith("\n"),
            "unframed monitor",
        )
        first, exit_ = [json.loads(line) for line in lines]
        need(
            type(first.get("child-pid")) is int and first["child-pid"] > 0,
            "unknown worker",
        )
        same(exit_, {"exit-code": 139 if key in withheld else 0})
        if key in withheld:
            continue
        row = steps[key]
        need(
            type(row["status"]) is int
            and row["status"] == 0
            and row["children"] == []
            and sha(value.encode("ascii")) == row["monitor"]
            and all(digest(row[k]) for k in ("argv", "stdout", "stderr"))
            and type(row["elapsed_ns"]) is int
            and row["elapsed_ns"] > 0,
            "invalid worker receipt",
        )
        times[key] = row["elapsed_ns"]
    builds = get(raw, "native494")
    parts = builds["parts"]
    arms = sorted({x[0] for x in parts})
    need(
        len(arms) == 16
        and len(parts) == 48
        and not builds["execute"]
        and builds["private"],
        "incorrect archive",
    )
    compile_ns = Counter()
    for name in arms:
        key = name + "a"
        data = get(raw, "built-" + key)
        need(
            not data["device_execution"] and len(data["stages"]) == 8, "invalid compile"
        )
        for i, row in enumerate(data["stages"]):
            tag = key + str(i)
            same(row, steps[tag])
            compile_ns[name] += times[tag]
        same([v[1] for v in parts if v[0] == name], ["object", "ptx", "cubin"])
        for arm, field, n, s in parts:
            if arm == name:
                need(
                    0 < n < (32 << 20) and s == data[field] and digest(s),
                    "wrong private component",
                )
    return {
        "bound": len(steps),
        "uncredited": sorted(withheld),
        "elapsed_ns": sum(times.values()),
        "compiler_units": len(arms),
        "compile_ns": sum(compile_ns.values()),
        "compilation": dict(compile_ns),
        "device": False,
    }


def binary(text, info):
    """Derive words from the listing instead of using unit names as identities."""
    entries = text.decode("ascii").splitlines()
    need(
        0 < len(text) <= 1 << 20
        and len(entries) == 1 + info["bytes"] // 8
        and entries[0] == im.machine.HEAD,
        "truncated listing",
    )
    body = bytearray()
    for low, high in zip(entries[1::2], entries[2::2], strict=True):
        first = im.machine.ROW.fullmatch(low)
        second = im.machine.NEXT.fullmatch(high)
        need(first and second and int(first[1], 16) == len(body), "unbound instruction")
        body.extend(struct.pack("<QQ", int(first[3], 16), int(second[1], 16)))
    need(
        len(body) == info["bytes"] and sha(bytes(body)) == info["code"],
        "changed binary",
    )
    return bytes(body)


def listings(raw):
    proofs = get(raw, "effect482")
    short = get(raw, "review483")
    matrix = get(raw, "review490")
    refs = {}
    small = {}
    stats = {}
    for v, names in [
        ("482", im.ARMS),
        ("483", compact.g.NEW),
        ("487", get(raw, "check487")["records"]),
        ("489", get(raw, "check489")["records"]),
    ]:
        for a in names:
            tag = v + "-" + a
            row = get(raw, "asm" + tag)
            meta = row["image"]
            stream = unpack(raw["sass" + tag + ".z"])
            ptx = unpack(raw["entry" + tag + ".z"])
            body = binary(stream, meta)
            need(sha(stream) == row["listing"], "changed listing")
            if v == "482" and a in (im.BASE, "ap", "tp", "wp"):
                same(
                    row["inspection"],
                    {"blocked": True, "unchanged": True, "source": im.BASE},
                )
                need(
                    meta["code"] == im.HISTORICAL
                    and row["listing"] == get(raw, "asm482-pj8x0")["listing"],
                    "changed alias",
                )
            else:
                receipt = row["inspection"]["step"]
                need(receipt["stdout"] == row["listing"], "different process output")
            if v == "482":
                decoded = im.parse(stream, meta)
                refs[a] = meta, body
                same(meta, proofs["images"][a])
            elif v == "483":
                decoded = compact.parse(stream, meta)
                small[a] = meta, body
            else:
                manifest = get(raw, "check" + v)
                same(sha(encode(row)), manifest["records"][a])
                if tag != "487-read00":
                    same(
                        get(raw, "receipt" + tag),
                        {"worker": row["inspection"], "pin": sha(encode(receipt))},
                    )
                decoder = original if v == "487" else delayed
                decoded = decoder.inspect(
                    stream, meta, body, receipt, sha(encode(receipt))
                )
            same(im.stats(meta, decoded, ptx), row["data"])
            stats[v, a] = row["data"]
    same(im.contrast(refs), proofs["contrast"])
    same(
        compact.compare(
            {
                **{k: refs[k] for k in im.ARMS if k not in ("untagged", "tagged")},
                **small,
            },
            refs,
        ),
        short["result"],
    )
    for name, spec in get(raw, "final491")["receipts"].items():
        v, a = ("489", "read03") if name == "reader" else ("487", "write02")
        same(spec["code"], stats[v, a]["code"])
        need(
            spec["same_body"] and not spec["executed"] and not spec["service"],
            "changed full compile",
        )
        same(sha(unpack(raw["entry491-" + name + ".z"])), spec["entry"])
    for v in ("487", "489"):
        front = matrix["reports"][v]
        readers = {
            a: entry
            for (run, a), entry in stats.items()
            if run == v and a.startswith("read")
        }
        writers = {
            a: entry
            for (run, a), entry in stats.items()
            if run == "487" and a.startswith("write")
        }
        same(
            selection.screen(
                front["domain"],
                readers,
                writers,
                stats["482", "tg"],
                stats["482", "tagged"],
            ),
            front["result"],
        )
    return {
        "listings": len(stats),
        "probes_erased": sorted(proofs["contrast"]["issues"]),
        "guarded": len(small),
        "guarded_distinct": short["result"]["complete_binary_contrast"],
        "screened": [
            matrix["reports"][k]["result"]["eligible"] for k in ("487", "489")
        ],
        "selected": matrix["reports"]["489"]["result"]["recompile"],
        "programs": len(matrix["reports"]["489"]["result"]["trials"]),
        "original_missed": get(raw, "check487")["original_missed"],
        "selection_only": True,
    }


def numeric(raw):
    trial = get(raw, "numeric484")
    reference = get(raw, "reference484")
    draft = get(raw, "draft484")
    verified = get(raw, "verified488")
    tickets = [get(raw, f"spent-cpu484x{i:02}") for i in range(len(draft["rows"]))]
    same(
        oracle.verify_panel(
            draft, reference, trial, get(raw, "compiled484"), tickets, verified["mark"]
        ),
        verified["claims"],
    )
    sums = Counter()
    for i, worker in enumerate(trial["workers"]):
        tag = f"cpu484x{i:02}"
        same(worker, get(raw, "answer-" + tag))
        out = raw[tag + ".out"]
        need(sha(out) == worker["receipt"]["stdout"], "wrong counts")
        counts = json.loads(out)
        same(counts, reference["graph"][i]["counts"])
        sums.update(counts)
    same(dict(sums), verified["total"])
    retained = get(raw, "closing492")
    need(
        not retained["original_credited"]
        and retained["original_signal"] == 139
        and not retained["pass_to_service"]
        and len(retained["kept"]) == 7,
        "wrong missing write outcome",
    )
    for key, proof in retained["kept"].items():
        answer = get(raw, "answer-alter488" + key)
        need(
            answer["detected"] and answer["changed"] == proof["changed"] > 0,
            "unseen incorrect value",
        )
    diagnostic.require_abort("abort", get(raw, "calibration492")["child"])
    same(sorted(diagnostic.faults.COVERAGE), sorted(retained["alternate_diagnostic"]))
    for case, proof in retained["alternate_diagnostic"].items():
        child = get(raw, "child-abort492" + case)
        diagnostic.require_abort(case, child["result"])
        need(
            proof["signal"] == -6 and proof["marker"] == child["result"]["err"],
            "unexpected missing write",
        )
    return {
        "cpu_fused_and_split": 2 * sums["elements"],
        "not_interchangeable": verified["split_fused_different"],
        "corrupt_receipts": sum(verified["checks"].values()),
        "detected": len(retained["kept"]),
        "first_signal": 139,
        "first_credited": False,
        "observed_aborts": len(retained["alternate_diagnostic"]),
        "observer_faults": sum(retained["monitor_changes"].values()),
        "service": False,
    }
