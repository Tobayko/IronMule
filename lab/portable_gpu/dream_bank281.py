"""Reconstruct the work order, machine evidence and host receipt offline.

This observer never compiles a file, launches the subject, loads the driver
or takes out a lease. The pinned transcript is the portable part. The GGUF
and CPU tensors are needed for a separate, private recomputation.
"""

import json
import re
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_bank276_verify as observation
from . import dream_bank279 as model
from . import dream_bank280 as machine
from . import dream_tail262 as audit
from .dream_match import need

cuda = model.cuda
search = model.search
NAMES = (*search.ARMS, "reuse")
SEALED = {
    "images280.json": "8b343271a88c541ef6da77db07045f5e0e88fa2295321b0467b42592bd5cb23e",
    "steps275.json": "c706f7d888cfd3d3801c746b9980355bc65a8d31f21bbd71091b3edc1916c77b",
    "begin-observe276a.json": "5489def8517f8fa1cece3bcdb887e10d36690d3c28fedaa6d129293fcfb231ad",
    "expected278.json": "0be7a31da587cee0802c01c41784cf27983e633d9c323ea3061070bc823ab0ad",
    "frames276.json": "a6163f817057db782a6d9baf1a679f9084c73960d10b7e4eb129fc60209b6f25",
    "intervals273.json": "a122ab8dc95e93bb3bcade083e8a127e44e5c5ed6553e222e09aceaa828fb57e",
    "launch254.txt": "e31852cce8fea0559e6919c0260435b1641522358e1ddd2c4ce6a4c261940f34",
    "record276.txt": "892040dfdfe7dceda647b8af1a4e862ebaa0f1b620eed2c4983c4b9d8cc1ff8d",
    **{
        k: search.history.INPUTS[k]
        for k in ("begin261.json", "direct251.py", "inventory230.json")
    },
    "attest271.json": search.history.PINS["attest271.json"],
}


def get(raw, key):
    doc = json.loads(raw[key + ".json"])
    need(encode(doc) + b"\n" == raw[key + ".json"], "noncanonical record")
    return doc


def ptx(entry, arm):
    key = "permuted" if arm == "reuse" else arm
    need(
        entry.startswith(b".entry " + cuda.symbol(key)[6:].encode() + b"(")
        and b".local" not in entry
        and not re.search(rb"\b(?:atom\.|trap\b|red\.)", entry),
        "PTX scope",
    )
    parts = entry.split(b"bar.sync")
    load = parts[0].find(b"cp.async.cg.shared.global")
    commit = parts[0].find(b"cp.async.commit_group;")
    wait = parts[0].find(b"cp.async.wait_group 0;")
    need(
        len(parts) == 3
        and 0 <= load < commit < wait
        and b", 16, dead;" in parts[0][load:commit],
        "async order",
    )
    fields = (*audit.NAMES, b"ldmatrix.", b"fma.", b"cvt.f32.f16")
    plan = [[part.count(f) for f in fields] for part in parts]
    expanded = arm == "expanded"
    casts = 64 if expanded or arm == "reuse" else 128
    need(
        plan
        == [
            [0, 25, 0, 37, 3, 0, 0, 0, 0] if expanded else [0, 9, 0, 5, 7, 0, 0, 0, 0],
            [8, 0, 48, 0, 0, 0, 8 if expanded else 4, 64, casts],
            [0, 0, 6, 0, 0, 6, 0, 2, 0],
        ],
        "PTX schedule",
    )
    return casts


def translations(raw, events):
    inventory, contrast = raw["inventory230.json"], raw["attest271.json"]
    policy = get(raw, "policy274")
    search.validate(policy, inventory, contrast)
    base = audit.expand(raw["stock275.z"])
    kit = get(raw, "images280")
    images = kit["images"]
    args = get(raw, "steps275")
    obs = [raw["entry-" + a + ".z"] for a in ("expanded", "permuted")]
    proposal = model.change.propose(*obs)
    need(
        images["routed"]["image"] == audit.STOCK
        and sha(encode([images[a]["image"] for a in NAMES])) == model.inputs.SEED
        and len({m["code"] for m in images.values()}) == 6
        and all(m["unchanged"] == 128 for m in images.values()),
        "changed image",
    )
    rows = {}
    for arm in NAMES:
        follow = arm == "reuse"
        target = "permuted" if follow else arm
        tag = target + ("b" if follow else "a")
        start = "begin277" if follow else "begin275"
        before = get(raw, start)
        if follow:
            need(
                encode(before["followup"]) == encode(proposal)
                and before["parent"] == sha(raw["built-permuteda.json"]),
                "unrelated proposal",
            )
            code = model.change.generate(
                base, policy, inventory, contrast, obs, proposal
            )
        else:
            code = cuda.generate(base, policy, arm, inventory, contrast)
        built = get(raw, "built-" + tag)
        spent = get(raw, "spent-" + tag)
        entry = audit.expand(raw["entry-" + arm + ".z"])
        image = images[arm]
        need(
            before["stock"] == sha(base)
            and before["policy"] == sha(raw["policy274.json"])
            and before["sources"][target]["header"] == sha(code)
            and before["launcher"] == SEALED["launch254.txt"]
            and before["supervisor"] == SEALED["direct251.py"]
            and before["sources"][target]["recipe"] == sha(encode(args))
            and before["study"] == sha(raw["pre277.md" if follow else "pre274.md"])
            and spent == {"arm": target, "begin": sha(raw[start + ".json"])}
            and built["arm"] == target
            and built["begin"] == spent["begin"]
            and built["device_execution"] is False
            and built["cubin"] == image["image"]
            and image["section"] == cuda.symbol(target)
            and image["entry"] == sha(entry)
            and len(built["stages"]) == len(args) == 8,
            "wrong translation",
        )
        for i, (command, step) in enumerate(zip(args, built["stages"], strict=True)):
            events.append(
                (
                    tag + str(i),
                    [
                        "/usr/bin/python3",
                        "-I",
                        "-B",
                        "-c",
                        raw["launch254.txt"].decode(),
                        json.dumps(command),
                    ],
                    step,
                    sha(b""),
                    sha(b""),
                )
            )
        rows[arm] = {
            "ptx_casts": ptx(entry, arm),
            "shared": search.layout(target)["shared_bytes"],
        }
    need(
        kit["study"] == sha(raw["pre280.md"])
        and kit["kit"]
        == "250ebe97dd86617574a30daf8d8ee433e6c5d9d10bafff922078779d1ba36073"
        and kit["argv"] == ["-b", "SM86", "-hex", "-ndf", "/obj"],
        "wrong machine listing",
    )
    rows["routed"] = {"shared": 40992}
    for i, (arm, step) in enumerate(
        zip(("routed", *NAMES), get(raw, "asm280"), strict=True)
    ):
        asm = audit.expand(raw["sass-" + arm + ".z"])
        argv = [
            "/usr/bin/python3",
            "-I",
            "-B",
            "-c",
            raw["launch254.txt"].decode(),
            json.dumps(["/kit/nvdisasm", *kit["argv"]]),
        ]
        events.append(("ins" + str(i), argv, step, sha(asm), sha(b"")))
        summary = machine.summary(asm, images[arm], arm)
        rows[arm].update(
            {k: v for k, v in summary.items() if k not in ("text", "mnemonics")}
        )
    return rows, model.header(policy["solver"], obs, proposal)


def capture(raw, events):
    claim = get(raw, "begin-observe276a")
    proof = get(raw, "begin-observe276b")
    log = get(raw, "receipt-observe276b")
    need(
        proof
        == {
            "claim": SEALED["begin-observe276a.json"],
            "monitor": SEALED["record276.txt"],
            "setup": sha(raw["repair276.md"]),
        }
        and claim["worker"] == sha(Path(observation.capture.__file__).read_bytes())
        and claim["protocol"] == sha(raw["pre276.md"])
        and get(raw, "frames276")["image"]
        == claim["model"]
        == observation.capture.t.data.EXCERPT,
        "changed observation",
    )
    events.append(
        (
            "observe276b",
            ["/venv/bin/python", "-B", *claim["args"]],
            log,
            SEALED["frames276.json"],
            "0dafa15a3b442d75e857123ccbef16a439dd23e9ec0ab3ed6a8f8881193f8a7b",
        )
    )


def replay(raw, header, events):
    state = get(raw, "begin279")
    built = get(raw, "built279")
    actual = get(raw, "measured279")
    expected = get(raw, "expected278")
    args = get(raw, "begin261")["args"]
    place = args[0].index("-O2")
    args[0][place:place] = ["-mf16c", "-mavx2", "-mfma", "-ffp-contract=off"]
    need(
        state
        == {
            "source": sha(Path(__file__).with_name("dream_bank279.cpp").read_bytes()),
            "header": sha(header),
            "args": args,
            "oracle": SEALED["expected278.json"],
            "supervisor": SEALED["direct251.py"],
            "rule": sha(raw["pre278.md"]),
        }
        and all(state[k] == built[k] for k in state)
        and get(raw, "spent279")
        == {
            "image": built["binary"],
            "menu": expected["vectors"],
            "expected": expected["answer"],
        }
        and actual["length"] == expected["bytes"]
        and actual["actual"] == expected["answer"]
        and expected["seed"] == model.inputs.SEED
        and expected["device"] is False
        and expected["qualified"] is False,
        "host substitution",
    )
    for i, (cmd, stage) in enumerate(
        zip(args, built["stages"] + [actual["stage"]], strict=True)
    ):
        events.append(
            (
                "cpu" + str(i),
                cmd,
                stage,
                actual["actual"] if i == 3 else sha(b""),
                sha(b""),
            )
        )
    panels = {}
    for name in ("equal", "mixed", "synthetic"):
        subset = [v for v in expected["records"] if v["tag"][0] == name]
        widths = [v["width"] for v in subset]
        need(
            len(subset) == 24 and set(widths) == set(range(1, 9)), "insufficient widths"
        )
        panels[name] = {
            "maps": len(widths),
            "assignments": sum(widths),
            "both_paths": sum(widths) * 2048,
            "split_fma_disagreement": sum(v["split_fma_changes"] for v in subset),
        }
    need(
        actual["length"] == sum(p["both_paths"] for p in panels.values()) * 4,
        "missing answers",
    )
    return panels


def transcript(raw):
    need(all(sha(raw[k]) == d for k, d in SEALED.items()), "unbound panel or account")
    events = []
    rows, header = translations(raw, events)
    capture(raw, events)
    panels = replay(raw, header, events)
    monitors = get(raw, "monitors281")
    need(
        len(events) == len(monitors) == len(set(monitors.values())) == 51
        and {name for name, *_ in events} == set(monitors),
        "worker substitution",
    )
    duration = 0
    for name, args, receipt, out, err in events:
        report = monitors[name].encode()
        audit.monitor.validate(report, receipt["status"], receipt["children"])
        need(
            receipt["tag"] == name
            and receipt["argv"] == sha(encode(args))
            and receipt["monitor"] == sha(report)
            and receipt["stdout"] == out
            and receipt["stderr"] == err
            and type(receipt["elapsed_ns"]) is int
            and 0 < receipt["elapsed_ns"] < 121_000_000_000,
            "worker error",
        )
        duration += receipt["elapsed_ns"]
    return {
        "static": rows,
        "panels": panels,
        "workers": len(events),
        "isolated_process_ns": duration,
        "technical_failure": "first_capture_helper_receipt_missing_reacquired_exact_bytes",
        "predicted_conversion_delta": -64,
        "actual_ptx_delta": rows["reuse"]["ptx_casts"] - rows["permuted"]["ptx_casts"],
        "actual_physical_delta": rows["reuse"]["conversions"]
        - rows["permuted"]["conversions"],
        "gpu_ns": None,
        "gpu_executed": False,
        "activation": False,
        "approved": False,
        "g2": False,
        "new_cost": 0,
    }
