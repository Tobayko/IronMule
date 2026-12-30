"""Replay all three packet experiments and the uncompromised selection gate."""

import json

from ironmule._experience_store import encode, sha

from . import dream_nibble531_screen as source
from . import dream_packets556_effect as grid
from . import dream_packets559_effect as offsets
from . import dream_packets560_cut as cut
from . import dream_packets562_effect as index
from . import dream_packets563_full as full
from .dream_match import need
from .dream_pairs494_counters import get, same, unpack

TOOL = "250ebe97dd86617574a30daf8d8ee433e6c5d9d10bafff922078779d1ba36073"
FLAGS = ["-b", "SM86", "-hex", "-ndf", "/obj"]
RECIPE = "a6b27ef6bed630794bc5d34671125be8a845e5f1c7f88c2f7e48e5712724cd68"


def command(raw, args):
    cmd = raw["launch254.txt"]
    need(sha(cmd) == get(raw, "root553")["launch"], "changed worker")
    return sha(
        encode(["/usr/bin/python3", "-I", "-B", "-c", cmd.decode(), json.dumps(args)])
    )


def build(raw, costs, build_id, name, key, last):
    plans = get(raw, "begin" + build_id)
    lock = get(raw, "lock" + build_id)
    plan = plans["units"][key]
    tag = name + key
    receipt = get(raw, "built-" + tag + "a")
    time = get(raw, "window-" + tag)
    ticket = get(raw, "spent-" + tag + "a")
    recipe = get(raw, "recipe552")
    need(
        lock["draft"] == sha(encode(plans))
        and time["start"] > max(lock["t"], last)
        and time["stamp"] == sha(raw["built-" + tag + "a.json"])
        and ticket["arm"] == tag == receipt["arm"]
        and ticket["begin"]
        == receipt["begin"]
        == sha(raw["begin" + build_id + ".json"])
        and plans["toolchain"] == source.TOOLCHAIN
        and sha(encode(recipe)) == RECIPE == plans.get("recipe", plan.get("recipe"))
        and len(recipe) == len(receipt["stages"]) == 8
        and not plans["device"]
        and not plans["grant"],
        "unbound compile",
    )
    elapsed = 0
    for i, (job, step) in enumerate(zip(recipe, receipt["stages"], strict=True)):
        need(
            step["argv"] == command(raw, job)
            and step["tag"] == tag + "a" + str(i)
            and step["stdout"] == step["stderr"] == sha(b""),
            "changed build arguments",
        )
        elapsed += step["elapsed_ns"]
    need(
        0 < elapsed == costs["compilation"][tag] < time["end"] - time["start"],
        "incomplete compile window",
    )
    return receipt["cubin"], time["end"], elapsed


def inspect(raw, costs, edition, menu, refs, last):
    mode, unit, size, prefix, checker = {
        "555": ("556", "554", 8, "pack554", grid),
        "558": ("559", "557", 10, "link557", offsets),
        "561": ("562", "560", 8, "carry560", index),
    }[edition]
    plans = get(raw, "begin" + unit)
    joined = get(raw, "linked" + edition)
    first = get(raw, "before" + edition)
    final = get(raw, "complete" + edition)
    ids = [str(x) for x in range(size)]
    need(
        first["proof"] == sha(encode(joined))
        and joined["args"] == FLAGS
        and joined["tool"] == TOOL
        and sorted(plans["units"]) == ids == sorted(joined["cost"])
        and final["start"] == first["start"] > joined["end"]
        and first["order"] == joined["order"]
        and final["count"] == len(set(joined["order"])) == len(final["receipts"])
        and not joined["device"]
        and not joined["grant"],
        "unknown panel",
    )
    details = {}
    labels = {}
    pending = []
    for group in ids:
        image, last, elapsed = build(raw, costs, unit, prefix, group, last)
        need(elapsed == joined["cost"][group], "compile drift")
        for arm in plans["units"][group]["arms"]:
            tag = group + arm
            begin = get(raw, "member" + edition + tag)
            ptx = unpack(raw["declaration" + edition + tag + ".z"])
            origin = joined["source"][tag]
            need(begin["code"] == joined["code"][tag], "unrecognized image digest")
            need(
                origin
                == (
                    "5414" + arm
                    if edition == "555" and group == "0"
                    else edition
                    + next(
                        t
                        for t, value in joined["code"].items()
                        if value == begin["code"]
                    )
                )
                and begin["image"] == image
                and begin["code"] == joined["code"][tag],
                "changed specialisation",
            )
            run = get(raw, "run" + origin)
            stream = unpack(raw["listing" + origin + ".z"])
            action = menu[arm]
            instructions = checker.bind(action, begin, origin, run, stream, ptx)
            details[tag], labels[tag] = checker.inspect(
                action, begin, instructions, ptx, refs
            )
            if origin == edition + tag:
                pending.append(tag)
    same(details, get(raw, "census" + mode))
    need(
        last == joined["end"]
        and pending == joined["order"]
        and len(details) == 8 * size,
        "incomplete interventions",
    )
    last = first["start"]
    for tag in pending:
        origin = edition + tag
        run = get(raw, "run" + origin)
        step = run["step"]
        ticket = get(raw, "spent-asm" + origin)
        need(
            ticket == run["ticket"]
            and ticket["start"] > last
            and run["end"] - ticket["start"] > step["elapsed_ns"] > 0
            and final["receipts"][tag] == sha(raw["run" + origin + ".json"])
            and ticket["proof"] == sha(encode(run["image"]))
            and ticket["source"] == labels[tag].code
            and step["argv"] == command(raw, ["/kit/nvdisasm", *FLAGS]),
            "inconsistent disassembly",
        )
        last = run["end"]
    need(final["end"] > last, "open inspection")
    if mode == "556":
        args = [
            get(raw, "matched542"),
            get(raw, "isolate552"),
            get(raw, "begin540"),
            raw["plan553.md"],
        ]
    elif mode == "559":
        args = [
            get(raw, "begin554"),
            get(raw, "matched556"),
            get(raw, "census556"),
            raw["hypothesis557.md"],
        ]
    else:
        args = [
            get(raw, "begin557"),
            get(raw, "census559"),
            get(raw, "matched559"),
            slices(raw, menu),
            raw["hypothesis560.md"],
        ]
    args.append(plans["plan"])
    if mode == "562":
        args.extend([get(raw, "begin554"), get(raw, "matched556")])
    verdict = checker.summary(*args, details, labels)
    same(verdict, get(raw, "matched" + mode))
    challenge = get(raw, "independent" + mode)
    need(
        challenge["sealed"] == sha(encode(verdict))
        and challenge["winner"] == verdict["winner"]
        and challenge["eligible"] == verdict["eligible"]
        and not challenge["grant"]
        and not challenge["device"]
        and not challenge["g2"],
        "unmatched independent screen",
    )
    return verdict, final["end"]


def slices(raw, menu):
    rows = get(raw, "census559")
    scores = get(raw, "matched559")
    plan = get(raw, "begin557")["plan"]
    result = {}
    for k, item in scores["by_cell"].items():
        if item["additional"] or item["label"]["veto"] != ["opcode"]:
            continue
        h, missing = plan["variants"][int(k[0])]
        owner = get(raw, "linked558")["source"][k]
        need(
            not h
            and k[1:] == "x_pg9"
            and item["extra"] == {"IADD3.X": 1}
            and owner == "558" + k,
            "unmatched carry",
        )
        receipt = get(raw, "run" + owner)
        code = cut.old.bind(
            menu[k[1:]],
            receipt["image"],
            owner,
            receipt,
            unpack(raw["listing" + owner + ".z"]),
            unpack(raw["declaration" + owner + ".z"]),
        )
        need(item["image"] == receipt["image"]["code"], "wrong target image")
        result[k] = cut.follow(code, rows[k]["body"]["loops"]["single"], missing)
    need(len(result) == 4, "incomplete alternatives")
    return result


def screens(raw, costs):
    menu = source.actions()
    refs = source.controls(raw)
    last = 0
    results = []
    for x in ("555", "558", "561"):
        verdict, last = inspect(raw, costs, x, menu, refs, last)
        results.append(verdict)
    grid_, moves, final = results
    image, end, elapsed = build(raw, costs, "563", "full563", "xpg9", last)
    receipt = get(raw, "final563")
    need(
        not grid_["eligible"]
        and not moves["eligible"]
        and len(final["eligible"]) == 8
        and final["winner"] == full.WINNER
        and [m["distinct"] for m in results] == [48, 80, 64]
        and receipt["receipts"]["x_pg9"]["image"] == image
        and elapsed == receipt["ns"]["x_pg9"]
        and end == receipt["end"]
        and sha(raw["census562.json"]) == full.CENSUS
        and sha(raw["matched562.json"]) == full.SELECTION,
        "improper selection",
    )
    tests = [r["predict"] for r in results]
    return {
        "winner": final["winner"],
        "sources": [sha(encode(x)) for x in results],
        "scope": "compiled_structure_only",
        "forecasts": tests,
        "correct_prediction": [
            tests[0]["lower"],
            tests[0]["more"],
            tests[1]["ablation"],
            tests[1]["header"],
            tests[2]["combined"],
            tests[2]["insertion"],
        ],
        "grant": False,
        "service": False,
        "elapsed": None,
        "device": False,
    }
