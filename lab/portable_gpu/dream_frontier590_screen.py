"""Replay all three activation address experiments and the uncompromised selection gate."""

import json

from ironmule._experience_store import encode, sha

from . import dream_frontier576_effect as grid
from . import dream_frontier579_effect as offsets
from . import dream_frontier582_effect as index
from . import dream_frontier583_full as full
from . import dream_nibble531_screen as source
from .dream_match import need
from .dream_pairs494_counters import get, same, unpack

TOOL = "250ebe97dd86617574a30daf8d8ee433e6c5d9d10bafff922078779d1ba36073"
FLAGS = ["-b", "SM86", "-hex", "-ndf", "/obj"]
RECIPE = "a6b27ef6bed630794bc5d34671125be8a845e5f1c7f88c2f7e48e5712724cd68"


def command(raw, args):
    cmd = raw["launch254.txt"]
    need(sha(cmd) == get(raw, "lock574b")["pins"]["launch254.txt"], "changed worker")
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
        "575": ("576", "574b", 8, "lane574", grid),
        "578": ("579", "577", 2, "anchor577", offsets),
        "581": ("582", "580", 4, "stage580", index),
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
        if edition == "575" and group == "0":
            image, last, elapsed = build(raw, costs, "574", "affine574", group, last)
        else:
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
                    "5610" + arm
                    if edition == "575" and group == "0"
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

    def previous(stage, report):
        return (
            get(raw, "begin" + stage),
            get(raw, "census" + report),
            get(raw, "matched" + report),
            get(raw, "independent" + report),
            raw["plan" + str(int(report) + 1) + ".md"],
        )

    if mode == "576":
        args = (
            get(raw, "begin560"),
            get(raw, "matched562"),
            get(raw, "summary573"),
            get(raw, "forecasts572"),
            raw["plan574.md"],
            get(raw, "census568"),
            get(raw, "census551"),
        )
    elif mode == "579":
        args = previous("574b", "576")
    else:
        args = previous("577", "579") + previous("574b", "576")[:3]
    verdict = checker.summary(
        args,
        plans["plan"],
        get(raw, "begin554"),
        get(raw, "matched556"),
        details,
        labels,
    )
    same(verdict, get(raw, "matched" + mode))
    challenge = get(raw, "independent" + mode)
    need(
        challenge["proof"] == sha(encode(verdict))
        and challenge["winner"] == verdict["winner"]
        and challenge["compared"] == len(tags := verdict["order"]) == len(details)
        and len(set(tags)) == len(tags)
        and not challenge["grant"]
        and not challenge["service"]
        and not challenge["device"],
        "missing second screen",
    )
    return verdict, final["end"]


def screens(raw, costs):
    menu = source.actions()
    refs = source.controls(raw)
    last = get(raw, "success572")["end"]
    results = []
    for edition in ("575", "578", "581"):
        verdict, last = inspect(raw, costs, edition, menu, refs, last)
        results.append(verdict)
    grid_, moves, final = results
    image, end, elapsed = build(raw, costs, "583", "full583", "xpg3", last)
    receipt = get(raw, "final583")
    codes = [v["image"] for r in results for v in r["by_cell"].values()]
    need(
        not grid_["eligible"]
        and not moves["eligible"]
        and final["eligible"] == ["1x_pg3", "3x_pg3"]
        and final["winner"] == full.WINNER
        and [m["distinct"] for m in results] == [64, 16, 32]
        and len(set(codes)) == len(codes) == 112
        and receipt["receipts"]["x_pg3"]["image"] == image
        and receipt["receipts"]["x_pg3"]["code"]
        == final["by_cell"][full.WINNER]["image"]
        and elapsed == receipt["ns"]["x_pg3"]
        and end == receipt["end"]
        and sha(raw["census582.json"]) == full.CENSUS
        and sha(raw["matched582.json"]) == full.SELECTION,
        "improper selection",
    )
    tests = [r["predict"] for r in results]
    return {
        "winner": final["winner"],
        "sources": [sha(encode(x)) for x in results],
        "scope": "compiled_structure_only",
        "forecasts": tests,
        "correct_prediction": [
            tests[0]["pack_supported"],
            tests[0]["signed_supported"],
            tests[1]["supported"],
            tests[1]["lead_supported"],
            tests[1]["focus_supported"],
            tests[2]["sites_supported"],
            tests[2]["lead_supported"],
            tests[2]["focus_supported"],
        ],
        "grant": False,
        "service": False,
        "elapsed": None,
        "device": False,
    }
