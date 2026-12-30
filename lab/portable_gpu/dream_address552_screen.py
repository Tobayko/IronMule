"""Replay all three address experiments and the uncompromised selection gate."""

import json

from ironmule._experience_store import encode, sha

from . import dream_address536_effect as grid
from . import dream_address539_effect as offsets
from . import dream_address542_effect as index
from . import dream_address543_full as full
from . import dream_nibble531_screen as source
from .dream_match import need
from .dream_pairs494_counters import get, same, unpack

TOOL = "250ebe97dd86617574a30daf8d8ee433e6c5d9d10bafff922078779d1ba36073"
FLAGS = ["-b", "SM86", "-hex", "-ndf", "/obj"]
RECIPE = "a6b27ef6bed630794bc5d34671125be8a845e5f1c7f88c2f7e48e5712724cd68"


def command(raw, args):
    cmd = raw["launch254.txt"]
    need(sha(cmd) == get(raw, "root532")["launch"], "changed worker")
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
        "535": ("536", "534", 8, "address534", grid),
        "538": ("539", "537", 2, "anchor537", offsets),
        "541": ("542", "540", 6, "index540", index),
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
        control = unit == "534" and group == "0"
        label = "533" if control else unit
        image, last, elapsed = build(
            raw, costs, label, "address533" if control else prefix, group, last
        )
        need(elapsed == joined["cost"][group], "compile drift")
        for arm in plans["units"][group]["arms"]:
            tag = group + arm
            begin = get(raw, "member" + edition + tag)
            ptx = unpack(raw["declaration" + edition + tag + ".z"])
            origin = joined["source"][tag]
            need(
                origin == ("522" + arm if control else edition + tag)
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
            if not control:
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
    args = [get(raw, "census522" if mode == "536" else "matched536")]
    if mode == "542":
        args.append(get(raw, "matched539"))
    verdict = checker.summary(*args, plans["plan"], details, labels)
    same(verdict, get(raw, "matched" + mode))
    return verdict, final["end"]


def screens(raw, costs):
    menu = source.actions()
    refs = source.controls(raw)
    last = 0
    results = []
    for x in ("535", "538", "541"):
        verdict, last = inspect(raw, costs, x, menu, refs, last)
        results.append(verdict)
    grid_, moves, final = results
    bound = get(raw, "independent542")
    same(bound["sources"], [sha(encode(x)) for x in results])
    image, end, elapsed = build(raw, costs, "543", "full543", "xpg9", last)
    receipt = get(raw, "final543")
    need(
        not grid_["eligible"]
        and not moves["eligible"]
        and len(final["eligible"]) == 15
        and final["winner"] == bound["winner"] == full.WINNER
        and final["distinct"] == 48
        and receipt["receipts"]["x_pg9"]["image"] == image
        and elapsed == receipt["ns"]["x_pg9"]
        and end == receipt["end"]
        and sha(raw["census542.json"]) == full.CENSUS
        and sha(raw["matched542.json"]) == full.SELECTION,
        "improper selection",
    )
    return bound
