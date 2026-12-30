"""Exercise loss, hand-edits and nonidentical replay against the actual cold panel."""

from copy import deepcopy

from ironmule._experience_store import encode, sha

from . import dream_ledger452_bridge as bridge
from .dream_match import need

product = bridge.product
study = bridge.study


def _reject(mutant):
    try:
        # Recompute the caller's digest. The inner contract must still catch it.
        product.restore(mutant, sha(mutant))
    except ValueError:
        return
    raise ValueError("accepted corrupt native profile")


def edited(payload):
    data, _ = product.restore(payload, sha(payload))
    tests = 0
    cases = set()
    for i, task in enumerate(data["tasks"]):
        for j, block in enumerate(task["blocks"]):
            runs = block["runs"]

            def replace(new, *, old=block, source=runs):
                old["runs"] = new
                try:
                    _reject(encode(data) + b"\n")
                finally:
                    old["runs"] = source

            for k, entry in enumerate(runs):
                replace(runs[:k] + runs[k + 1 :])
                tests += 1
                cases.add((i, j, k))
                # Duplicate the entire observation in place of its other control.
                replace([*runs[:k], runs[(k + 3) % 6], *runs[k + 1 :]])
                tests += 1
                if k not in (1, 3):
                    continue
                need(entry["observed"] and entry["regions"], "wrong vector")
                for change in (
                    "missing",
                    "late",
                    "slot",
                    "charge_wait",
                    "residual",
                    "role",
                ):
                    new = deepcopy(entry)
                    end = new["regions"][-1]
                    slot = end["slots"][0]
                    if change == "missing":
                        new["regions"].pop()
                    elif change == "late":
                        new["first"][slot] = end["end"] - 1
                    elif change == "slot":
                        end["slots"][0] = True
                    elif change == "charge_wait":
                        name = min(end["work"])
                        end["work"]["barriers"] = end["work"].pop(name)
                    elif change == "residual":
                        end["residual"] -= 1
                    else:
                        new["observed"] = False
                    replace([*runs[:k], new, *runs[k + 1 :]])
                    tests += 1
    need(len(cases) == 384 and tests == 1536, "incomplete transfer checks")
    need(encode(data) + b"\n" == payload, "mutation leaked")
    return {
        "deleted": 384,
        "copied": 384,
        "inner": tests - 2 * len(cases),
        "refused": tests,
    }


def _process_faults(raw):
    for stage, index in study.PROBE + study.TIMED:
        root = study.name(stage, index)
        packet = root + ".z"
        for k, bad in (
            ("short", raw[packet][:-1]),
            ("second_frame", raw[packet] + raw[packet]),
        ):
            yield root, k, {packet: bad}, True
        # Both self-consistent diagnostic clock failures and stale frame hashes.
        for key in ("monitor", "stderr"):
            p = root + "." + key
            head = root + "-end.json"
            doc = study.load(raw, root + "-end")
            extra = raw[p] + (
                b"\n"
                if key == "monitor"
                else b"runtime error: simulated observer failure\n"
            )
            doc["receipt"][key] = sha(extra)
            yield root, key, {p: extra, head: encode(doc) + b"\n"}, False
        header = study.load(raw, root + "-start")
        header["id"] = index + 1
        doc = study.load(raw, root + "-end")
        doc["start"] = sha(encode(header) + b"\n")
        yield (
            root,
            "id",
            {
                root + "-start.json": encode(header) + b"\n",
                root + "-end.json": encode(doc) + b"\n",
            },
            False,
        )


def processes(raw):
    d = study.load(raw, "plan451")
    labels = set()
    for tag, kind, changes, rebind in _process_faults(raw):
        changed = raw | changes
        if rebind:
            head = study.load(raw, tag + "-end")
            head["receipt"]["stdout"] = sha(changed[tag + ".z"])
            changed[tag + "-end.json"] = encode(head) + b"\n"
        _, stage, i = tag.split("-")
        try:
            study.tech.process(
                changed,
                tag,
                d["staged"],
                study.PLAN,
                study.BINARY[stage],
                stage,
                int(i),
                study.MODULE,
                (d["stamp"], 0),
            )
        except ValueError:
            labels.add((tag, kind))
        else:
            raise ValueError(f"accepted malformed observer {kind}")
    need(len(labels) == 180, "incomplete process fault set")
    return {
        "observations": 36,
        "refused": len(labels),
        "set": sha(encode(sorted(labels))),
    }
