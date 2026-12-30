"""Reopen nine signed CPU compiler panels in chronological order.

Start from the full diagnostic tables. Recompute the original decisions,
including all supplemental gates, before deduplicating compiled images.
Use the duration of a complete compiler unit, never an equal split among
the eight entry points. No inference takes place.
"""

import json
from dataclasses import dataclass

from ironmule._experience_store import encode, sha

from . import dream_address536_effect as grid
from . import dream_address552_screen as first
from . import dream_frontier576_effect as frontier
from . import dream_packets556_effect as packets
from .dream_match import need
from .dream_pairs494_counters import digest, get, same, unpack

STUDIES = (536, 539, 542, 556, 559, 562, 576, 579, 582)
UNITS = (8, 2, 6, 8, 10, 8, 8, 2, 4)
ARMS = ("x_pg2", "x_pg3", "x_pg4", "x_pg9", "y_pg1", "y_pg2", "y_pg5", "y_pgc")
COPIES = {
    (556, 0): (542, 4),
    (556, 3): (556, 1),
    (556, 7): (556, 5),
    (576, 0): (562, 0),
}
CONTROL = [
    "census497",
    "decision502",
    "result503",
    "final504",
    "run497sgc",
    "run503",
    "rule517",
]
LISTING = [
    "declaration497sgc",
    "declaration503",
    "declaration504-ec",
    "declaration504-sgc",
    "listing497sgc",
    "listing503",
]
CATALOG = "f8d5c815f4b1b11b52e404e02a161635bf475b2b12dfe23d4beb1cd6f2c25de6"


@dataclass(frozen=True)
class Unit:
    tag: int
    position: int
    source: dict
    compiled_ns: int
    rows: tuple[dict, ...]
    checks: tuple[int, ...]
    passed: tuple[bool, ...]


def _read(raw, tag):
    info = get(raw, "history597")
    need(sha(encode(info)) == CATALOG, "different retrospective panel")
    blob = raw[f"stacks597-{tag}.z"]
    need(info[str(tag)]["digest"] == sha(blob), "changed compiler evidence")
    body = unpack(blob)
    rows = json.loads(body)
    need(body == encode(rows) and type(rows) is dict, "invalid archived source")
    stamps = {k: sha(encode(v) + b"\n") for k, v in rows.items()}
    same(
        info[str(tag)],
        {
            "records": len(rows),
            "source": sha(encode(stamps)),
            "digest": sha(blob),
            "size": len(blob),
            "raw": len(body),
        },
    )
    return rows


def _time(step):
    need(
        step["children"] == []
        and type(step["status"]) is int
        and step["status"] == 0
        and step["stderr"] == sha(b"")
        and all(digest(step[k]) for k in ("argv", "stdout", "monitor"))
        and type(step["elapsed_ns"]) is int
        and step["elapsed_ns"] > 0,
        "invalid worker",
    )
    return step["elapsed_ns"]


def _compiler(rows, tag, index, design, link):
    name = (
        "address534",
        "anchor537",
        "index540",
        "pack554",
        "link557",
        "carry560",
        "lane574",
        "anchor577",
        "stage580",
    )[STUDIES.index(tag)]
    name = {(536, 0): "address533", (576, 0): "affine574"}.get((tag, index), name)
    doc = rows[f"built-{name}{index}a.json"]
    ns = sum(_time(s) for s in doc["stages"])
    need(
        doc["arm"] == name + str(index)
        and doc["device_execution"] is False
        and len(doc["stages"]) == 8
        and ns == link["cost"][str(index)]
        and 0 < ns <= 24_000_000_000
        and (
            index == 0
            and tag in (536, 576)
            or doc["begin"] == sha(encode(design) + b"\n")
        ),
        "unmatched compiler duration",
    )
    return ns


def _decision(tag, index, arm, census, source, control, row, before):
    result = grid.gate.classify(source, census, control)
    metrics = grid.measures(census, result)
    same(result.record(), row["label"])
    same(metrics, row["metrics"])
    need(source.key == arm and row["image"] == result.code, "changed program")
    if tag != 536:
        need(bool(row["extra"]) == ("opcode" in result.veto), "missed opcode veto")
    supplementary = []
    strict = []
    if tag >= 556:
        base = before[542]["by_cell"]["4x_pg9"]["metrics"]
        supplementary = packets.additional(metrics, base, [5, 4])
        same(supplementary, row["additional"])
    if tag >= 576:
        base = before[562]["by_cell"]["0x_pg9"]["metrics"]
        strict = frontier.additional(metrics, base, 3)
        if tag == 576 and not index:
            strict.append("control")
        same(strict, row["strict"])
    return not any((result.veto, supplementary, strict, tag == 556 and index == 0))


def recover(raw):
    menu = first.source.actions()
    control = first.source.controls(raw)["ec"]
    prior = {}
    known = {}
    seen = set()
    units = []
    omitted = []
    end = 0
    for tag, n in zip(STUDIES, UNITS, strict=True):
        rows = _read(raw, tag)
        name = f"begin{tag - 2}" + ("b" if tag == 576 else "") + ".json"
        design = rows[name]
        link = rows[f"linked{tag - 1}.json"]
        evidence = rows[f"matched{tag}.json"]
        counts = rows[f"census{tag}.json"]
        cells = evidence["by_cell"]
        expected = [str(j) + arm for j in range(n) for arm in ARMS]
        need(
            design["toolchain"] == first.source.TOOLCHAIN
            and design["recipe"] == first.RECIPE
            and link["tool"] == first.TOOL
            and link["args"] == first.FLAGS
            and end < link["end"]
            and link["pins"][name] == sha(encode(design) + b"\n")
            and all(
                doc[k] is False
                for doc in (design, link, evidence)
                for k in ("device", "service", "grant")
            )
            and evidence["g2"] is False
            and evidence["ttft"] is None
            and evidence.get("order", evidence.get("arm_order")) == expected
            and set(expected)
            == set(cells)
            == set(link["code"])
            == set(counts)
            == set(link["source"]),
            "incomplete chronology or code",
        )
        end = link["end"]
        passed = set()
        for i in range(n):
            key = str(i)
            paid = _compiler(rows, tag, i, design, link)
            selected = []
            costs = []
            flags = []
            unit = design["units"][key]
            need(unit["arms"] == list(ARMS), "changed bundle")
            for arm in ARMS:
                k = key + arm
                row = cells[k]
                origin = link["source"][k]
                rec = rows["run" + origin + ".json"]
                image = rec["image"]
                inspected = _time(rec["step"])
                need(
                    image["code"] == row["image"] == link["code"][k]
                    and image["unit"] == arm
                    and image["stack"] == image["frame"] == 0
                    and image["registers"] == 122 + row["metrics"]["pressure"]
                    and rec["seal"] == sha(encode(rec["step"]))
                    and inspected <= 2_000_000_000,
                    "invalid inspection",
                )
                flag = _decision(tag, i, arm, counts[k], menu[arm], control, row, prior)
                if flag:
                    passed.add(k)
                flags.append(flag)
                selected.append(row)
                costs.append(inspected)
            need(paid + sum(costs) <= 40_000_000_000, "uncovered whole unit")
            source = {
                "compiler": unit["source"],
                "actions": [design["entries"][key][k]["full"] for k in ARMS],
                "plan": design["plan"],
            }
            item = Unit(
                tag, i, source, paid, tuple(selected), tuple(costs), tuple(flags)
            )
            if (tag, i) in COPIES:
                earlier = known[COPIES[tag, i]]
                same(
                    [v["label"] for v in item.rows], [v["label"] for v in earlier.rows]
                )
                same(
                    [v["metrics"] for v in item.rows],
                    [v["metrics"] for v in earlier.rows],
                )
                need(
                    not any(flags) and item.checks == earlier.checks,
                    "invalid inherited outcome",
                )
                omitted.append(item)
                continue
            stamps = {v["image"] for v in selected}
            need(len(stamps) == 8 and not seen.intersection(stamps), "unlisted alias")
            seen.update(stamps)
            known[tag, i] = item
            units.append(item)
        need(
            len(passed) == len(evidence["eligible"])
            and passed == set(evidence["eligible"]),
            "unmatched outcome",
        )
        prior[tag] = evidence
    need(len(seen) == 416 and len(omitted) == 4, "unmatched archive")
    return tuple(units), tuple(omitted)
