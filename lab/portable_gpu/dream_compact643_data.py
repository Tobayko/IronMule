"""Frozen source menus and independent static SM86 replay for eight compact units."""

from dataclasses import dataclass

from ironmule._experience_store import encode, sha
from ironmule.trial_forecast import Forecaster, Proposal, Result
from ironmule.trial_portfolio import Portfolio

from . import dream_nibble517_image as image
from . import dream_tensor611_screen as screen
from .dream_match import need
from .dream_pairs494_counters import get, same, unpack

# isort: split
from . import dream_coverage594_session as monitor

TAGS = (610, 612, 613, 614, 615, 628, 629, 631)
ARMS = "01234567"
PINS = "ac69cf0a295bd840acd53cd39199b246a24a8e3153b47fe65df304546d05628b"
TOOLCHAIN = "55332dfd69b2a83a18ee8fb3e6272f8357c0e0e7800b9db79e2939341d407204"
CAP = 2_000_000_000
FIXED = 24_000_000_000
FEATURES = (
    "generic",
    "late",
    "parity",
    "adjacent",
    "first0",
    "first1",
    "first2",
    "first3",
    "next0",
    "next1",
    "next2",
    "next3",
    "swap0",
    "swap1",
    "capacity",
    "packet_lo",
    "packet_hi",
    "y",
    "x0",
    "base",
    "bits",
    "mask",
    "multiply",
    "fragment",
    "row1",
    "row2",
    "row3",
)
MARGINS = (
    "registers",
    "opcodes",
    "fold_sites",
    "fold_lead",
    "fold_late",
    "pair_sites",
    "pair_lead",
    "pair_late",
    "single_sites",
    "single_lead",
    "single_late",
)
DOMAIN = sha(
    encode(
        ["compact_sm86_screen", TOOLCHAIN, FEATURES, MARGINS, screen.BASE, CAP, FIXED]
    )
)


def sources():
    names = ["plan643.md"]
    for tag in TAGS:
        t = str(tag)
        names.extend(
            h + t + ".json"
            for h in (
                "begin",
                "compiled",
                "linked",
                "lock",
                "beforeDis",
                "complete",
                "structure",
            )
        )
        for k in ARMS:
            names.extend((f"member{t}{k}.json", f"declaration{t}{k}.z"))
            if tag != 612 or int(k) < 4:
                names.extend(
                    (
                        f"spent-asm{t}{k}.json",
                        f"run{t}{k}.json",
                        f"sass{t}{k}.monitor",
                        f"listing{t}{k}.z",
                    )
                )
    return names


def model():
    return Portfolio(Forecaster(DOMAIN, 1 + len(FEATURES), len(MARGINS), CAP))


def features(design):
    """Only intervention coordinates. Never include response or study identity."""
    axes = {
        k: design[k]
        for k in ("generic", "late", "adjacent", "multiply", "fragment")
        if k in design
    }
    if "projection" in design:
        axes["parity"] = design["projection"][-1]
    if "layout" in design:
        width, parity, lo, hi = design["layout"]
        axes.update(
            capacity=width / 4, parity=parity, packet_lo=lo / 8, packet_hi=hi / 8
        )
    if "capacity" in design:
        axes.update(
            capacity=design["capacity"] / 4,
            y=design["issue"].index(4) / 4,
            x0=design["issue"].index(0) / 4,
        )
    if "bits" in design:
        axes.update(base=1, bits=design["bits"] - 15)
    if "swap" in design:
        axes.update(swap0=design["swap"] & 1, swap1=design["swap"] >> 1)
    if type(design.get("mask")) is bool:
        axes["mask"] = design["mask"]
    for key, label in (("mask", "first"), ("second_mask", "next")):
        if type(design.get(key)) is int:
            for j in range(4):
                axes[label + str(j)] = (design[key] >> j) & 1
    for i, mask in design.get("rows", ()):
        axes["row" + str(i)] = mask / 127
    need(set(axes) <= set(FEATURES), "unknown source factor")
    return (1, *(float(axes.get(k, 0)) for k in FEATURES))


def response(row):
    margins = [(118 - row["registers"]) / 16, -int(bool(row["unreviewed"]))]
    for path in ("fold", "pair", "single"):
        limit, lead = screen.BASE[path]
        loop = row["inherited"][path]
        timing = loop["timing"]
        margins.extend(
            [
                (limit - loop["sites"]) / 256,
                (timing["lead"] - lead) / 64,
                -int(bool(timing["late"])),
            ]
        )
    need(
        (min(margins) >= 0) == row["preflight"] == (not row["resource_vetoes"]),
        "different gate",
    )
    return tuple(margins)


@dataclass(frozen=True)
class Panel:
    name: str
    fixed_ns: int
    results: tuple
    declared: tuple
    mode: str = "inspect"

    def design(self):
        return [r.proposal.wire() for r in self.results]

    def measurements(self):
        return [r.wire() for r in self.results]


def collect(raw, t, clock, workers):
    begin = get(raw, "begin" + t)
    compiled = get(raw, "compiled" + t)
    linked = get(raw, "linked" + t)
    lock = get(raw, "lock" + t)
    fence = get(raw, "beforeDis" + t)
    complete = get(raw, "complete" + t)
    study = get(raw, "structure" + t)
    owners = study["source"]
    keys = [j for j in ARMS if owners[j] == j]
    price = study["compiled_ns"]
    need(
        begin["toolchain"] == TOOLCHAIN
        and sha(encode(begin)) == compiled["draft"] == lock["draft"]
        and not any(
            r[k] for r in (begin, linked, study) for k in ("device", "service", "grant")
        )
        # "selected" contains the parent programs from the earlier unit.
        and begin["forecast"]["selected"]
        == {
            "610": [],
            "612": ["0"],
            "613": ["2"],
            "614": [],
            "615": ["0", "4"],
            "628": ["6"],
            "629": [],
            "631": [],
        }[t]
        and 0 < price == linked["ns"] == compiled["cost_ns"] <= FIXED
        and clock
        < lock["t"]
        < linked["end"]
        == compiled["end"]
        < complete["start"]
        == fence["start"]
        and linked["end"] - lock["t"] >= price
        and sha(encode(linked)) == fence["proof"]
        and linked["source"] == owners
        and fence["order"] == linked["order"] == keys
        and len(keys) == complete["count"] == 8 - study["aliases"],
        "incorrect build or study order",
    )
    clock = fence["start"]
    results = []
    for j in ARMS:
        design = begin["forecast"]["conditions"][j]
        entry = begin["units"]["s"]["entries"][j]
        same(entry["program"], design)
        owner = owners[j]
        code = get(raw, "member" + t + j)
        asm = unpack(raw["listing" + t + owner + ".z"], 1 << 20)
        ptx = unpack(raw["declaration" + t + j + ".z"], 1 << 20)
        ops = image.listing(code, asm)
        row = screen.screen(code, ops, ptx, study["control"])
        same(row, study["study"][j])
        need(
            row["code"] == linked["code"][j] and code["unit"] == j,
            "unmatched instruction image",
        )
        if j != owner:
            need(
                owner < j and study["study"][owner]["code"] == row["code"],
                "unbound alias",
            )
            same(study["study"][owner], row)
            continue
        tag = "sass" + t + j
        monitor_data = raw[tag + ".monitor"]
        record = get(raw, "run" + t + j)
        step = record["step"]
        ticket = get(raw, "spent-asm" + t + j)
        ns = step["elapsed_ns"]
        pid = monitor._monitor(monitor_data)
        same(record["image"], code)
        same(record["ticket"], ticket)
        need(
            pid not in workers
            and ticket["source"] == row["code"]
            and ticket["proof"] == sha(encode(code))
            and sha(raw["run" + t + j + ".json"]) == complete["receipts"][j]
            and step["tag"] == tag
            and record["seal"] == sha(encode(step))
            and step["monitor"] == sha(monitor_data)
            and step["stdout"] == sha(asm)
            and step["stderr"] == sha(b"")
            and step["status"] == 0
            and not step["children"]
            and clock < ticket["start"] < record["end"] <= complete["end"]
            and 0 < ns <= min(CAP, record["end"] - ticket["start"]),
            "unverified inspection",
        )
        workers.add(pid)
        clock = record["end"]
        axes = features(design)
        proposal = Proposal(entry["header"], sha(encode(axes)), axes)
        results.append(
            Result(
                proposal,
                DOMAIN,
                row["code"],
                response(row),
                int(row["preflight"]),
                row["preflight"],
                ns,
            )
        )
    order = tuple(keys.index(j) for j in begin["forecast"]["order"] if j in keys)
    need(
        sorted(order) == list(range(len(keys)))
        and len({r.proposal.features for r in results}) == len(keys)
        and sum(r.elapsed_ns for r in results) == study["inspect_ns"],
        "lost intervention or time",
    )
    return Panel(t, price, tuple(results), order), complete["end"]


def panels(raw):
    need(
        sha(encode({k: sha(raw[k]) for k in sources()})) == PINS,
        "unrecognized source archive",
    )
    clock = 0
    workers = set()
    units = []
    for t in TAGS:
        panel, clock = collect(raw, str(t), clock, workers)
        units.append(panel)
    results = [r for p in units for r in p.results]
    need(
        len(workers)
        == len(results)
        == len({r.proposal.source for r in results})
        == len({r.image for r in results})
        == 60,
        "duplicated feedback",
    )
    return tuple(units)
