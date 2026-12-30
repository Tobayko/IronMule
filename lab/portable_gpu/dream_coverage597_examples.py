"""Separate pre-compile decisions from measured responses.

Only static factors and declared contract regimes form the feature vector.
A new scan receives neither a prior execution time nor any current image
information through a proposal.
"""

from dataclasses import dataclass

from ironmule._experience_store import encode, sha
from ironmule.trial_forecast import Forecaster, Proposal, Result
from ironmule.trial_portfolio import Portfolio

from . import dream_coverage597_archive as archive
from .dream_match import need

CAP = {"build": 40_000_000_000, "inspect": 2_000_000_000}
COMMON = {"build": 0, "inspect": 24_000_000_000}
VALUE = 64
COLUMNS = (
    "relative",
    "adjacent",
    "reverse",
    "origin",
    "shared",
    "or",
    "payload",
    "header",
    "single_depth",
    "single_row",
    "pair_depth",
    "pair_row",
    "single_header",
    "static_packet",
    "packet_or",
    "row0",
    "row1",
    "row2",
    "row3",
    "wide",
    "unsigned",
    "lane",
    "start",
    "stage",
    "late",
    "packet_gate",
    "paired_gate",
)
MARGINS = (
    "single",
    "pair",
    "pressure",
    "single_lead",
    "pair_lead",
    "opcode",
    "timely",
    "residual",
    "single_use",
    "pair_use",
    "single_before",
    "pair_before",
    "single_independent",
    "pair_independent",
)


def schema(mode):
    need(mode in CAP, "unknown cost basis")
    return sha(
        encode(
            [
                "static_q4k_v512_sm86",
                archive.first.source.TOOLCHAIN,
                mode,
                CAP[mode],
                COLUMNS,
                MARGINS,
                VALUE,
                archive.ARMS,
            ]
        )
    )


def model(mode):
    dim = 1 + len(COLUMNS) + (13 if mode == "inspect" else 0)
    return Portfolio(Forecaster(schema(mode), dim, len(MARGINS), CAP[mode]))


def features(tag, j, plan):
    axes = {}

    def bits(k):
        for i in range(4):
            axes["row" + str(i)] = bool(k & (1 << i))

    if tag == 536:
        axes.update({k: True for k in plan["treatments"][str(j)]})
    else:
        axes["adjacent"] = True
    if tag == 539:
        axes["shared"] = True
        axes["origin"] = plan["proposals"][j]["record"][0] / 16
    if tag == 542:
        row = plan["hypotheses"][j]
        axes["or"] = row["operator"] == "|"
        axes["payload"] = bool(row["sites"] & 1)
        axes["header"] = bool(row["sites"] & 2)
    if tag >= 556:
        axes["packet_gate"] = True
        axes["or"] = axes["header"] = True
    if tag == 556:
        layout = plan["layouts"][j]
        for kind, n in layout.items():
            axes[kind + "_depth"] = bool(int(n) & 2)
            axes[kind + "_row"] = bool(int(n) & 1)
    if tag == 559:
        linked, mask = plan["variants"][j]
        axes["single_header"] = linked
        axes["single_depth"] = mask != 15
        bits(mask)
    if tag == 562:
        row = plan["variants"][j]
        bits(1 << row["row"])
        axes["single_depth"] = axes["static_packet"] = True
        axes["packet_or"] = row["operator"] == "|"
    if tag >= 576:
        axes["paired_gate"] = True
        axes["single_depth"] = axes["static_packet"] = True
        bits(1)
        v = plan["variants"][j]
        if tag == 576 and v is not None:
            axes["wide"] = v["unit"] / 4
            axes["lane"] = v["lane"]
            axes["unsigned"] = v["unsigned"]
        if tag == 579:
            axes["wide"] = 0.25
            axes["unsigned"] = v == "4"
            axes["start"] = True
        if tag == 582:
            axes["wide"] = 0.25
            axes["unsigned"] = v[0] == "1"
            axes["start"] = axes["stage"] = True
            axes["late"] = bool(v[1])
    need(set(axes) <= set(COLUMNS), "invalid factor")
    return (1, *(float(axes.get(k, 0)) for k in COLUMNS))


def proposal(unit, index):
    root = unit.source
    v = features(unit.tag, unit.position, root["plan"])
    if index is None:
        return Proposal(root["compiler"], sha(encode(v)), v)
    key = archive.ARMS[index]
    choice = (
        int(key.startswith("y")),
        *(int(bool(int(key[-1], 16) & (1 << i))) for i in range(4)),
        *(int(i == index) for i in range(8)),
    )
    return Proposal(root["actions"][index], sha(encode(key)), v + choice)


def response(tag, row):
    """Continuous signed margins, plus independent scheduling diagnostics."""
    m = row["metrics"]
    single, pair, register, sl, pl = (695, 705, 0, 24, 20)
    residual = 0
    if tag >= 556:
        single, pair, register, sl = (679, 680, -2, 25)
        left = 679 - m["single_sites"]
        right = 680 - m["pair_sites"]
        residual = max(left - 5, min(left, right) - 4)
    if tag >= 576:
        single, pair = 673, 677
    veto = row["label"]["veto"]
    return (
        (single - m["single_sites"]) / 64,
        (pair - m["pair_sites"]) / 64,
        (register - m["pressure"]) / 16,
        (m["single_lead"] - sl) / 64,
        (m["pair_lead"] - pl) / 64,
        -int("opcode" in veto),
        -int(bool({"late_pair", "late_single"}.intersection(veto))),
        residual / 64,
        m["single_use"] / 128,
        m["pair_use"] / 128,
        m["single_before"] / 16,
        m["pair_before"] / 16,
        m["single_independent"] / 64,
        m["pair_independent"] / 64,
    )


@dataclass(frozen=True)
class Panel:
    name: str
    mode: str
    fixed_ns: int
    results: tuple[Result, ...]

    def __post_init__(self):
        need(
            type(self.fixed_ns) is int
            and 0 <= self.fixed_ns <= COMMON[self.mode]
            and (self.fixed_ns > 0) == (self.mode == "inspect")
            and 2 <= len(self.results) <= 10
            and all(
                r.domain == schema(self.mode) and r.elapsed_ns <= CAP[self.mode]
                for r in self.results
            )
            and len({r.image for r in self.results})
            == len({r.proposal.source for r in self.results})
            == len(self.results),
            "unknown candidate scope",
        )

    def design(self):
        return [self.name, self.mode, [r.proposal.wire() for r in self.results]]

    def measurements(self):
        return [self.name, self.fixed_ns, [r.wire() for r in self.results]]


def labelled(unit):
    entries = []
    for i, (row, passed, charge) in enumerate(
        zip(unit.rows, unit.passed, unit.checks, strict=True)
    ):
        margins = response(unit.tag, row)
        need((min(margins) >= 0) == passed, "criterion mismatch")
        benefit = min(row["label"]["sites"]) if passed else 0
        entries.append(
            Result(
                proposal(unit, i),
                schema("inspect"),
                row["image"],
                margins,
                benefit / VALUE,
                passed,
                charge,
            )
        )
    best = max(entries, key=lambda r: (r.utility, min(r.margins), sum(r.margins)))
    whole = Result(
        proposal(unit, None),
        schema("build"),
        sha(encode([v.image for v in entries])),
        best.margins,
        best.utility,
        best.passed,
        unit.compiled_ns + sum(unit.checks),
    )
    return Panel(
        f"{unit.tag}/{unit.position}", "inspect", unit.compiled_ns, tuple(entries)
    ), whole


def panels(units):
    product = {}
    for tag in archive.STUDIES:
        entries = tuple(labelled(u) for u in units if u.tag == tag)
        inspect, whole = zip(*entries, strict=True)
        product[tag] = {
            "inspect": inspect,
            "build": (Panel(str(tag), "build", 0, whole),),
        }
    return product
