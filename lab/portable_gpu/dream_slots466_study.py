"""Replay all V459 hypotheses against their exact J8 parents. No timing inference."""

from collections import Counter

from ironmule import tile_contrast as terms
from ironmule._experience_store import encode, sha

from . import dream_slots465_audit as review
from .dream_match import need

gen = review.gen
get = review.get
same = review.same
trade = terms.tile_tradeoff
PROTOCOL = "5db41741f7333ecd33ac32924f9fc2335dc433b297f606b39c51dac10c89ade9"


def observation(raw, controls, numeric, arm, k, info):
    path = gen.base.path(k)
    scope = controls["proof"]
    cycle = scope["windows"]
    usage = scope["traffic"]
    extra = scope["extra_words"]
    actual = numeric["main"]
    pressure = sum(usage["extra_rounds"])
    issue = sum(usage["wave_counts"])
    timings = [(x["matrix"], x["fmas"]) for x in cycle]
    header = sum(x["header_minus_wait"] > 0 for x in cycle)
    fences = actual["fences"]
    blocks = actual["blocks"]
    sent = numeric["issued_before_read"]
    received = numeric["committed_before_read"]
    lost = sent - received
    vetoed = arm in review.numerical.veto.BLOCKED
    need(
        blocks == 768
        and actual["waits"] == 8 * blocks
        and fences % blocks == 0
        and sent == 7 * int(path.prefetched)
        and received == (3 if vetoed else sent)
        and numeric["overlap_veto"] is vetoed
        and numeric["diagnostic_only"] is vetoed
        and numeric["strict"] is (not extra and not vetoed)
        and numeric["ptx_leads"] == sent * blocks
        and actual["leads"] == received * blocks
        and numeric["missing_commit_count"] == blocks * lost
        and actual["payload_words"] == (8 * 12288 + extra) * blocks,
        "changed work",
    )
    unresolved = ["overlap-order"] if vetoed else []
    if extra:
        unresolved.append("payload_words")
    entry = review.study.proof.unpack(raw["entry-" + arm + ".z"])
    listing = review.study.proof.text(raw["sass-" + arm + ".z"], 512 << 10)
    body = review.study.proof.listing.parse(listing, info, arm)
    ops = Counter(o.split(".")[0] for _, o, _ in body)
    if ops["LDL"] or ops["STL"] or b".local" in entry:
        unresolved.append("local_access")
    if ops["RED"] or ops["ATOM"] or ops["TRAP"]:
        unresolved.append("side_effect")
    sites = numeric["warp_sites"]
    need(
        len(sites) == 5
        and numeric["sites"] == len(body)
        and info["code"] == controls["section"],
        "mismatched populations",
    )
    mode = get(raw, "attest448")["images"][k]["state"]
    row = trade.Arm(
        arm,
        8,
        mode,
        info["code"],
        info["registers"],
        path.allocation,
        issue,
        pressure,
        8,
        fences // blocks,
        sent,
        header,
        sum(sites[:4]),
        sites[-1],
        tuple(unresolved),
    )
    return terms.Schedule(
        row, len(body), extra, tuple(timings), path.local.dynamic, lost
    )


def parent(raw, k, old):
    records = get(raw, "attest448")
    prior = records["images"][k]
    row = gen.advice._record(k, prior)
    bank = old["traffic"]
    need(
        len(set(bank["wave_counts"])) == len(set(bank["extra_rounds"])) == 1
        and row.shared_issues == bank["wave_counts"][0]
        and row.pressure == bank["extra_rounds"][0],
        "wrong parent traffic",
    )
    measures = prior["measurements"]
    complete = trade.Arm(
        k,
        row.width,
        row.mode,
        row.physical,
        row.regs,
        row.allocated,
        row.shared_issues * 8,
        row.pressure * 8,
        row.waits,
        row.fences,
        row.opportunities,
        row.header_late,
        row.main_sites,
        row.stress_sites,
        row.veto,
    )
    windows = tuple((x["matrix"], x["fmas"]) for x in old["windows"])
    return terms.Schedule(
        complete, measures["sites"], old["extra_words"], windows, measures["live_bytes"]
    )


def pairs(table):
    def examine(left, right):
        return terms.contrast(table[left], table[right])

    out = []
    for layout in ("p", "x"):
        base = "j8" + layout
        for mode in ("", "p", "x", "s"):
            for i, j in (("2", "3"), ("3", "4"), ("2", "4"), ("0", "4")):
                a = mode + base + i
                b = mode + base + j
                if a in table and b in table:
                    out.append(examine(a, b))
        for phase in ("2", "4"):
            key = base + phase
            for other in ("s", "x"):
                out.append(examine("p" + key, other + key))
            out.append(examine("x" + key, "s" + key))
    for k in table:
        if k[-2] == "p":
            out.append(examine(k, k[:-2] + "x" + k[-1]))
    need(len({(v["from"], v["to"]) for v in out}) == len(out) == 44, "lost contrast")
    return out


def evaluate(rows):
    results = {}
    residuals = {}
    errors = {}
    for arm in gen.ARMS:
        base = gen.ancestor(arm)
        direct = base[:-1] + "0"
        value = terms.compare(rows[base], rows[arm], rows[direct])
        d = value["delta"]
        before = rows[base]
        current = rows[arm]
        tests = {
            "fewer_main": d["main"] < 0,
            "fewer_stress": d["stress"] < 0,
            "footprint": d["sites"] > 0
            if arm.startswith("p")
            else current.sites < 2 * before.sites,
            "no_new_spills": "local_access" not in current.record.veto,
            "no_residency_loss": d["ceiling"] >= 0,
            "no_additional_loads": d["words"] <= 0 and d["waves_per_cta"] <= 0,
            "no_bank_penalty": d["bank_rounds_per_cta"] <= 0,
            "retained_windows": value["retained_windows"],
        }
        if base.endswith("2"):
            tests["retained_extra_loads"] = current.extra_words == 4096
        if arm[0] == "p" and not base.endswith("0"):
            neutral = terms.difference(rows[direct].totals, rows["p" + direct].totals)
            penalty = terms.difference(neutral, d)
            residuals[arm] = penalty
            tests["additional_main"] = penalty["main"] < 0
            tests["additional_stress"] = penalty["stress"] < 0
        if arm[0] == "s":
            tests["distinct_updates"] = (
                current.record.physical != rows["x" + base].record.physical
            )
        results[arm] = value | {"prediction_checks": tests}
        errors[arm] = [name for name, met in tests.items() if not met]
    return results, residuals, errors


def analyze(raw, certified):
    need(sha(raw["protocol466.md"]) == PROTOCOL, "unknown contrast protocol")
    gen.policy(raw)
    checked = get(raw, "result464")["programs"]
    table = {k: parent(raw, k, certified["parent"][k]["proof"]) for k in gen.ANCESTORS}
    for arm in gen.ARMS:
        table[arm] = observation(
            raw,
            certified["treatments"][arm],
            checked[arm],
            arm,
            gen.ancestor(arm),
            get(raw, "asm-" + arm)["image"],
        )
    need(len(table) == 24, "missing control")
    comparisons, offsets, failures = evaluate(table)
    coverage = terms.frontier(tuple(table.values()))
    for k in review.numerical.veto.BLOCKED:
        need(
            "overlap-order" in coverage["vetoed"][k]
            and "overlap-order" in comparisons[k]["vetoes"]
            and k not in coverage["frontier"]
            and not comparisons[k]["fewer_instructions_and_checks_passed"],
            "diagnostic promoted",
        )
    first = []
    valid = []
    for arm, row in comparisons.items():
        if row["fewer_instructions_and_checks_passed"]:
            valid.append(arm)
            if row["direct"]["lower_both"]:
                first.append(arm)
    return {
        "schema": "matched_slot_counts/v1",
        "scope": "J8 SM86 instruction simulation",
        "registered": list(gen.ARMS),
        "controls": list(gen.ANCESTORS),
        "inputs": sha(encode(certified)),
        "protocol": PROTOCOL,
        "totals": {k: x.totals for k, x in table.items()},
        "vs_parent": comparisons,
        "interaction": offsets,
        "paired": pairs(table),
        "predictions": sum(len(r["prediction_checks"]) for r in comparisons.values()),
        "missed": sum(map(len, failures.values())),
        "which": failures,
        "count_advances": valid,
        "also_lower_than_direct": first,
        "geometry": coverage,
        "gpu": False,
        "adopt": False,
        "g2": False,
        "physical_overlap_ns": None,
        "ttft": None,
        "tokens_per_second": None,
        "training_labels": 0,
        "device_access": False,
        "pause": True,
    }
