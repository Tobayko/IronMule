"""Precommitted research admission. No installation or service flag."""

from ironmule._experience_store import encode, sha

from . import dream_dense_correction as screen
from .dream_match import need

PLAN = "0c0432e5b767294dbf58a1b09c64db05c50c6eac6a20b603259f53810a11382b"


def rank(traces):
    need(sorted(traces) == list("12345678"), "missing program")
    reports = {}
    order = []
    for arm, record in sorted(traces.items()):
        pooled = record["overall"]
        cases = record["cases"]
        need(
            len(cases) == 6
            and pooled["n"] == 48
            and all(
                item["n"] == 8
                and 0 <= item["passed"] <= 8
                and (item["passed"] == 8) == (item["saved"]["minimum"] > 0)
                and item["saved"]["minimum"] <= item["saved"]["median"] < 1
                for item in cases
            )
            and pooled["passed"] == sum(item["passed"] for item in cases),
            "bad trial coverage",
        )
        robust = [
            i
            for i, item in enumerate(cases)
            if item["passed"] == 8 and item["saved"]["median"] >= 0.04
        ]
        floor = min(item["saved"]["median"] for item in cases)
        proceed = 0 in robust or len(robust) >= 2
        reports[arm] = {
            "reliable_inputs": robust,
            "minimum_median": floor,
            "prospective": proceed,
        }
        if proceed:
            order.append(
                (
                    pooled["passed"] == 48,
                    len(robust),
                    floor,
                    pooled["saved"]["median"],
                    -int(arm),
                )
            )
    return -max(order)[-1] if order else None, reports


def decision(raw, verified):
    stamp = screen.load(raw, "decision343")
    need(
        sha(raw["decision343.json"]) == PLAN
        and stamp["source"] == sha(raw["pre343.md"])
        and stamp["reader"] == sha(raw["gate342.py"])
        and stamp["analysis"]
        == sha((screen.prior.ROOT / "dream_dense_correction.py").read_bytes())
        and screen.load(raw, "plan342")["stamp"]
        < stamp["stamp"]
        < screen.load(raw, "qualified342")["stamp"]
        and verified["protocol"] == screen.PLAN
        and not verified["g2"]
        and not verified["adopt"],
        "unbound triage",
    )
    selected, report = rank(verified["traces"])
    return {
        "precommit": PLAN,
        "score": sha(encode(verified)),
        "program": selected,
        "report": report,
        "next": "unseen_engine_inputs" if selected else "change_arithmetic",
        "automatic_adoption": False,
        "service_result": None,
        "gpu_transfer": None,
        "usd": 0,
    }
