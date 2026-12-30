"""Cold pair versus two singletons, including native-valid protocol drift."""

import pytest

from ironmule._experience_store import encode, sha
from lab.portable_gpu.dream_prompt_proof import validate


def _receipt(
    width=55, joined=True, *, prefix=("AB", "CD", "EF"), tail=None, duplicate=False
):
    keys = "ABCDEFGH"
    ids = {k: [i + 1] * (26 if i < 6 else width) for i, k in enumerate(keys)}
    if duplicate:
        ids["C"] = ids["B"].copy()
    jobs = {
        k: {
            "batch": 0,
            "slot": i,
            "admit": 0,
            "ticks": [],
            "tokens": [11 + i, 12, 13, 14, 15, 0],
            "reason": "eos",
        }
        for i, k in enumerate(keys)
    }
    cold = list(prefix) + (tail if tail else ["GH"] if joined else ["G", "H"])
    calls = []
    for i, group in enumerate(cold + [keys] * 5, 1):
        begin = 100 * i
        rows, picks = [], []
        for j, k in enumerate(group):
            job = jobs[k]
            s, t = job["slot"], len(job["ticks"])
            if not t:
                rows.extend(
                    [v, pos, s, pos == len(ids[k]) - 1] for pos, v in enumerate(ids[k])
                )
            else:
                rows.append([job["tokens"][t - 1], len(ids[k]) + t - 1, s, True])
            tick = begin + 20 + 3 * j
            job["ticks"].append(tick)
            job.setdefault("first", tick - 1)
            job["finished"] = tick + 1
            picks.append(job["tokens"][t])
        calls.append([0, begin, begin + 10, sha(encode(rows)), list(group), picks])
    counts = (
        {"calls": 4, "prompts": 8, "rows": 156 + 2 * width}
        if joined
        else {"calls": 3, "prompts": 6, "rows": 156}
    )
    return (
        {
            "calls": calls,
            "elapsed": 1100,
            "jobs": dict(reversed(jobs.items())),
            "counts": counts,
        },
        ids,
        joined,
    )


@pytest.mark.parametrize("width", [26, 55])
@pytest.mark.parametrize("joined", [True, False])
def test_exact_cold_schedule_and_native_clocks(width, joined):
    assert validate(*_receipt(width, joined)) == {
        "calls": 9 if joined else 10,
        "prefill_pairs": 4 if joined else 3,
        "shared_calls": 9 if joined else 8,
        "shared_decode": 5,
        "native_ns": 90 if joined else 100,
        "prefill_ns": 40 if joined else 50,
        "decode_ns": 50,
        "mixed_ns": 0,
    }


@pytest.mark.parametrize(
    "options,why",
    [
        ({"prefix": ("CD", "AB", "EF")}, "call order"),
        ({"prefix": ("AC", "BD", "EF")}, "call order"),
        ({"joined": False, "tail": ["H", "G"]}, "call order"),
        ({"duplicate": True}, "duplicate input"),
        ({"width": 54}, "widths"),
    ],
)
def test_self_consistent_trace_can_be_the_wrong_experiment(options, why):
    with pytest.raises(ValueError, match=why):
        validate(*_receipt(**options))


@pytest.mark.parametrize(
    "change",
    [
        lambda w, i: w["counts"].update(prompts=6),
        lambda w, i: w["counts"].update(calls=4.0),
        lambda w, i: w["counts"].update(rows=208),
        lambda w, i: w["counts"].update(extra=0),
        lambda w, i: w["jobs"]["B"].update(slot=0),
        lambda w, i: w["jobs"]["C"].update(admit=1),
        lambda w, i: w["jobs"]["A"].update(batch=1),
        lambda w, i: w["jobs"]["F"].update(reason="length"),
        lambda w, i: w["jobs"]["D"]["tokens"].pop(),
        lambda w, i: w["jobs"].pop("H"),
        lambda w, i: w["jobs"]["A"].update(first=109),
        lambda w, i: w["jobs"]["A"].update(finished=950),
        lambda w, i: w["calls"][1].__setitem__(1, 121),
        lambda w, i: w["calls"][-1][5].__setitem__(7, False),
        lambda w, i: w["calls"][7][5].__setitem__(0, 99),
        lambda w, i: w["calls"][4].__setitem__(3, "0" * 64),
        lambda w, i: w["calls"].pop(),
        lambda w, i: i["G"].pop(),
        lambda w, i: i["C"].__setitem__(1, 99),
        lambda w, i: i.update(A=i.pop("A")),
    ],
)
def test_tampering_fails_closed(change):
    wave, ids, joined = _receipt()
    change(wave, ids)
    with pytest.raises(ValueError):
        validate(wave, ids, joined)


def test_no_truthy_arm_substitution_or_false_eos():
    wave, ids, _ = _receipt()
    with pytest.raises(ValueError, match="treatment"):
        validate(wave, ids, 1)
    # Both the pick and job now mark a known prior content token as EOS.
    wave["jobs"]["A"]["tokens"][-1] = 12
    wave["calls"][-1][5][0] = 12
    with pytest.raises(ValueError, match="early stop"):
        validate(wave, ids, True)
