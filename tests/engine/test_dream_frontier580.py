"""The removed displacement must only move across the selected call edge."""

import pytest

from lab.portable_gpu import dream_frontier580_cuda as src


def test_two_stages_and_immutable_neighbours():
    text = "y+(origin577*36+1*(d)) origin577 origin577\n" + "".join(
        f"const int kb0=index459+{i};\n{src.CALL}\n" for i in range(2)
    )

    def run(body, n):
        return src.lower(body.encode(), {"full": src.sha(body.encode())}, n).decode()

    for n in range(2):
        new = run(text, n)
        calls = [line for line in new.splitlines() if line.startswith("im480_issue")]
        assert calls[n] == src.CALL and calls[1 - n] == src.OTHER
        assert new.replace(src.OTHER, src.CALL) == text
        for bad in (
            text.replace("index459+1", "index459+0"),
            text + src.CALL,
            text.replace("36+1", "37+1"),
            text.replace(src.CALL, src.OTHER, 1),
        ):
            with pytest.raises(ValueError):
                run(bad, n)
    for n in (False, 2, -1, "1"):
        with pytest.raises(ValueError):
            run(text, n)


def test_second_header_deficit_not_hidden_by_first():
    steps = [{"header": 100, "wait": 125}, {"header": 180, "wait": 178}]
    row = {"schedule": {"pair": {"steps": steps, "lead": -2}}}
    assert src.leads(row) == [25, -2]
    row["schedule"]["pair"]["lead"] = 25
    with pytest.raises(ValueError):
        src.leads(row)
    steps.pop()
    with pytest.raises(ValueError):
        src.leads(row)
