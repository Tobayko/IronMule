"""H2 (ironmule/harnessing.py): Harness²'s Propose-Probe-Compose loop and experience library on IronMule's execution
harness, against a scripted executor (no GPU)."""
import json
import os
import sys

import pytest

from ironmule import harnessing as h2

SPACE = (h2.Knob("A", (h2.UNSET, "1")), h2.Knob("B", (h2.UNSET, "1"), numeric=True),
         h2.Knob("C", (h2.UNSET, "1")), h2.Knob("D", (h2.UNSET, "1"), requires=(("E", "1"),)))
DOMAIN = {"device": "cuda:L40S:sm89", "workload": "burst32"}
BINDING = {"machine": "m", "model": "q", "engine": 5, "key": "bind"}


class Scripted:
    """tok/s = 100 x the product of each set knob's factor; B changes the tokens; `late` knobs delay the first token."""

    def __init__(self, factors, *, gate=True, late=(), drift=None):
        self.factors, self.gate, self.late, self.drift = factors, gate, set(late), drift
        self.runs, self.gates = [], []

    def run(self, harness):
        self.runs.append(dict(harness))
        rate = 100.0
        for knob, factor in self.factors.items():
            if harness.get(knob) == "1":
                rate *= factor
        if self.drift is not None:
            rate = self.drift(len(self.runs), harness, rate)
        ttft = 50.0 * (1.2 if self.late & set(harness) else 1.0)
        return h2.Outcome(rate, ttft, "changed" if harness.get("B") == "1" else "same")

    def quality(self, harness):
        self.gates.append(dict(harness))
        return self.gate


def loop(tmp_path, executor, **kw):
    return h2.Harnessing(executor, h2.Library(tmp_path / "library.json"), space=SPACE, **kw)


def test_parallel_probes_composes_gates_and_adopts_the_confirmed_composition(tmp_path):
    ex = Scripted({"A": 1.10, "B": 1.20, "C": 0.90, "D": 1.0})
    run = loop(tmp_path, ex).run({}, DOMAIN, BINDING, k=2)
    verdicts = {tuple(r["edits"]): r["verdict"] for r in run.verdicts}
    assert verdicts[("A=1",)] == "helped" and verdicts[("B=1",)] == "helped"
    assert verdicts[("C=1",)] == "hurt" and verdicts[("D=1",)] == "no effect"
    assert verdicts[("B=1", "A=1")] == "helped"  # the composition, best gain first
    assert run.adopted == {"A": "1", "B": "1"} and run.gain == pytest.approx(0.32)
    # B changes the answers: its harnesses were gated, A alone (same tokens, no numeric knob) was not
    assert all(g.get("B") == "1" for g in ex.gates) and len(ex.gates) == 2
    entry = h2.Library(tmp_path / "library.json").load()["entries"][-1]
    assert entry["adopted"] == {"A": "1", "B": "1"} and entry["lesson"]["lesson"] == "adopt A=1, B=1"
    assert {v["edit"]: v["verdict"] for v in entry["verdicts"]} == {
        "A=1": "helped", "B=1": "helped", "C=1": "hurt", "D=1": "no effect"}
    assert h2.Library(tmp_path / "library.json").adopted(BINDING, "burst32") == {"A": "1", "B": "1"}
    assert h2.Library(tmp_path / "library.json").adopted(BINDING, "chat8") is None


def test_an_edit_sets_what_its_knob_requires():
    assert h2.apply({}, h2.Edit("D", "1", "DOM"), SPACE) == {"D": "1", "E": "1"}
    assert h2.apply({"D": "1", "E": "1"}, h2.Edit("D", h2.UNSET, "DOM"), SPACE) == {"E": "1"}


def test_a_failed_quality_gate_blocks_the_edit_on_this_machine_and_no_gate_never_adopts(tmp_path):
    ex = Scripted({"B": 1.5}, gate=False)
    run = loop(tmp_path, ex).run({}, DOMAIN, BINDING, k=2)
    assert run.adopted is None and {tuple(r["edits"]): r["verdict"] for r in run.verdicts}[("B=1",)] == "failed"
    library = h2.Library(tmp_path / "library.json").load()
    assert library["gates"] == {f"bind|{h2.digest({'B': '1'})}": False}
    assert "B=1" not in [e.key for e in h2.propose({}, SPACE, library, DOMAIN, BINDING, 2)]
    other = {**BINDING, "key": "other", "machine": "n"}  # another machine qualifies it on itself
    assert "B=1" in [e.key for e in h2.propose({}, SPACE, library, DOMAIN, other, 2)]

    ungated = Scripted({"B": 1.5}, gate=None)
    run = loop(tmp_path / "u", ungated).run({}, DOMAIN, BINDING, k=2)
    assert run.adopted is None and {tuple(r["edits"]): r["verdict"] for r in run.verdicts}[("B=1",)] == "ungated"
    assert "B=1" in [e.key for e in h2.propose({}, SPACE, h2.Library(tmp_path / "u" / "library.json").load(),
                                                DOMAIN, BINDING, 2)]


def test_proposals_follow_the_library_domain_first_then_invariant_then_explore():
    def entry(device, workload, rows, binding=None):
        return {"domain": {"device": device, "workload": workload}, "binding": binding or {"key": "x"},
                "verdicts": [{"edit": e, "verdict": v, "gain": g} for e, v, g in rows]}

    library = {"entries": [
        entry("cuda:T4:sm75", "burst32", [("C=1", "helped", 0.05)]),          # this workload, another card
        entry("cuda:A100:sm80", "chat8", [("A=1", "helped", 0.10)]),
        entry("cpu", "single", [("A=1", "helped", 0.08)]),                     # A: two other workloads
    ], "gates": {}}
    got = h2.propose({}, SPACE, library, DOMAIN, BINDING, 1)
    assert [(e.key, e.dim) for e in got] == [("A=1", "INV"), ("C=1", "DOM")]
    got = h2.propose({}, SPACE, library, DOMAIN, BINDING, 2)
    assert [(e.key, e.dim) for e in got] == [("A=1", "INV"), ("C=1", "DOM"), ("B=1", "EXPLORE"), ("D=1", "EXPLORE")]
    hurt = {**library, "entries": library["entries"] + [entry("cuda:L40S:sm89", "burst32", [("C=1", "hurt", -0.1)],
                                                               BINDING)] * 2}
    assert "C=1" not in [e.key for e in h2.propose({}, SPACE, hurt, DOMAIN, BINDING, 2)]


def test_a_gain_that_does_not_repeat_or_a_later_first_token_is_not_adopted(tmp_path):
    # the confirmation pair (runs 6 and 7 of: base, base2, A, B, C, D, confirm.base, confirm.winner) loses the gain
    fading = Scripted({"A": 1.10}, drift=lambda n, harness, rate: 100.0 if n >= 7 else rate)
    run = loop(tmp_path / "f", fading).run({}, DOMAIN, BINDING, k=2)
    assert run.adopted is None and "did not repeat" in run.reason
    late = Scripted({"A": 1.10}, late=("A",))
    run = loop(tmp_path / "l", late).run({}, DOMAIN, BINDING, k=2)
    assert run.adopted is None and {tuple(r["edits"]): r["verdict"] for r in run.verdicts}[("A=1",)] == "late"


def test_noisy_base_runs_raise_the_bar(tmp_path):
    noisy = Scripted({"A": 1.10}, drift=lambda n, harness, rate: 88.0 if n == 2 else rate)  # base 100 then 88
    run = loop(tmp_path, noisy).run({}, DOMAIN, BINDING, k=2)
    # mean 94, spread 12.8 %: A's 110 is +17 % and helps, by more than the spread
    assert {tuple(r["edits"]): r["verdict"] for r in run.verdicts}[("A=1",)] == "helped"
    calm = Scripted({"A": 1.05}, drift=lambda n, harness, rate: 88.0 if n == 2 else rate)
    run = loop(tmp_path / "c", calm).run({}, DOMAIN, BINDING, k=2)
    assert {tuple(r["edits"]): r["verdict"] for r in run.verdicts}[("A=1",)] == "no effect"  # +11.7 % < 12.8 %


def test_sequential_rounds_edit_the_previous_rounds_best(tmp_path):
    ex = Scripted({"A": 1.10, "B": 1.0, "C": 1.10, "D": 1.0})
    run = loop(tmp_path, ex).run({}, DOMAIN, BINDING, k=2, mode="sequential")
    rows = {tuple(r["edits"]): r for r in run.verdicts}
    assert rows[("A=1",)]["verdict"] == "helped" and rows[("A=1",)]["harness"] == {"A": "1"}
    # round 2 edits {A: 1}: C's gain is judged against A's 110, not the base's 100
    assert rows[("C=1",)]["harness"] == {"A": "1", "C": "1"} and rows[("C=1",)]["gain"] == pytest.approx(0.10)
    assert run.adopted == {"A": "1", "C": "1"}


def test_the_probe_budget_and_a_dead_probe_are_recorded_not_raised(tmp_path):
    class Dying(Scripted):
        def run(self, harness):
            if harness.get("A") == "1":
                raise RuntimeError("CUDA out of memory")
            return super().run(harness)

    run = loop(tmp_path, Dying({"C": 1.2}), max_probes=4).run({}, DOMAIN, BINDING, k=2)
    assert run.executions == 4 and run.adopted is None
    assert {tuple(r["edits"]): r["verdict"] for r in run.verdicts}[("A=1",)] == "failed"
    assert json.loads((tmp_path / "library.json").read_text())["entries"][0]["executions"] == 4


def test_command_executor_passes_the_harness_and_unsets_the_rest(tmp_path, monkeypatch):
    script = tmp_path / "probe.py"
    script.write_text(
        "import json, os\n"
        "print(json.dumps({'load_s': 1}))\n"
        "for w in (8, 32):\n"
        "    rate = 100 * (1.5 if os.environ.get('A') == '1' else 1) * (2 if 'B' in os.environ else 1)\n"
        "    print(json.dumps({'width': w, 'tok_s': rate, 'ttft_p50_ms': 10 * w, 'digest': str(w)}))\n")
    gate = tmp_path / "gate.py"
    gate.write_text("import json, os\nprint(json.dumps({'passes': os.environ.get('A') == '1'}))\n")
    monkeypatch.setenv("B", "1")  # exported by the caller, but B is a knob the harness leaves unset
    ex = h2.CommandExecutor(f"{sys.executable} {script}", f"{sys.executable} {gate}", space=SPACE)
    out = ex.run({"A": "1"})
    assert out.ok and out.tok_s == 150 and out.ttft_ms == 200 and out.digest is not None
    assert ex.quality({"A": "1"}) is True and ex.quality({}) is False
    assert h2.CommandExecutor(f"{sys.executable} -c 'raise SystemExit(3)'", space=SPACE).run({}).error.startswith(
        "exit 3")
    assert h2.CommandExecutor(f"{sys.executable} {script}", space=SPACE).quality({}) is None


def test_serve_with_the_agent_applies_the_adopted_harness_and_the_callers_settings_win(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ironmule_product import cli

    monkeypatch.setattr(h2, "domain_and_binding", lambda gguf, workload: ({"device": "d", "workload": workload},
                                                                        dict(BINDING)))
    store = SimpleNamespace(root=tmp_path)
    args = SimpleNamespace(gguf=str(tmp_path / "model.gguf"))
    assert cli._agent_harness(args, store) is None  # no library yet
    loop(tmp_path / "harnessing", Scripted({"A": 1.10, "C": 1.10})).run({}, {"device": "d", "workload": "serve"},
                                                                        BINDING, k=2)
    for key in ("A", "C", "IRONMULE_HARNESS_WORKLOAD"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("C", "0")  # the caller's own setting
    assert cli._agent_harness(args, store) == {"A": "1"}
    assert os.environ["A"] == "1" and os.environ["C"] == "0"
    monkeypatch.setenv("IRONMULE_HARNESS_WORKLOAD", "longdoc")
    assert cli._agent_harness(args, store) is None
    assert "IRONMULE_A8" in h2.knob_names() and "IRONMULE_W4_INPLACE" in h2.knob_names()


def test_a_later_run_that_adopts_nothing_does_not_withdraw_the_adopted_harness(tmp_path):
    loop(tmp_path, Scripted({"A": 1.10})).run({}, DOMAIN, BINDING, k=2)
    library = h2.Library(tmp_path / "library.json")
    assert library.adopted(BINDING, "burst32") == {"A": "1"}
    run = loop(tmp_path, Scripted({"A": 1.10})).run({"A": "1"}, DOMAIN, BINDING, k=2)  # nothing better on top
    assert run.adopted is None and library.adopted(BINDING, "burst32") == {"A": "1"}
