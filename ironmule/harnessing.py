"""H2: recursive execution harnessing for the GGUF engine, after Harness² (2026-12-05, owner request).

Harness² (google-research/harness2, Apache-2.0; "Recursive Agent Harnessing for an Open World", arXiv 2610.14224)
improves the system around a model with frozen weights in two loops. A task-level loop proposes edits to the
harness, probes each edit on the same task, and composes a refined harness from the contrasts between those
executions (Propose-Probe-Compose). A harnessing-level loop keeps a persistent library of adopted harnesses and
evidence-backed lessons per domain, which steers the next task's proposals. This module applies that method to
IronMule's own harness: the execution configuration around the served GGUF (process-level knobs such as A8, PK7,
the prompt budget, CUDA graphs or speculation). The served model's weights never change. Harness²'s model-backed
editors, executors and cloud models are not used: proposals come from the library and the knob space, every probe
is a real measurement on this machine, and nothing leaves it.

- **Propose.** 2k single-knob edits of the current harness, k invariant (INV: they helped under more than one
  workload class, anywhere in the library) and k domain edits (DOM: they helped under this workload class, on this
  device class first). Free slots go to edits not yet tried here (explore). An edit that failed for this machine
  and model, or hurt twice in this domain, is not proposed again.
- **Probe.** The base harness runs twice (its spread is the noise floor), then every candidate once, through the
  caller's executor: tokens per second, first-token time and a digest of the generated tokens.
- **Compose.** The edits that helped, the best value per knob, are combined: k compositions of decreasing size,
  each probed in its turn. Sequential mode instead runs k rounds of one INV and one DOM edit and composes after
  each round.
- **Select.** The fastest probed harness is adopted only when it beat the base by more than 3 % and more than the
  base's spread, its mean first token came at most 2 % later, and a confirmation pair (base, winner) repeats both.
  A harness whose tokens differ from the base's, or that changes a numeric knob, must pass the executor's quality
  gate first (the owner's rule, 2026-11-10: answer quality, never silently). Otherwise the base stays.
- **Reflect.** Every probed edit goes into the library with its verdict (helped, no effect, hurt, failed) and its
  numbers, together with the adopted harness and a lesson (cue, lesson, evidence, confidence), bound to the device
  class, workload class, machine and model. Another machine reads the lessons only to order its proposals; it
  qualifies everything on itself (AGENTS.md).

  python -m ironmule.harnessing --gguf MODEL.gguf --base '{"IRONMULE_W4_INPLACE": "1"}' \\
      --probe-cmd 'python lab/pk1/engine_bench.py --gguf MODEL.gguf --widths 32 --repeats 1' --workload serve

With `ironmule serve --agent on --gguf MODEL.gguf` the harness adopted for this machine and model under the workload
class IRONMULE_HARNESS_WORKLOAD (default `serve`) is applied before the kernels are built and the quality gate runs;
variables the caller set win.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import shlex
import statistics
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

SCHEMA = "ironmule.harnessing.library.v1"
MARGIN = 0.03          # a gain must clear 3 % (ggml_agent's switch rule) and the base runs' own spread
TTFT_TOLERANCE = 0.02  # the mean first token may come at most 2 % later (AG8)
HURT_LIMIT = 2         # an edit that hurt this often in one domain, for this machine and model, is not proposed again
UNSET = ""             # a knob value that removes the variable from the probe's environment

Harness = dict[str, str]


@dataclass(frozen=True)
class Knob:
    """A process-level setting the probe receives through its environment."""

    name: str
    values: tuple[str, ...]
    numeric: bool = False  # changes the arithmetic: the quality gate decides whatever the tokens show
    requires: tuple[tuple[str, str], ...] = ()  # set together with any value but UNSET and "0"


# The GGUF engine's CUDA knobs on IronMule's W4R stack (docs/LAB.md, 2026-11-29 to 2026-12-05). A caller's --space
# replaces it, for instance on a CPU.
CUDA_SPACE = (
    Knob("IRONMULE_PK7", (UNSET, "1"), numeric=True),
    Knob("IRONMULE_A8", (UNSET, "1"), numeric=True, requires=(("IRONMULE_W4_INPLACE", "1"),)),
    Knob("IRONMULE_CUDA_GRAPHS_ROWS", (UNSET, "32")),
    Knob("IRONMULE_GGML_PROMPT_BUDGET", (UNSET, "2048", "4096")),
    Knob("IRONMULE_PK6", (UNSET, "1"), numeric=True),
    Knob("IRONMULE_PS1", (UNSET, "1")),
)


@dataclass(frozen=True)
class Edit:
    knob: str
    value: str
    dim: str  # INV, DOM or EXPLORE

    @property
    def key(self) -> str:
        return f"{self.knob}={self.value}"


@dataclass
class Outcome:
    tok_s: float | None = None
    ttft_ms: float | None = None
    digest: str | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return (self.error is None and _positive(self.tok_s)
                and (self.ttft_ms is None or _positive(self.ttft_ms)))


class Executor(Protocol):
    def run(self, harness: Harness) -> Outcome:
        """One probe of `harness` on this machine's workload."""

    def quality(self, harness: Harness) -> bool | None:
        """The quality gate for `harness`: True passed, False failed, None no gate available."""


def _positive(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def canonical(harness: Mapping[str, str]) -> Harness:
    return {k: harness[k] for k in sorted(harness) if harness[k] != UNSET}


def digest(harness: Mapping[str, str]) -> str:
    return hashlib.sha256(json.dumps(canonical(harness), sort_keys=True).encode()).hexdigest()[:16]


def apply(harness: Mapping[str, str], edit: Edit, space: Sequence[Knob]) -> Harness:
    out = dict(harness)
    out[edit.knob] = edit.value
    knob = next((k for k in space if k.name == edit.knob), None)
    if knob is not None and edit.value not in (UNSET, "0"):
        out.update(dict(knob.requires))
    return canonical(out)


def numeric_change(base: Mapping[str, str], harness: Mapping[str, str], space: Sequence[Knob]) -> bool:
    b, h = canonical(base), canonical(harness)
    return any(k.numeric and b.get(k.name, UNSET) != h.get(k.name, UNSET) for k in space)


# ---------------------------------------------------------------- the library (harnessing-level recursion)

class Library:
    """Adopted harnesses and per-edit verdicts, per device class and workload class, in one JSON file."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def load(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {"schema": SCHEMA, "entries": [], "gates": {}}
        if not isinstance(data, dict) or data.get("schema") != SCHEMA or not isinstance(data.get("entries"), list):
            return {"schema": SCHEMA, "entries": [], "gates": {}}
        data.setdefault("gates", {})
        return data

    def add(self, entry: dict[str, Any], gates: Mapping[str, bool]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_name(f".{self.path.name}.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = self.load()
            data["entries"].append(entry)
            data["gates"].update(gates)
            tmp = self.path.with_name(f".{self.path.name}.tmp")
            tmp.write_text(json.dumps(data, indent=1, sort_keys=True, allow_nan=False) + "\n")
            os.replace(tmp, self.path)

    def adopted(self, binding: Mapping[str, Any], workload: str) -> Harness | None:
        """The latest harness adopted for this exact machine and model under `workload`, else None. A later run that
        adopted nothing did not test against it (its base was another harness, or it found nothing better), so it
        does not withdraw it; the CLI starts from it by default."""
        for entry in reversed(self.load()["entries"]):
            if (entry.get("binding") == dict(binding) and entry.get("domain", {}).get("workload") == workload
                    and isinstance(entry.get("adopted"), dict)):
                return entry["adopted"]
        return None


def _stats(entries: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for entry in entries:
        for row in entry.get("verdicts", []):
            slot = out.setdefault(row["edit"], {"helped": 0, "tried": 0, "gains": [], "workloads": set()})
            slot["tried"] += 1
            if row.get("verdict") == "helped":
                slot["helped"] += 1
                slot["workloads"].add(entry.get("domain", {}).get("workload"))
                if isinstance(row.get("gain"), (int, float)):
                    slot["gains"].append(row["gain"])
    return out


def propose(current: Mapping[str, str], space: Sequence[Knob], library: Mapping[str, Any], domain: Mapping[str, str],
            binding: Mapping[str, Any], k: int, skip: set[str] = frozenset()) -> list[Edit]:
    """k INV and k DOM single-knob edits of `current` (explore edits where the library has too few), best first."""
    entries = library.get("entries", [])
    current = canonical(current)
    possible = [Edit(knob.name, value, "EXPLORE") for knob in space for value in knob.values
                if current.get(knob.name, UNSET) != value]
    here = [e for e in entries if e.get("binding") == dict(binding)]
    blocked = set(skip)
    hurt: dict[str, int] = {}
    for entry in here:
        same_domain = entry.get("domain") == dict(domain)
        for row in entry.get("verdicts", []):
            if row.get("verdict") == "failed":
                blocked.add(row["edit"])
            elif row.get("verdict") == "hurt" and same_domain:
                hurt[row["edit"]] = hurt.get(row["edit"], 0) + 1
    blocked |= {key for key, n in hurt.items() if n >= HURT_LIMIT}
    candidates = [e for e in possible if e.key not in blocked]

    def mean_gain(slot):
        return statistics.fmean(slot["gains"]) if slot["gains"] else 0.0

    workload = domain.get("workload")
    dom_entries = [e for e in entries if e.get("domain", {}).get("workload") == workload]
    same_device = _stats([e for e in dom_entries if e.get("domain", {}).get("device") == domain.get("device")])
    any_device = _stats(dom_entries)
    everywhere = _stats(entries)
    dom = sorted((e for e in candidates if any_device.get(e.key, {}).get("helped")),
                 key=lambda e: (-same_device.get(e.key, {}).get("helped", 0), -mean_gain(any_device[e.key]), e.key))
    inv = sorted((e for e in candidates if len(everywhere.get(e.key, {}).get("workloads", ())) >= 2),
                 key=lambda e: (-len(everywhere[e.key]["workloads"]), -mean_gain(everywhere[e.key]), e.key))
    chosen: list[Edit] = []
    used: set[str] = set()

    def take(pool, dim, n):
        for e in pool:
            if n <= 0:
                break
            if e.key not in used:
                chosen.append(Edit(e.knob, e.value, dim))
                used.add(e.key)
                n -= 1
        return n

    rest_inv = take(inv, "INV", k)
    rest_dom = take(dom, "DOM", k)
    tried_here = {row["edit"] for entry in here if entry.get("domain") == dict(domain)
                  for row in entry.get("verdicts", [])}
    explore = sorted(candidates, key=lambda e: e.key in tried_here)  # untried here first, then the space's order
    take(explore, "EXPLORE", rest_inv + rest_dom)
    return chosen


# ---------------------------------------------------------------- the task-level loop

@dataclass
class Probe:
    label: str
    harness: Harness
    outcome: Outcome
    edits: tuple[str, ...] = ()
    dim: str = ""


@dataclass
class Run:
    domain: dict[str, str]
    binding: dict[str, Any]
    mode: str
    k: int
    base: Harness
    probes: list[Probe] = field(default_factory=list)
    gates: dict[str, bool] = field(default_factory=dict)
    verdicts: list[dict[str, Any]] = field(default_factory=list)
    adopted: Harness | None = None
    gain: float | None = None
    reason: str = ""
    seconds: float = 0.0

    @property
    def executions(self) -> int:
        return len(self.probes)


class Harnessing:
    def __init__(self, executor: Executor, library: Library, *, space: Sequence[Knob] = CUDA_SPACE,
                 max_probes: int = 64, log: Callable[[str], None] = lambda line: None):
        self.executor = executor
        self.library = library
        self.space = tuple(space)
        self.max_probes = max_probes
        self.log = log

    def _probe(self, run: Run, label: str, harness: Harness, edits: Sequence[str] = (), dim: str = "") -> Probe | None:
        if run.executions >= self.max_probes:
            return None
        try:
            outcome = self.executor.run(canonical(harness))
        except Exception as exc:  # noqa: BLE001 - a dead probe is recorded, never raised (Harness²'s rollouts)
            outcome = Outcome(error=f"{type(exc).__name__}: {exc}"[:300])
        probe = Probe(label, canonical(harness), outcome, tuple(edits), dim)
        run.probes.append(probe)
        self.log(json.dumps({"probe": label, "edits": list(edits), "tok_s": outcome.tok_s, "ttft_ms": outcome.ttft_ms,
                             "digest": outcome.digest, "error": outcome.error}))
        return probe

    def _gate(self, run: Run, harness: Harness, known: Mapping[str, bool]) -> bool | None:
        """The quality gate's verdict for `harness` on this machine and model, once each; None: no gate here."""
        key = f"{run.binding.get('key')}|{digest(harness)}"
        if key in run.gates:
            return run.gates[key]
        if key in known:
            run.gates[key] = bool(known[key])
            return run.gates[key]
        try:
            verdict = self.executor.quality(canonical(harness))
        except Exception:  # noqa: BLE001 - a gate that raised is a failed gate
            verdict = False
        if verdict is None:
            return None
        run.gates[key] = bool(verdict)
        self.log(json.dumps({"gate": canonical(harness), "passes": bool(verdict)}))
        return bool(verdict)

    def _base(self, run: Run) -> tuple[float, float | None, str | None, float] | None:
        a = self._probe(run, "base", run.base)
        b = self._probe(run, "base2", run.base)
        good = [p.outcome for p in (a, b) if p is not None and p.outcome.ok]
        if len(good) < 2:
            return None
        rates = [o.tok_s for o in good]
        mean = statistics.fmean(rates)
        ttfts = [o.ttft_ms for o in good if o.ttft_ms is not None]
        noise = (max(rates) - min(rates)) / mean
        return mean, (statistics.fmean(ttfts) if ttfts else None), good[0].digest, noise

    def _judge(self, run: Run, probe: Probe, ref: tuple, known: Mapping[str, bool]) -> dict[str, Any]:
        """helped, no effect, hurt, late (faster, first token later), ungated (faster, answers changed, no gate)
        or failed (no valid measurement, or the quality gate failed), against `ref`: the harness it edits."""
        rate, ttft, base_digest, noise = ref
        o = probe.outcome
        row: dict[str, Any] = {"label": probe.label, "dim": probe.dim, "edits": list(probe.edits),
                               "harness": probe.harness, "tok_s": o.tok_s, "ttft_ms": o.ttft_ms, "gain": None,
                               "ttft_ratio": None, "exact": None, "quality": None}
        if not o.ok:
            return {**row, "verdict": "failed", "why": o.error or "no valid measurement"}
        row["gain"] = round(o.tok_s / rate - 1, 4)
        row["ttft_ratio"] = round(o.ttft_ms / ttft, 4) if (ttft and o.ttft_ms) else None
        row["exact"] = o.digest is not None and o.digest == base_digest
        bar = max(MARGIN, noise)
        late = row["ttft_ratio"] is not None and row["ttft_ratio"] > 1 + TTFT_TOLERANCE
        if row["gain"] > bar and not late:
            if not row["exact"] or numeric_change(run.base, probe.harness, self.space):
                row["quality"] = self._gate(run, probe.harness, known)
                if row["quality"] is None:
                    return {**row, "verdict": "ungated", "why": "the answers change and there is no quality gate"}
                if not row["quality"]:
                    return {**row, "verdict": "failed", "why": "quality gate failed"}
            return {**row, "verdict": "helped"}
        if row["gain"] < -bar:
            return {**row, "verdict": "hurt"}
        return {**row, "verdict": "late" if late and row["gain"] > bar else "no effect"}

    @staticmethod
    def _compose(current: Harness, helped: Sequence[dict[str, Any]], space: Sequence[Knob], k: int,
                 seen: set[str]) -> list[tuple[str, Harness, tuple[str, ...]]]:
        """k compositions of decreasing size from the edits that helped: the best value per knob, best gain first."""
        best: dict[str, dict[str, Any]] = {}
        for row in sorted(helped, key=lambda r: -r["gain"]):
            if len(row["edits"]) == 1:
                best.setdefault(row["edits"][0].split("=", 1)[0], row)
        ranked = sorted(best.values(), key=lambda r: -r["gain"])
        out = []
        for size in range(len(ranked), 1, -1):
            if len(out) >= k:
                break
            harness, keys = dict(current), []
            for row in ranked[:size]:
                knob, value = row["edits"][0].split("=", 1)
                harness = apply(harness, Edit(knob, value, "AGG"), space)
                keys.append(row["edits"][0])
            if digest(harness) not in seen:
                seen.add(digest(harness))
                out.append((f"agg{len(out) + 1}", harness, tuple(keys)))
        return out

    def run(self, base: Mapping[str, str], domain: Mapping[str, str], binding: Mapping[str, Any], *, k: int = 1,
            mode: str = "parallel") -> Run:
        if mode not in ("parallel", "sequential") or k < 1:
            raise ValueError("mode is parallel or sequential, k at least 1")
        started = time.monotonic()
        run = Run(dict(domain), dict(binding), mode, k, canonical(base))
        library = self.library.load()
        measured = self._base(run)
        if measured is None:
            run.reason = "the base harness did not measure twice"
            return self._finish(run, started)
        seen = {digest(run.base)}
        current, ref = run.base, measured
        rounds = 1 if mode == "parallel" else k
        width = k if mode == "parallel" else 1
        tried: set[str] = set()
        for t in range(1, rounds + 1):
            edits = propose(current, self.space, library, domain, binding, width, skip=tried)
            round_rows = []
            for i, edit in enumerate(edits, 1):
                harness = apply(current, edit, self.space)
                tried.add(edit.key)
                if digest(harness) in seen:
                    continue
                seen.add(digest(harness))
                probe = self._probe(run, f"{edit.dim.lower()}{t}.{i}", harness, (edit.key,), edit.dim)
                if probe is None:
                    break
                row = self._judge(run, probe, ref, library["gates"])
                run.verdicts.append(row)
                round_rows.append(row)
            helped = [r for r in round_rows if r["verdict"] == "helped"]
            for label, harness, keys in self._compose(current, helped, self.space, width, seen):
                probe = self._probe(run, label if mode == "parallel" else f"c{t}", harness, keys, "AGG")
                if probe is None:
                    break
                row = self._judge(run, probe, ref, library["gates"])
                run.verdicts.append(row)
                if row["verdict"] == "helped":
                    helped.append(row)
            if mode == "sequential" and helped:  # the next round edits this round's best; exactness stays the base's
                best = max(helped, key=lambda r: r["tok_s"])
                current, ref = best["harness"], (best["tok_s"], best["ttft_ms"] or ref[1], measured[2], measured[3])
        self._select(run, measured)
        return self._finish(run, started)

    def _select(self, run: Run, measured: tuple) -> None:
        """The fastest harness that helped, adopted only when a confirmation pair (base, winner) repeats its gain."""
        winners = sorted((r for r in run.verdicts if r["verdict"] == "helped"), key=lambda r: -r["tok_s"])
        if not winners:
            run.reason = "no probed harness beat the base"
            return
        win = winners[0]
        noise = measured[3]
        again = self._probe(run, "confirm.base", run.base)
        second = self._probe(run, "confirm.winner", win["harness"])
        if again is None or second is None or not (again.outcome.ok and second.outcome.ok):
            run.reason = "the confirmation pair did not measure"
            return
        gain = second.outcome.tok_s / again.outcome.tok_s - 1
        late = (again.outcome.ttft_ms and second.outcome.ttft_ms
                and second.outcome.ttft_ms / again.outcome.ttft_ms > 1 + TTFT_TOLERANCE)
        if gain <= max(MARGIN, noise) or late:
            run.reason = f"the winner's gain did not repeat ({gain:+.1%} in the confirmation pair)"
            return
        run.adopted = win["harness"]
        run.gain = round(min(win["tok_s"] / measured[0] - 1, gain), 4)
        run.reason = f"{win['label']} ({', '.join(win['edits'])}): {win['gain']:+.1%}, confirmed {gain:+.1%}"

    def _finish(self, run: Run, started: float) -> Run:
        run.seconds = round(time.monotonic() - started, 1)
        single = [r for r in run.verdicts if len(r["edits"]) == 1]
        helped = [r for r in single if r["verdict"] == "helped"]
        if run.adopted is not None:
            lesson = f"adopt {', '.join(f'{k}={v}' for k, v in sorted(run.adopted.items()) if run.base.get(k) != v)}"
        elif helped:
            lesson = "single edits helped but no harness repeated its gain"
        else:
            lesson = "keep the base harness"
        entry = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "domain": run.domain, "binding": run.binding,
            "mode": run.mode, "k": run.k, "base": run.base, "adopted": run.adopted, "gain": run.gain,
            "reason": run.reason, "executions": run.executions, "seconds": run.seconds,
            "verdicts": [{"edit": r["edits"][0], "dim": r["dim"], "verdict": r["verdict"], "gain": r["gain"],
                          "ttft_ratio": r["ttft_ratio"], "exact": r["exact"], "quality": r["quality"]}
                         for r in single],
            "compositions": [{"edits": r["edits"], "verdict": r["verdict"], "gain": r["gain"]}
                             for r in run.verdicts if len(r["edits"]) > 1],
            "lesson": {"cue": f"{run.domain.get('workload')} on {run.domain.get('device')}", "lesson": lesson,
                       "evidence": "; ".join(f"{r['edits'][0]} {r['verdict']}"
                                             + (f" {r['gain']:+.1%}" if r["gain"] is not None else "")
                                             for r in single) or "no edit was probed",
                       "confidence": f"one probe each, base spread {self._spread(run):.1%}"},
        }
        self.library.add(entry, run.gates)
        return run

    @staticmethod
    def _spread(run: Run) -> float:
        rates = [p.outcome.tok_s for p in run.probes[:2] if p.outcome.ok]
        return (max(rates) - min(rates)) / statistics.fmean(rates) if len(rates) == 2 else float("nan")


# ---------------------------------------------------------------- probes as commands, and the CLI

class CommandExecutor:
    """A probe is a command that receives the harness in its environment and prints JSON lines; every line with a
    `tok_s` counts (mean), with `ttft_p50_ms` or `ttft_ms` as its first-token time and `digest` as its tokens
    (lab/pk1/engine_bench.py prints these). The gate command prints a JSON line with `passes`."""

    def __init__(self, probe_cmd: str, gate_cmd: str | None = None, *, space: Sequence[Knob] = CUDA_SPACE,
                 timeout: float = 3600.0):
        self.probe_cmd, self.gate_cmd, self.space, self.timeout = probe_cmd, gate_cmd, tuple(space), timeout

    def _env(self, harness: Mapping[str, str]) -> dict[str, str]:
        env = dict(os.environ)
        for knob in self.space:  # a knob the harness leaves unset is unset in the probe, whatever the caller exported
            if knob.name not in harness:
                env.pop(knob.name, None)
        env.update(harness)
        return env

    def _rows(self, cmd: str, harness: Mapping[str, str]) -> tuple[list[dict[str, Any]], str | None]:
        done = subprocess.run(cmd, shell=True, env=self._env(harness), capture_output=True, text=True,
                              timeout=self.timeout)
        rows = []
        for line in done.stdout.splitlines():
            if line.startswith("{"):
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                if isinstance(value, dict):
                    rows.append(value)
        error = f"exit {done.returncode}: {done.stderr[-300:]}" if done.returncode else None
        return rows, error

    def run(self, harness: Harness) -> Outcome:
        rows, error = self._rows(self.probe_cmd, harness)
        rows = [r for r in rows if _positive(r.get("tok_s"))]
        if error or not rows:
            return Outcome(error=error or "no tok_s line")
        ttfts = [r.get("ttft_p50_ms", r.get("ttft_ms")) for r in rows]
        digests = [str(r["digest"]) for r in rows if r.get("digest") is not None]
        return Outcome(statistics.fmean(r["tok_s"] for r in rows),
                       statistics.fmean(ttfts) if all(_positive(t) for t in ttfts) else None,
                       hashlib.sha256("|".join(digests).encode()).hexdigest()[:16] if len(digests) == len(rows)
                       else None)

    def quality(self, harness: Harness) -> bool | None:
        if not self.gate_cmd:
            return None
        rows, error = self._rows(self.gate_cmd, harness)
        verdicts = [r["passes"] for r in rows if isinstance(r.get("passes"), bool)]
        return False if error or not verdicts else verdicts[-1]


def knob_names(space: Sequence[Knob] = CUDA_SPACE) -> tuple[str, ...]:
    """Every environment variable a harness from `space` may set (its knobs and what they require)."""
    return tuple(dict.fromkeys([k.name for k in space] + [name for k in space for name, _ in k.requires]))


def library_path(root: Path | None = None) -> Path:
    """The library in IronMule's state directory (IRONMULE_HOME, else ~/.ironmule/product), as `serve` reads it."""
    if root is None:
        root = Path(os.environ.get("IRONMULE_HOME") or Path.home() / ".ironmule" / "product").expanduser()
    return Path(root) / "harnessing" / "library.json"


def domain_and_binding(gguf: str, workload: str) -> tuple[dict[str, str], dict[str, Any]]:
    """The device class and workload class (the library's domain) and the exact machine and model (its binding)."""
    from .ggml_engine import ENGINE_VERSION, file_sha256, machine_key
    from .kernel_gen import fingerprint

    fp = fingerprint()
    device = f"cuda:{fp['gpu']}:sm{fp['cc']}" if fp.get("gpu") else "cpu"
    binding = {"machine": machine_key(), "model": file_sha256(gguf), "engine": ENGINE_VERSION}
    binding["key"] = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()[:16]
    return {"device": device, "workload": workload}, binding


def load_space(path: str | None) -> tuple[Knob, ...]:
    if not path:
        return CUDA_SPACE
    rows = json.loads(Path(path).read_text())
    return tuple(Knob(r["name"], tuple(r["values"]), bool(r.get("numeric")),
                      tuple(tuple(x) for x in r.get("requires", ()))) for r in rows)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--gguf", required=True, help="the served model (binds the library's records)")
    p.add_argument("--workload", required=True, help="the workload class, e.g. burst32, chat8, single, longdoc")
    p.add_argument("--probe-cmd", required=True, help="prints JSON lines with tok_s (and ttft_p50_ms, digest)")
    p.add_argument("--gate-cmd", help="prints a JSON line with passes: the quality gate for a harness")
    p.add_argument("--base", help="the harness to improve, a JSON object of knob values; default: the one adopted "
                                  "for this machine, model and workload class, else none")
    p.add_argument("--space", help="a JSON list of knobs: name, values, numeric, requires")
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--mode", choices=("parallel", "sequential"), default="parallel")
    p.add_argument("--max-probes", type=int, default=24)
    p.add_argument("--library", type=Path, default=None, help="default: IronMule's state directory, read by serve")
    a = p.parse_args(argv)
    space = load_space(a.space)
    domain, binding = domain_and_binding(a.gguf, a.workload)
    library = Library(a.library or library_path())
    base = json.loads(a.base) if a.base is not None else (library.adopted(binding, a.workload) or {})
    h2 = Harnessing(CommandExecutor(a.probe_cmd, a.gate_cmd, space=space), library,
                    space=space, max_probes=a.max_probes, log=lambda line: print(line, flush=True))
    run = h2.run(base, domain, binding, k=a.k, mode=a.mode)
    print(json.dumps({"harnessing": {"domain": run.domain, "adopted": run.adopted, "gain": run.gain,
                                     "reason": run.reason, "executions": run.executions, "seconds": run.seconds,
                                     "verdicts": [{k: r[k] for k in ("label", "edits", "verdict", "gain", "ttft_ratio",
                                                                      "exact", "quality")} for r in run.verdicts]}}),
          flush=True)
    chosen = run.adopted if run.adopted is not None else run.base
    print("export " + " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(chosen.items())), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
