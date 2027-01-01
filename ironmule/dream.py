"""Which hardware test to run next, learned from every test this machine has run (RSI1).

Modelled on Zheng et al., *Dream-RSI: Recursive Self-Improvement through Evolving Worlds*
(arXiv 2609.14858): an exploration policy runs online and logs what it found; the log becomes a
replay simulator; the policy is improved by replaying it, then runs online again. Here:

* **Experience history.** Every configuration a tune measures is a node of a discovery tree
  (its parent, the one knob it changes, the measured time ratio against the stock engine,
  token identity, determinism, what the test cost in seconds). Trees are stored per device
  class and model and never edited (``STORE/dream/trees``).
* **Online learning, in Rust.** ``native/experiment_planner`` keeps one conjugate normal
  posterior per knob change (its log effect) and the mean cost of testing it. Each real
  measurement updates it incrementally and the state is checkpointed after every update
  (``STORE/dream/planner-<class>.json``, with a log of which test changed what). The next
  test maximises expected improvement per expected second, except for at most one
  missing-corner comparison per tree after a regression. The planner still stops
  when no test is worth ``min_gain_per_s``. Before each screen it records a forecast.
* **Replay (dreaming).** Stored trees are replayed deterministically. Each policy has
  the same time cap and sees an outcome only after completing a test. Replay picks the
  planner's settings on older trees and compares it on later trees with the fixed order of
  ``tune.SEARCH`` and with random order. Replay never writes to the planner state and never
  stands in for a hardware test: a profile still needs the tune's paired confirmation.
* **The simple rule wins ties.** If the planner does not beat the fixed order and random
  order on held-out replay, it is disabled for that machine and tune keeps coordinate descent.

Correctness is outside the planner: a configuration counts only with tokens identical to the
stock engine and deterministic; whether the winner is faster is decided by the paired A/B.
"""

from __future__ import annotations

import ctypes as C
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from .hw import STORE

SCHEMA_TREE = "ironmule.dream_tree.v1"
CHECKPOINT_ENV = "IRONMULE_SCREEN_CHECKPOINT"  # set by tune for its screening child (CUDA1b)
SCHEMA_STATE = "ironmule.dream_planner.v1"
SCHEMA_CONFIG = "ironmule.dream_config.v1"
# Wider than tune.SEARCH: more readback and slack values; the planner decides what is worth it.
SPACE: list[tuple[str, list[Any]]] = [
    ("compiled_fixed_cache", [True]),
    ("fused_argmax", [True]),
    ("head_skip_prefill", [True]),
    ("prefill_into_fixed", [True]),
    ("readback_every", [2, 4, 8, 16]),
    ("speculate_k", [4]),
    ("capacity_slack", [64, 128, 256]),
    ("wired_fraction", [0.6]),
    ("fuse_projections", [True]),
]
ARMS = [f"{knob}={value}" for knob, values in SPACE for value in values]
DEFAULT_CONFIG = {"prior_sd": 0.05, "noise_sd": 0.02, "min_gain_per_s": 0.02, "default_cost_s": 20.0}
GRID = [{**DEFAULT_CONFIG, "min_gain_per_s": g, "noise_sd": n}
        for g in (0.005, 0.01, 0.02, 0.05, 0.1) for n in (0.01, 0.02, 0.04)]
#: Utility of a search: gain points found minus this many points per minute it took. Declared
#: before any tree was recorded (RSI1); the gain lasts, the minutes are paid once.
POINTS_PER_MINUTE = 1.0
KEEP_IF_RATIO_BELOW = 0.995   # as tune: a winner has to pay for itself


def _dir() -> Path:
    return STORE / "dream"


def tree_dir() -> Path:
    return _dir() / "trees"


def _safe(device_class: str | None) -> str:
    return "".join(c if c.isalnum() else "_" for c in (device_class or "unknown"))


def state_path(device_class: str | None) -> Path:
    return _dir() / f"planner-{_safe(device_class)}.json"


def config_path(device_class: str | None) -> Path:
    return _dir() / f"config-{_safe(device_class)}.json"


def _key(knobs: Mapping[str, Any]) -> str:
    return "|".join(f"{k}={knobs[k]}" for k in sorted(knobs))


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, indent=1, sort_keys=True, default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


# -- the Rust core -------------------------------------------------------------------------

class _Config(C.Structure):
    _fields_ = [("prior_sd", C.c_double), ("noise_sd", C.c_double),
                ("min_gain_per_s", C.c_double), ("default_cost_s", C.c_double)]


class _ArmStatus(C.Structure):
    _fields_ = [("observations", C.c_uint64), ("failures", C.c_uint64), ("posterior_mean", C.c_double),
                ("posterior_sd", C.c_double), ("cost_s", C.c_double)]


def library_path() -> Path:
    if os.environ.get("IRONMULE_NATIVE_DIR"):
        from ironmule_product.native_install import library
        return library("experiment_planner")
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    return (Path(__file__).resolve().parents[1] / "native" / "experiment_planner" / "target" / "release"
            / f"libironmule_experiment_planner{suffix}")


_LIB: Any = None


def _lib():
    """The planner library, or None where it was not built (then tune keeps coordinate descent)."""
    global _LIB
    if _LIB is None:
        path = library_path()
        if not path.is_file():
            return None
        lib = C.CDLL(str(path))
        for name, args, result in (
                ("create", [C.POINTER(_Config)], C.c_void_p), ("free", [C.c_void_p], None),
                ("observe", [C.c_void_p, C.c_uint32, C.c_double, C.c_double], C.c_int32),
                ("fail", [C.c_void_p, C.c_uint32, C.c_double], C.c_int32),
                ("choose", [C.c_void_p, C.c_size_t, C.POINTER(C.c_uint32), C.POINTER(C.c_double), C.c_double,
                            C.POINTER(C.c_int64), C.POINTER(C.c_double)], C.c_int32),
                ("status", [C.c_void_p, C.c_uint32, C.POINTER(_ArmStatus)], C.c_int32),
                ("checkpoint", [C.c_void_p, C.POINTER(C.c_uint8), C.c_size_t, C.POINTER(C.c_size_t)], C.c_int32),
                ("restore", [C.POINTER(_Config), C.POINTER(C.c_uint8), C.c_size_t], C.c_void_p)):
            function = getattr(lib, "iep_" + name)
            function.argtypes, function.restype = args, result
        _LIB = lib
    return _LIB


class Planner:
    """A handle on the Rust planner; one per device class."""

    def __init__(self, config: Mapping[str, float], state: bytes | None = None, *,
                 arms: Sequence[str] | None = None):
        self.handle = None
        self.arms = tuple(ARMS if arms is None else arms)
        if (not 1 <= len(self.arms) <= 256 or not all(isinstance(a, str) and a for a in self.arms)
                or len(set(self.arms)) != len(self.arms)):
            raise ValueError("expected 1 to 256 unique planner arms")
        lib = _lib()
        if lib is None:
            raise RuntimeError("the experiment planner library is not built")
        self.lib, self.config = lib, dict(config)
        native = _Config(*(float(config[f]) for f, _ in _Config._fields_))
        if state is None:
            self.handle = lib.iep_create(C.byref(native))
        else:
            buffer = (C.c_uint8 * len(state)).from_buffer_copy(state)
            self.handle = lib.iep_restore(C.byref(native), buffer, len(state))
        if not self.handle:
            raise ValueError("planner configuration or state rejected")

    def close(self) -> None:
        if self.handle:
            self.lib.iep_free(self.handle)
            self.handle = None

    def __del__(self) -> None:
        self.close()

    def observe(self, arm: str, log_effect: float, seconds: float) -> None:
        if self.lib.iep_observe(self.handle, self.arms.index(arm), log_effect, seconds) != 0:
            raise ValueError("planner rejected an observation")

    def fail(self, arm: str, seconds: float) -> None:
        if self.lib.iep_fail(self.handle, self.arms.index(arm), seconds) != 0:
            raise ValueError("planner rejected a failure")

    def choose(self, arms: Sequence[str], parent_logs: Sequence[float], best_log: float) -> tuple[int, float]:
        count = len(arms)
        if len(parent_logs) != count:
            raise ValueError("each arm needs one parent")
        ids = (C.c_uint32 * max(1, count))(*(self.arms.index(a) for a in arms))
        parents = (C.c_double * max(1, count))(*parent_logs)
        index, score = C.c_int64(), C.c_double()
        if self.lib.iep_choose(self.handle, count, ids, parents, best_log, C.byref(index), C.byref(score)) != 0:
            raise ValueError("planner rejected a choice")
        return index.value, score.value

    def status(self, arm: str) -> dict[str, float]:
        out = _ArmStatus()
        if self.lib.iep_status(self.handle, self.arms.index(arm), C.byref(out)) != 0:
            raise ValueError("planner rejected a status query")
        return {f: getattr(out, f) for f, _ in _ArmStatus._fields_}

    def checkpoint(self) -> bytes:
        needed = C.c_size_t()
        self.lib.iep_checkpoint(self.handle, None, 0, C.byref(needed))
        buffer = (C.c_uint8 * needed.value)()
        if self.lib.iep_checkpoint(self.handle, buffer, needed.value, C.byref(needed)) != 0:
            raise RuntimeError("planner checkpoint failed")
        return bytes(buffer)


def load_config(device_class: str | None) -> dict[str, Any]:
    try:
        value = json.loads(config_path(device_class).read_text())
        if value.get("schema") == SCHEMA_CONFIG:
            return value
    except (OSError, ValueError):
        pass
    return {"schema": SCHEMA_CONFIG, "config": dict(DEFAULT_CONFIG), "enabled": True, "source": "default"}


def _restore(path, device_class, config):
    try:
        stored = json.loads(path.read_text())
        if (not isinstance(stored, dict) or type(stored.get("observations")) is not int
                or stored["observations"] < 0 or not isinstance(stored.get("log"), list)):
            return None
        state = bytes.fromhex(stored["state_hex"])
        if (stored.get("schema") == SCHEMA_STATE and stored.get("arms") == ARMS
                and stored.get("device_class") == device_class
                and hashlib.sha256(state).hexdigest() == stored.get("state_sha256")):
            return Planner(config, state), stored
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def load_planner(device_class: str | None, config: Mapping[str, float]) -> tuple[Planner, dict[str, Any]]:
    """Try the current checkpoint, then its independently validated predecessor."""
    path = state_path(device_class)
    for candidate in (path, path.with_suffix(".previous.json")):
        if restored := _restore(candidate, device_class, config):
            return restored
    envelope: dict[str, Any] = {"schema": SCHEMA_STATE, "device_class": device_class, "arms": ARMS,
                                "observations": 0, "log": []}
    return Planner(config), envelope


def save_planner(planner: Planner, envelope: dict[str, Any]) -> None:
    if planner.arms != tuple(ARMS) or envelope.get("arms") != ARMS:
        raise ValueError("wrong planner namespace")
    state = planner.checkpoint()
    envelope.update(state_hex=state.hex(), state_sha256=hashlib.sha256(state).hexdigest(),
                    learned={arm: planner.status(arm) for arm in ARMS}, saved_at=time.time())
    device = envelope["device_class"]
    path = state_path(device)
    # A bad primary must never overwrite the last recoverable state.
    if previous := _restore(path, device, planner.config):
        previous[0].close()
        _write(path.with_suffix(".previous.json"), previous[1])
    _write(path, envelope)


# -- the discovery tree --------------------------------------------------------------------

def candidates(nodes: Mapping[str, Mapping[str, Any]]) -> list[tuple[str, str, Any, dict[str, Any]]]:
    """Unopened one-knob children of valid nodes, each from its best parent: (parent, knob, value, knobs)."""
    out, seen = [], set()
    for parent_key in sorted((k for k, n in nodes.items() if n["status"] == "ok"), key=lambda k: nodes[k]["ratio"]):
        for knob, values in SPACE:
            for value in values:
                if nodes[parent_key]["knobs"][knob] == value:
                    continue
                child = dict(nodes[parent_key]["knobs"], **{knob: value})
                if (key := _key(child)) not in nodes and key not in seen:
                    seen.add(key)
                    out.append((parent_key, knob, value, child))
    return out


def best_key(nodes: Mapping[str, Mapping[str, Any]]) -> str:
    return min((k for k, n in nodes.items() if n["status"] == "ok"), key=lambda k: nodes[k]["ratio"])


def _forecast(planner: Planner, arm: str) -> dict[str, Any]:
    """Freeze a parent-relative prediction before the test, including a possible crash."""
    status = planner.status(arm)
    return {"expected_log_effect": status["posterior_mean"], "posterior_sd": status["posterior_sd"],
            "noise_sd": planner.config["noise_sd"], "observations": status["observations"],
            "failures": status["failures"]}


def _feedback(nodes, node) -> dict[str, Any]:
    """Describe a screen, never a confirmation. Failed screens convey no speed evidence."""
    if node["status"] != "ok":
        return {"classification": "failure", "reason": node["status"]}
    parent = nodes[node["parent"]]
    forecast = node["forecast"]
    actual = math.log(node["ratio"] / parent["ratio"])
    residual = actual - forecast["expected_log_effect"]
    # A single observation includes screening noise as well as uncertainty in the mean.
    z = residual / math.hypot(forecast["posterior_sd"], forecast["noise_sd"])
    classification = ("slower_than_expected" if z > 2 else "faster_than_expected" if z < -2
                      else "within_prediction_band")
    delta = {stage: node["result"][stage] - parent["result"][stage]
             for stage in ("prefill_ns", "decode_ns")}
    slower = [key.removesuffix("_ns") for key, value in delta.items() if value == max(delta.values()) > 0]
    report = {"classification": classification, "actual_log_effect": actual, "error_log_effect": residual,
              "standardized_error": z, "stage_delta_ns": delta, "largest_slowdown": slower}
    if "ablation_of" in node:
        # T11/T10 vs T01/T00. One screen is a clue about an interaction, not causal proof.
        joint = nodes[node["ablation_of"]]
        report["screen_log_interaction"] = math.log(joint["ratio"] / nodes[joint["parent"]]["ratio"]) - actual
    return report


def _learn_from(planner: Planner, nodes: Mapping[str, Mapping[str, Any]], parent_key: str, knob: str,
                value: Any, node: Mapping[str, Any]) -> dict[str, Any]:
    """Feed one test to the planner; returns what changed, for the log."""
    arm = f"{knob}={value}"
    before = planner.status(arm)
    if node["status"] == "ok":
        effect = math.log(node["ratio"] / nodes[parent_key]["ratio"])
        planner.observe(arm, effect, node["seconds"])
    else:
        effect = None
        planner.fail(arm, node["seconds"])
    after = planner.status(arm)
    return {"arm": arm, "status": node["status"], "log_effect": effect, "seconds": node["seconds"],
            "parent": parent_key, "node": _key(node["knobs"]),
            **{k: node[k] for k in ("forecast", "feedback", "ablation_of") if k in node},
            "posterior_mean": [before["posterior_mean"], after["posterior_mean"]],
            "posterior_sd": [before["posterior_sd"], after["posterior_sd"]]}


def _missing_corner(nodes):
    """After T00 -> T10 -> slower T11, try T01 once to isolate the second change."""
    if len(nodes) < 3 or any("ablation_of" in n for n in nodes.values()):
        return None
    key, joint = max(nodes.items(), key=lambda item: item[1].get("order", -1))
    first = nodes.get(joint.get("parent"))
    if not first or joint["status"] != "ok" or first["status"] != "ok" or joint["ratio"] <= first["ratio"]:
        return None
    base = nodes.get(first.get("parent"))
    if not base or base["status"] != "ok" or not first.get("change") or not joint.get("change"):
        return None
    k1, v1 = first["change"]
    k2, v2 = joint["change"]
    if (k1 == k2 or first["knobs"] != {**base["knobs"], k1: v1}
            or joint["knobs"] != {**first["knobs"], k2: v2}):
        return None
    return key, (first["parent"], k2, v2, {**base["knobs"], k2: v2})


def pick(planner: Planner | None, nodes, rng: random.Random | None = None,
         allowed: Mapping[str, Any] | None = None, *, decision: dict | None = None):
    """The next test: the planner's choice, a random one (``planner=None``), or None to stop."""
    pool = [c for c in candidates(nodes) if allowed is None or _key(c[3]) in allowed]
    if not pool:
        return None
    if planner is None:
        return (rng or random.Random(0)).choice(pool)
    best_log = math.log(nodes[best_key(nodes)]["ratio"])
    index, _ = planner.choose([f"{k}={v}" for _, k, v, _ in pool],
                              [math.log(nodes[p]["ratio"]) for p, _, _, _ in pool], best_log)
    if index < 0:
        return None
    corner = _missing_corner(nodes)
    if corner is not None:
        joint, trial = corner
        _, knob, value, child = trial
        # Pool membership checks the replay allowlist, search space and duplicate guard.
        if any(c[3] == child for c in pool):
            status = planner.status(f"{knob}={value}")
            if status["failures"] <= status["observations"]:
                if decision is not None:
                    decision["ablation_of"] = joint
                return trial
    return pool[index]


# -- replay ---------------------------------------------------------------------------------

def _seconds(value: float) -> Decimal:
    """Keep recorded decimal costs exact at the budget boundary."""
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("invalid replay duration")
    return Decimal(str(value))


def replay(tree: Mapping[str, Any], explorer: str, *, config: Mapping[str, float] | None = None,
           experience: Sequence[Mapping[str, Any]] = (), seed: int = 0,
           budget_s: float = math.inf) -> dict[str, Any]:
    """Replay one recorded tree with ``planner`` (taught by other trees first, learning as it goes,
    in a throwaway copy), ``coordinate`` (tune.SEARCH order) or ``random``. Only recorded
    configurations can be opened, outcomes are revealed only when opened, and time is the
    recorded cost of each test. A test interrupted at the cap consumes the remaining
    time and yields no result. There is no lookahead to skip an expensive test."""
    if explorer not in ("planner", "random", "coordinate"):
        raise ValueError("unknown replay policy")
    cap = Decimal("Infinity") if type(budget_s) is float and budget_s == math.inf else _seconds(budget_s)
    from .runtime import BASELINE

    recorded = tree["nodes"]
    root = _key(BASELINE.as_dict())
    if root not in recorded:
        # A v1 tree can predate an unrelated stock knob. Match stock assignments
        # using only visible keys, never a hidden test's recorded parent or order.
        stock = set(root.split("|"))
        legacy = [key for key in recorded if set(key.split("|")) < stock]
        if len(legacy) != 1:
            raise ValueError("missing or ambiguous replay baseline")
        root = legacy[0]
    if recorded[root]["parent"] is not None:
        raise ValueError("missing replay baseline")
    nodes = {root: {**recorded[root], "order": 0}}
    curve, spent = [(0.0, 1.0)], Decimal(0)
    interrupted = False
    planner = None
    if explorer == "planner":
        planner = Planner(config or DEFAULT_CONFIG)
        for other in experience:
            teach(planner, other)
    rng = random.Random(seed)

    def reveal(key: str, parent: str, knob: str, value: Any, decision: dict) -> bool:
        nonlocal spent, interrupted
        end = spent + _seconds(recorded[key]["seconds"])
        if end > cap:
            spent, interrupted = cap, True
            return False
        spent = end
        # A recorded configuration may be reached via a different parent or position.
        # Never import the recording policy's chronology, forecasts or experiment labels.
        result = recorded[key]
        nodes[key] = {"knobs": result["knobs"], "seconds": result["seconds"], "status": result["status"],
                      "ratio": result.get("ratio"), "parent": parent, "change": [knob, value],
                      "order": len(nodes), **decision}
        curve.append((float(spent), nodes[best_key(nodes)]["ratio"]))
        return True

    if explorer == "coordinate":
        from .tune import SEARCH
        best = root
        for knob, values in SEARCH:
            for value in values:
                if spent >= cap:
                    break
                child = dict(recorded[best]["knobs"], **{knob: value})
                key = _key(child)
                if child == recorded[best]["knobs"] or key not in recorded or key in nodes:
                    continue
                if not reveal(key, best, knob, value, {}):
                    break
                node = recorded[key]
                if node["status"] == "ok" and node["ratio"] < recorded[best]["ratio"] * KEEP_IF_RATIO_BELOW:
                    best = key
    else:
        while spent < cap:
            decision: dict = {}
            chosen = pick(planner, nodes, rng, allowed=recorded, decision=decision)
            if chosen is None:
                break
            parent_key, knob, value, child = chosen
            key = _key(child)
            if not reveal(key, parent_key, knob, value, decision):
                break
            if planner is not None:
                _learn_from(planner, nodes, parent_key, knob, value, nodes[key])
    if planner is not None:
        planner.close()
    best_ratio = nodes[best_key(nodes)]["ratio"]
    found = best_ratio if best_ratio < KEEP_IF_RATIO_BELOW else 1.0
    # A partial replay cannot report distance to the best unopened configuration.
    near = next((t for t, r in curve if r <= best_ratio * 1.01), None) if len(nodes) == len(recorded) else None
    return {"explorer": explorer, "opened": len(nodes) - 1, "seconds": float(spent), "best_ratio": found,
            "seconds_to_within_1pct": near, "interrupted": interrupted,
            "utility": 100.0 * (1.0 - found) - POINTS_PER_MINUTE * float(spent) / 60.0, "curve": curve}


def teach(planner: Planner, tree: Mapping[str, Any]) -> None:
    """Experience from a stored tree, in the order it was measured."""
    nodes = tree["nodes"]
    for node in sorted((n for n in nodes.values() if n["parent"] is not None), key=lambda n: n.get("order", 0)):
        if node["parent"] in nodes and nodes[node["parent"]]["status"] == "ok":
            _learn_from(planner, nodes, node["parent"], *node["change"], node)


def _split(trees: Sequence[Mapping[str, Any]]) -> tuple[list, list]:
    """Reserve the latest third. Embargo earlier runs on the same recorded models.

    Legacy trees without dates use the supplied order. Never use a future tree
    or a different copy of a held-out model to choose the planner settings.
    """
    if not trees:
        raise ValueError("no replay trees")
    ordered = list(trees)
    if any("created_at" in tree for tree in ordered):
        if not all("created_at" in tree for tree in ordered):
            raise ValueError("incomplete replay chronology")
        ordered.sort(key=lambda t: _seconds(t["created_at"]))
    cut = len(ordered) - math.ceil(len(ordered) / 3)
    test = ordered[cut:]
    fields = ("model_identity_sha256", "model_id")
    embargo = {(k, t[k]) for t in test for k in fields if t.get(k)}
    train = [t for t in ordered[:cut] if not any((k, t.get(k)) in embargo for k in fields)
             and ("created_at" not in t or t["created_at"] < test[0]["created_at"])]
    return train, test


def held_out(trees: Sequence[Mapping[str, Any]], config: Mapping[str, float], random_seeds: int = 20) -> dict[str, Any]:
    """Freeze a prior on earlier trees. Give all policies the original configured
    search cap on each held-out tree, using tune's default for older records.
    Report actual costs, including the cost of an interrupted final attempt.
    """
    from .tune import DEFAULT_EXPLORE_BUDGET_S

    if type(random_seeds) is not int or random_seeds < 1:
        raise ValueError("missing random replicates")
    train, test = _split(trees)
    rows = []
    for index, tree in enumerate(test):
        cap = float(_seconds(tree.get("budget_s", DEFAULT_EXPLORE_BUDGET_S)))
        planned = replay(tree, "planner", config=config, experience=train, budget_s=cap)
        fixed = replay(tree, "coordinate", budget_s=cap)
        randoms = [replay(tree, "random", seed=s, budget_s=cap) for s in range(random_seeds)]
        rows.append({"tree": tree.get("name", str(index)), "model_id": tree.get("model_id"), "budget_s": cap,
                     "planner": _brief(planned), "coordinate": _brief(fixed),
                     "random": {"utility": sum(r["utility"] for r in randoms) / len(randoms),
                                "best_ratio": sum(r["best_ratio"] for r in randoms) / len(randoms),
                                "seconds": float(sum(_seconds(r["seconds"]) for r in randoms) / random_seeds),
                                "interruptions": sum(r["interrupted"] for r in randoms)}})
    mean = {name: sum(r[name]["utility"] for r in rows) / len(rows) for name in ("planner", "coordinate", "random")}
    return {"rows": rows, "mean_utility": mean, "random_seeds": random_seeds, "training_trees": len(train),
            "embargoed_trees": len(trees) - len(train) - len(test)}


def _brief(result: Mapping[str, Any]) -> dict[str, Any]:
    return {k: result[k] for k in ("utility", "best_ratio", "seconds", "opened", "seconds_to_within_1pct",
                                   "interrupted")}


def load_trees(device_class: str | None = None) -> list[dict[str, Any]]:
    trees = []
    for path in sorted(tree_dir().glob("*.json")):
        try:
            tree = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if (tree.get("schema") == SCHEMA_TREE and len(tree.get("nodes", {})) > 1
                and (device_class is None or tree.get("device_class") == device_class)):
            tree["name"] = path.stem
            trees.append(tree)
    return trees


def dream(device_class: str | None, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Tune on a separate development prefix and judge the frozen setting once."""
    current = load_config(device_class)
    if _lib() is None:
        return current
    trees = load_trees(device_class)
    if len(trees) < 2:
        log(f"dream: {len(trees)} stored tree(s) for this machine; replay needs two")
        return current
    started = time.perf_counter()
    development, _ = _split(trees)
    # Require both a training prefix and at least two validation trees for
    # parameter search. Scarce data uses the fixed prior, never the outer test.
    tune_grid = len(development) >= 4 and bool(_split(development)[0])
    best = DEFAULT_CONFIG
    if tune_grid:
        def score(config):
            return held_out(development, config, random_seeds=1)["mean_utility"]["planner"]

        # A tie with the default does not support a configuration change.
        best = max([DEFAULT_CONFIG, *(cfg for cfg in GRID if cfg != DEFAULT_CONFIG)], key=score)
    report = held_out(trees, best)
    mean = report["mean_utility"]
    enabled = mean["planner"] > max(mean["coordinate"], mean["random"])
    value = {"schema": SCHEMA_CONFIG, "config": best, "enabled": enabled, "source": "replay",
             "trees": len(trees), "grid_tuned": tune_grid, "held_out": report,
             "replay_seconds": round(time.perf_counter() - started, 2),
             "dreamed_at": time.time()}
    _write(config_path(device_class), value)
    log("dream: held-out utility " + ", ".join(f"{k} {v:.2f}" for k, v in mean.items())
        + f"; planner {'enabled' if enabled else 'disabled, the simple order is better here'}"
        + f" ({value['replay_seconds']} s of replay)")
    return value


def available(device_class: str | None) -> bool:
    """Whether tune may use the planner here: built, and not beaten by the simple orders in replay."""
    return _lib() is not None and load_config(device_class).get("enabled", True) is True


# -- online exploration (a drop-in for tune._screen) ---------------------------------------

def explore(model_id: str, prompt: str, max_tokens: int, repeats: int, compute_dtype: str | None,
            known: Mapping[str, Any], budget_s: float, explorer: str = "planner",
            seed: int | None = None) -> dict[str, Any]:
    """Run hardware tests chosen by the planner (or at random) until it stops or the budget ends.

    Every test updates the persisted planner state at once; the tree is stored at the end.
    Returns what ``tune._screen`` returns, so the paired confirmation and the profile are unchanged.
    """
    from .runtime import BASELINE, Engine, Knobs
    from .tune import (
        _check_compute_dtype,
        _close_engine,
        _eos_ids,
        _is_unsupported_candidate,
        _release_device_memory,
        load_engine,
        measure,
        probe_too_slow,
        prompt_ids,
        resolve_local_model,
    )

    started = time.monotonic()
    checkpoint = os.environ.get(CHECKPOINT_ENV)
    device_class = known.get("class")
    settings = load_config(device_class)
    planner, envelope = load_planner(device_class, settings["config"])
    rng = random.Random(seed if seed is not None else time.time_ns())
    resolved = resolve_local_model(model_id)
    name = f"{_safe(device_class)}__{resolved.identity.identity_sha256[:16]}__{time.time_ns()}"
    engine = None
    try:
        engine, tokenizer = load_engine(model_id, BASELINE, resolved_source=resolved,
                                        compute_dtype=_check_compute_dtype(compute_dtype))
        ids, eos = prompt_ids(tokenizer, prompt), _eos_ids(tokenizer)
        if (elapsed := probe_too_slow(engine, ids, eos)) is not None:
            raise RuntimeError(f"tuning would take hours here: 20 tokens took {elapsed:.0f} s warm (TUNE1)")
        base = measure(engine, ids, max_tokens, eos, repeats=repeats)
        if not base["deterministic"]:
            raise RuntimeError("baseline is not deterministic, cannot gate on token identity")
        reference = base["logical_tokens"]
        root = BASELINE.as_dict()
        nodes = {_key(root): {"knobs": root, "parent": None, "change": None, "depth": 0, "status": "ok",
                              "ratio": 1.0, "seconds": 0.0, "order": 0,
                              "result": {k: base[k] for k in ("total_ns", "prefill_ns", "decode_ns")}}}
        current, results, trials, decisions_ns = Knobs(**root), {_key(root): base}, [], []
        def summary() -> tuple[dict[str, Any], dict[str, Any]]:
            """What `tune._screen` returns and the stored tree, from the tests completed so far."""
            winner = best_key(nodes)
            if nodes[winner]["ratio"] >= KEEP_IF_RATIO_BELOW:
                winner = _key(root)
            done = []
            for trial in trials:  # knowledge counts a knob as kept when the winner carries it
                trial = dict(trial)
                if trial["disposition"] == "measured":
                    kept = winner != _key(root) and nodes[winner]["knobs"][trial["knob"]] == trial["value"]
                    trial["disposition"] = "accepted" if kept and trial["verdict"] == "ok" else "rejected"
                done.append(trial)
            tree = {"schema": SCHEMA_TREE, "device_class": device_class, "model_id": model_id,
                    "model_identity_sha256": resolved.identity.identity_sha256, "compute_dtype": compute_dtype,
                    "prompt_tokens": len(ids), "max_tokens": max_tokens, "repeats": repeats, "explorer": explorer,
                    "planner_config": settings["config"], "planner_enabled": settings.get("enabled", True),
                    "planner_observations_before": envelope["observations"] - len(trials),
                    "budget_s": budget_s, "elapsed_s": round(time.monotonic() - started, 2),
                    "decision_ns": decisions_ns, "nodes": nodes, "created_at": time.time()}
            return ({"prompt_tokens": len(ids), "base": base, "best": Knobs(**nodes[winner]["knobs"]).as_dict(),
                     "best_result": results[winner], "trials": done, "tree": name}, tree)

        print(f"dream: baseline {base['total_ns']/1e6:.2f} ms; explorer {explorer}, planner state "
              f"{envelope['observations']} observations, budget {budget_s:.0f} s", flush=True)
        while time.monotonic() - started < budget_s:
            decided = time.perf_counter_ns()
            decision: dict = {}
            chosen = pick(planner if explorer == "planner" else None, nodes, rng, decision=decision)
            decisions_ns.append(time.perf_counter_ns() - decided)
            if chosen is None:
                print("dream: no remaining test is worth its time", flush=True)
                break
            parent_key, knob, value, child = chosen
            candidate = Knobs(**child)
            node = {"knobs": child, "parent": parent_key, "change": [knob, value],
                    "depth": nodes[parent_key]["depth"] + 1, "order": len(nodes),
                    "forecast": _forecast(planner, f"{knob}={value}"), **decision}
            if checkpoint:  # CUDA1b: a native abort in this test must not lose the completed ones
                screen, tree = summary()
                _write(Path(checkpoint), {"pending": node, "at": time.time(), "screen": screen, "tree": tree})
            test_started = time.monotonic()
            try:
                if engine is None or Engine.needs_reload(current, candidate):
                    _close_engine(engine)
                    engine = None
                    engine, tokenizer = load_engine(model_id, candidate, resolved_source=resolved,
                                                    compute_dtype=compute_dtype)
                else:
                    engine.knobs = candidate
                    engine._compiled = None
                current = candidate
                result = measure(engine, ids, max_tokens, eos, repeats=repeats)
            except (ValueError, RuntimeError, TypeError) as exc:
                if not _is_unsupported_candidate(exc):
                    raise
                node.update(status="unsupported", ratio=None, reason=f"{type(exc).__name__}: {exc}")
                _close_engine(engine)  # the next test reloads from a known state
                engine = None
            else:
                status = ("differs" if result["logical_tokens"] != reference
                          else "nondeterministic" if not result["deterministic"] else "ok")
                node.update(status=status, ratio=None)
                if status == "ok":
                    node.update(ratio=result["total_ns"] / base["total_ns"],
                                result={k: result[k] for k in ("total_ns", "prefill_ns", "decode_ns")})
                    results[_key(child)] = result
            node["seconds"] = round(time.monotonic() - test_started, 3)
            node["feedback"] = _feedback(nodes, node)
            nodes[_key(child)] = node
            change = _learn_from(planner, nodes, parent_key, knob, value, node)
            envelope["observations"] += 1
            envelope["log"].append({"tree": name, "explorer": explorer, "at": time.time(), **change})
            save_planner(planner, envelope)  # a crash keeps every completed test
            shown = node["status"] if node["status"] != "ok" else f"ratio {node['ratio']:.4f}"
            print(f"  {knob}={value!r:>6} (depth {node['depth']}, {node['seconds']:.1f} s): {shown}", flush=True)
            trials.append({"knob": knob, "value": value, "ratio": node["ratio"], "depth": node["depth"],
                           "disposition": "unsupported" if node["status"] == "unsupported" else "measured",
                           "verdict": node["status"]})
        screen, tree = summary()
        _write(tree_dir() / f"{name}.json", tree)
        winner = _key(screen["best"])
        print(f"dream: {len(nodes) - 1} tests, best ratio {nodes[winner]['ratio']:.4f}, "
              f"decisions {sum(decisions_ns) / 1e6:.2f} ms in total; tree {name}", flush=True)
        return screen
    finally:
        planner.close()
        _close_engine(engine)
        _release_device_memory()


def record_crash(checkpoint: Mapping[str, Any], reason: str) -> dict[str, Any]:
    """CUDA1b: the screening child died in its pending test. Store the tree with that test marked
    ``crashed``, charge the planner a failure, and return the screening result of the completed tests."""
    node, tree, screen = dict(checkpoint["pending"]), dict(checkpoint["tree"]), dict(checkpoint["screen"])
    node.update(status="crashed", ratio=None, reason=reason,
                seconds=round(max(0.0, time.time() - float(checkpoint["at"])), 3))
    # Older checkpoints have no forecast. Never reconstruct one after a crash.
    node["feedback"] = _feedback(tree["nodes"], node)
    tree["nodes"] = {**tree["nodes"], _key(node["knobs"]): node}
    _write(tree_dir() / f"{screen['tree']}.json", tree)
    knob, value = node["change"]
    planner, envelope = load_planner(tree["device_class"], tree["planner_config"])
    try:
        change = _learn_from(planner, tree["nodes"], node["parent"], knob, value, node)
        envelope["observations"] += 1
        envelope["log"].append({"tree": screen["tree"], "explorer": tree["explorer"], "at": time.time(), **change})
        save_planner(planner, envelope)
    finally:
        planner.close()
    screen["trials"] = [*screen["trials"], {"knob": knob, "value": value, "ratio": None, "depth": node["depth"],
                                            "disposition": "crashed", "verdict": "crashed"}]
    return screen


# -- the hardware session ------------------------------------------------------------------

def learn(models: Sequence[str], minutes: float = 12.0, log: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """Within ``minutes``, per model: planner-chosen tests, the paired confirmation, a replay round.
    Each round can hand the next model a better-informed planner (recursive self-improvement)."""
    from .tune import tune
    deadline = time.monotonic() + minutes * 60
    rows = []
    for index, model in enumerate(models):
        share = (deadline - time.monotonic()) / (len(models) - index)
        if share < 90:
            log(f"learn: no time left for {len(models) - index} model(s)")
            break
        began = time.monotonic()
        log(f"learn: {model}, about {share / 60:.1f} min")
        try:
            profile = tune(model, explorer="planner", budget_s=0.6 * share, screen_in_child=True)
        except Exception as exc:  # noqa: BLE001 - one model failing must not end the session
            rows.append({"model": model, "error": f"{type(exc).__name__}: {exc}"})
            log(f"learn: {model} failed ({rows[-1]['error']})")
            continue
        rows.append({"model": model, "explorer": profile.get("explorer"), "gain": profile["gain"],
                     "confirmation": profile.get("confirmation"), "knobs": profile["knobs"],
                     "tests": len(profile.get("trials", [])), "seconds": round(time.monotonic() - began, 1)})
        log("learn: " + json.dumps(rows[-1], default=str))
    return rows


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(
        prog="ironmule learn",
        description="A bounded hardware session (default 12 min): per cached model the planner picks "
                    "the tests, the winner is confirmed against stock, and replay tunes the planner (RSI1).")
    parser.add_argument("--model", action="append", default=[],
                        help="model to learn (repeatable); default: every cached MLX model, smallest first")
    parser.add_argument("--minutes", type=float, default=12.0)
    parser.add_argument("--report", action="store_true",
                        help="print what the planner learned and the held-out replay; measures nothing")
    parser.add_argument("--import-gpu-report", type=Path, metavar="REPORT",
                        help="import a measured GGUF GPU width comparison or paired switch-controller experiment")
    parser.add_argument("--state-dir", type=Path, default=None, help="state directory for imported GPU reports")
    args = parser.parse_args(argv)
    if args.import_gpu_report is not None:
        from ironmule_product.errors import StateError
        from ironmule_product.state import ProductStore

        from .gpu_experience import import_report
        try:
            print(json.dumps(import_report(args.import_gpu_report, ProductStore(args.state_dir).root)))
        except (ValueError, OSError, StateError) as exc:
            parser.error(str(exc))
        return 0
    if args.state_dir is not None:
        parser.error("--state-dir requires --import-gpu-report")
    from . import knowledge
    from .hw import probe
    device_class = knowledge.device_class(probe())
    if args.report:
        try:
            state = json.loads(state_path(device_class).read_text())
            state.pop("state_hex", None)
        except (OSError, ValueError):
            state = {}
        print(json.dumps({"device_class": device_class, "trees": len(load_trees(device_class)),
                          "config": load_config(device_class), "planner": state}, indent=1, default=str))
        return 0
    if args.minutes <= 0:
        parser.error("--minutes must be positive")
    models = list(dict.fromkeys(args.model))
    if not models:
        from ironmule_inventory import discover_models
        rows = [r for r in discover_models(loader="mlx_lm") if r.get("status") == "available"]
        models = list(dict.fromkeys(r["model_id"] for r in sorted(rows, key=lambda r: r.get("weight_bytes") or 0)))
    if not models:
        print("ironmule learn: no cached model; download one first", file=sys.stderr)
        return 1
    rows = learn(models, args.minutes)
    print(json.dumps({"learned": rows, "config": load_config(device_class)}, indent=1, default=str))
    return 0 if any("gain" in row for row in rows) else 1


__all__ = [
    "ARMS",
    "DEFAULT_CONFIG",
    "GRID",
    "SPACE",
    "Planner",
    "available",
    "candidates",
    "dream",
    "explore",
    "held_out",
    "learn",
    "load_config",
    "load_planner",
    "load_trees",
    "main",
    "pick",
    "replay",
    "teach",
]
