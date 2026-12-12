"""Identity and native dispatch evidence for opt-in single-A100 prefill trials."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path


def identity() -> dict:
    from .ggml_engine import file_sha256

    mode = os.environ.get("IRONMULE_ROTATE") or "0"
    if mode not in ("0", "1", "2", "3", "4", "5", "6", "7", "8"):
        raise ValueError("IRONMULE_ROTATE must be 0 (off), 1 (both), 2 (up), 3 (gate), 4 (FFN), 5 (FFN and query), 6 (temporary down), 7 (down from 256 rows), or 8 (shared FFN input)")
    result = {"rotation": int(mode)} if mode != "0" else {}
    if mode in ("6", "8"):
        result["prefix_reuse"] = os.environ.get("IRONMULE_GGML_PREFIX_REUSE", "1") != "0"
    library = os.environ.get("IRONMULE_LT_LIB")
    plan = os.environ.get("IRONMULE_LT_PLAN")
    if library or plan:
        if not all(name and Path(name).is_absolute() and Path(name).is_file() for name in (library, plan)):
            raise ValueError("IRONMULE_LT_LIB and IRONMULE_LT_PLAN must both name absolute files")
        result.update(lt_library=file_sha256(library), lt_plan=file_sha256(plan))
    if result:
        result.update(version=1, min_rows=os.environ.get("IRONMULE_CUBLAS_MIN_ROWS"))
    return result


def counters() -> dict[str, int]:
    """The qualification child must see actual launches during the scored prompt chunks."""
    trial = identity()
    paths = {}
    if trial.get("rotation"):
        paths["rotation"] = (Path(os.environ["LLAMA_CPP_LIB_PATH"]) / "libggml-cuda.so", "ironmule_rotation_calls")
    if trial.get("rotation", 0) >= 4:
        paths["down"] = (paths["rotation"][0], "ironmule_down_calls")
    if trial.get("rotation") == 5:
        paths["query"] = (paths["rotation"][0], "ironmule_q_calls")
    if trial.get("rotation") == 8:
        paths["reuse"] = (paths["rotation"][0], "ironmule_reuse_calls")
    if trial.get("lt_plan"):
        paths["lt"] = (os.environ["IRONMULE_LT_LIB"], "ironmule_lt_hits")
    counts = {}
    for key, (path, symbol) in paths.items():
        read = getattr(ctypes.CDLL(str(path)), symbol)
        read.argtypes, read.restype = [], ctypes.c_uint64
        counts[key] = read()
    return counts


def verify(trial: dict, counts) -> bool:
    expected = ({"rotation"} if trial.get("rotation") else set()) | ({"lt"} if trial.get("lt_plan") else set())
    if trial.get("rotation", 0) >= 4:
        expected.add("down")
    if trial.get("rotation") == 5:
        expected.add("query")
    if trial.get("rotation") == 8:
        expected.add("reuse")
    return (not expected or (isinstance(counts, dict) and counts.keys() == expected
                              and all(type(n) is int and n > 0 for n in counts.values())))


def matches_cache(trial: dict, record: dict, key: str, bound: float) -> bool:
    """Recheck the stored trial, including the layout that may actually serve."""
    if not trial:
        return "prefill_trial" not in record
    if (record.get("key") != key or record.get("prefill_trial") != trial or record.get("passes") is not True
            or record.get("ran") is not True
            or record.get("bound") != bound or not isinstance(record.get("tried"), list) or not record["tried"]):
        return False
    chosen = record["tried"][-1]
    if (not isinstance(chosen, dict) or chosen.get("passes") is not True
            or chosen.get("settings") != record.get("settings") or not isinstance(chosen.get("settings"), dict)):
        return False
    for role, row in (("chosen", chosen), ("streams", record.get("streams")), ("shared", record.get("shared"))):
        if not isinstance(row, dict) or type(row.get("passes")) is not bool:
            return False
        if role != "chosen" and row.get("settings") != {
                **chosen["settings"], "flash_attn": True, "kv_unified": role == "shared"}:
            return False
        if not row["passes"]:
            continue
        interval = row.get("interval")
        if (not verify(trial, row.get("prefill_calls"))
                or not isinstance(row.get("factual"), dict) or row["factual"].get("passes") is not True
                or not isinstance(interval, list) or len(interval) != 2
                or not all(type(v) in (float, int) for v in interval) or not 0 < interval[0] <= interval[1] <= bound):
            return False
    return True
