"""Cross-check the source recipe and separate inherited failures from regressions."""

import ctypes as C
import json
import tempfile
from contextlib import nullcontext
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_native_study as study

need = study.need


def classify(reference, actual, ref_ok, ok):
    if reference == actual:
        need(ref_ok == ok, "inconsistent grading")
        return "unchanged_correct" if ok else "unchanged_wrong"
    if ok:
        return "correct_alternative" if ref_ok else "fixed"
    return "regression" if ref_ok else "different_wrong"


def attribute(data, report, tokenizer):
    refs = {row["seed"]: row["runs"][0]["tokens"] for row in data["reference"]["rows"]}
    counts = {
        arm: dict.fromkeys(
            (
                "unchanged_correct",
                "unchanged_wrong",
                "correct_alternative",
                "fixed",
                "regression",
                "different_wrong",
            ),
            0,
        )
        for arm in "ABX"
    }
    for row in data["candidate"]["rows"]:
        seed = row["seed"]
        for run in row["runs"]:
            for task, a, b in zip(
                study.pair.tasks(seed), refs[seed], run["tokens"], strict=True
            ):
                x = a[-1] in tokenizer.eos_token_ids and task.grade(
                    tokenizer.decode(a[:-1])
                )
                y = b[-1] in tokenizer.eos_token_ids and task.grade(
                    tokenizer.decode(b[:-1])
                )
                counts[run["arm"]][classify(a, b, x, y)] += 1
    errors = report["lessons"]["error_counts"]
    need(
        all(sum(c.values()) == 2 * len(study.pair.blocks()) for c in counts.values())
        and sum(c["unchanged_wrong"] for c in counts.values())
        == errors["inherited_wrong"]
        and sum(c["different_wrong"] + c["regression"] for c in counts.values())
        == errors["new_wrong"]
        and sum(
            c["correct_alternative"]
            + c["fixed"]
            + c["different_wrong"]
            + c["regression"]
            for c in counts.values()
        )
        == errors["changed"],
        "arm attribution",
    )
    return counts


def verify_recipe(data, native):
    root = native / "ggml/src/ggml-cpu"
    raw = (root / study.tiles.UNIT).read_bytes()
    checks = {
        "trace": study.build.profile_source((root / "ggml-cpu.c").read_bytes()),
        "kernel": study.tiles.generate(raw, data["profile"]),
        "extension": study.adapt.emit(raw, data["profile"], data["panel"]),
    }
    for k, v in checks.items():
        need(sha(v) == data[k]["source"], "generated source")
    return checks


def rebuild(data, native, stock, *, profiler_directory):
    """Rebuild from source. GGML embeds the profiler translation unit's absolute
    path via __FILE__. For that build use a new empty directory at its original
    location. Verification elsewhere should use verify_recipe instead.
    """
    need(
        profiler_directory.is_absolute()
        and profiler_directory.resolve(strict=True) == profiler_directory
        and not any(profiler_directory.iterdir()),
        "empty profiler directory",
    )
    proof = {}
    study.checks(data)
    study.build.objects(stock)
    for k, raw in verify_recipe(data, native).items():
        with (
            nullcontext(profiler_directory)
            if k == "trace"
            else tempfile.TemporaryDirectory()
        ) as work:
            unit = "ggml-cpu.c" if k == "trace" else study.tiles.UNIT
            compiled = study.build._compile(native, stock, Path(work), unit, raw)
            need(encode(compiled) == encode(data[k]), "rebuilt library")
            proof[k] = compiled["binary"]
    return proof


def check_oracle(data, stock):
    """Recompute original output bytes only. No timing and no generated library loaded."""
    import numpy as np

    lib_path = stock / "bin/libggml-cpu.so.1"
    need(sha(lib_path.read_bytes()) == study.build.LIBS["ggml-cpu"], "native oracle")
    lib = C.CDLL(str(lib_path))
    panel = study.adapt.panel
    compared = 0
    known = {}
    for name in ("panel", "validation"):
        for r in data[name]["rows"]:
            key = r["seed"], r["rows"], r["cols"]
            if key not in known:
                seed, nr, nc = key
                x, y = panel.fixture(lib, seed, nr, nc)
                out = np.full((nr + 2, 3584), -999.0, dtype=np.float32)
                panel.fn(lib)(
                    1024, out[1].ctypes.data, 3584, x.ctypes.data, y.ctypes.data, nr, nc
                )
                known[key] = (sha(x.tobytes() + y.tobytes()), sha(out.tobytes()))
                compared += nr * nc
            need(known[key] == (r["input"], r["output"]), "original matrix bytes")
    return {"unique": len(known), "values": compared}


def audit(model, store):
    """Additional attribution on independently regraded trials. No new generation."""
    import fcntl
    import os
    from contextlib import closing

    from ironmule.experience import Memory
    from ironmule.gguf_tokenizer import GgufTokenizer

    result = study.audit(model, store)
    fd = os.open(store, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = Memory(store / "experience")
        (anchor,) = study._records(db, "lessons")
        raw = db.read_artifact(anchor["id"], "cpu.json")
        need(
            sha(raw) == result["receipts"]
            and encode(anchor["payload"]) == encode(result["lessons"]),
            "lesson mismatch",
        )
        with closing(GgufTokenizer(str(model.resolve(strict=True)))) as tok:
            counts = attribute(json.loads(raw), result, tok)
        payload = {"by_arm": counts, "receipt": sha(raw), **study.trace.DENY}
        scope = {"attribution": sha(Path(__file__).read_bytes())}
        known = study._records(db, "attribution")
        if known:
            r = known[0]
            need(
                r["scope"] == scope
                and r["dependencies"] == [anchor["id"]]
                and not r["artifacts"]
                and encode(r["payload"]) == encode(payload),
                "changed explanation",
            )
        else:
            db.append("native.attribution", scope, payload, dependencies=[anchor["id"]])
        db.verify()
        return payload
    finally:
        os.close(fd)
