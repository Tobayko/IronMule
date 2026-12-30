"""Bound the effect of replacing only the companion of a forced CPU sequence."""

import ctypes as C
import json
import os
import subprocess
import sys
from contextlib import closing
from unittest.mock import patch

import numpy as np

from ironmule._experience_store import encode, sha

from . import dream_route_recovery as recovery
from .dream_match import need

c, p = recovery.c, recovery.p
trace = c.trace
RULE = "afd44008cf57754dc75341f52739b2b6f1d5e70fa380d7e8d1d20d25b7b9ecae"
CELLS = ("original", "prompt", "tokens", "both")
POINTS = ("l_out-2", "attn_norm-3", "attn_residual-3", "attn_post_norm-3")


class Tap(trace.Tap):
    def start(self):
        super().start()
        self.snap = {}

    def capture(self, ptr, ask, user):
        if self.active and self.error is None:
            try:
                name = self.lib.ggml_get_name(ptr).decode()
                if name in POINTS[:-1]:
                    if ask:
                        return True
                    t = C.cast(ptr, trace.Pointer).contents
                    need(
                        t.kind == 0
                        and tuple(t.ne) == (2048, 2, 1, 1)
                        and t.nb[0] == 4
                        and t.data
                        and t.data == self.lib.ggml_get_data(ptr)
                        and name not in self.snap,
                        "tap structure",
                    )
                    self.snap[name] = np.frombuffer(
                        C.string_at(t.data, 8192), dtype="<f4"
                    )
                    return True
            except BaseException as err:  # noqa: BLE001 - caught at C boundary and rethrown at finish
                self.error = err
                return False
        return super().capture(ptr, ask, user)

    def finish(self):
        result = super().finish()
        self.snap[POINTS[-1]] = self.layers[-1]["attn_post_norm"][0]
        need(tuple(self.snap) == POINTS, "missing attention boundary")
        return result


def compare(current, ref):
    need(
        current.keys() == ref.keys()
        and all(np.isfinite(v).all() for v in current.values()),
        "point alignment",
    )
    return {
        k: {
            "sha256": sha(v.tobytes()),
            "changed": int(np.count_nonzero(v.view("<u4") != ref[k].view("<u4"))),
            "max_abs": float(np.max(np.abs(v.astype(np.float64) - ref[k]))),
        }
        for k, v in current.items()
    }


def run(model, profile, flash):
    c.data.validate(model)
    with closing(trace.GgufTokenizer(str(model))) as tok:
        panel = c.data.inputs(tok, profile)
    need(sha(encode(panel)) == trace.PANEL and type(flash) is bool, "companion panel")
    gg = trace.gg
    lib = gg.bindings()
    tap = Tap(lib)
    make = lib.llama_context_default_params

    def configure():
        params = make()
        params.cb_eval = tap.callback
        return params

    with patch.object(lib, "llama_context_default_params", configure):
        e = gg.GgmlEngine(
            str(model),
            seqs=2,
            seq_ctx=512,
            speculate=False,
            threads=2,
            flash_attn=flash,
            kernel_mask=False,
        )
    results = []
    with closing(e):
        need(
            e.settings["flash_attn"] is flash
            and not e.settings["kv_unified"]
            and not e.gpu_layers
            and e.recurrent
            and e.n_vocab == 248320,
            "different context",
        )
        for seed, key, x, y in panel:
            if key != "copy2":
                continue
            base = {}
            for pos, cell in enumerate(CELLS + CELLS[::-1]):
                prompts = [x[0], x[int(cell not in ("prompt", "both"))]]
                answers = [y[0], y[int(cell not in ("tokens", "both"))]]
                for i, _, layers in trace.wave(e, tap, prompts, answers, 2):
                    ptr = e.L.llama_get_logits_ith(e.ctx, 0)
                    vec = np.ctypeslib.as_array(ptr, shape=(e.n_vocab,)).copy()
                    current = {**tap.snap, "logits": vec}
                    if not pos:
                        base[i] = current
                    results.append(
                        {
                            "seed": seed,
                            "step": i,
                            "condition": cell,
                            "placement": pos,
                            "ids": [v["ids"][0] for v, _ in layers],
                            "argmax_same": bool(
                                vec.argmax() == base[i]["logits"].argmax()
                            ),
                            "points": compare(current, base[i]),
                        }
                    )
    trace.loaded(lib)
    return results


def plan(db):
    last = p.plan.record(db, "repack_result")
    proof = p.plan.record(db, "route_evidence")
    need(
        last and last["payload"]["original_veto_retained"] and proof,
        "missing numerical review",
    )
    raw = [db.read_artifact(proof["id"], k + ".json") for k in ("observe", "swap")]
    samples, rev = map(json.loads, raw)
    index = {(s["seed"], s["step"]): s for s in samples if s["wave"] == "copy2"}
    failures = []
    for d in rev:
        if d["wave"] != "duplicate":
            continue
        row = index[d["seed"], d["step"]]
        for j, (a, b) in enumerate(zip(d["layers"], row["layers"], strict=True)):
            if a["stages"]["attn_post_norm"][0] != b["stages"]["attn_post_norm"][0]:
                failures.append([d["seed"], d["step"], j])
                break
    need(
        failures == [[s, i, 3] for s in c.data.SEEDS for i in range(2)],
        "no registered anomaly",
    )
    fixed = {
        "scope": p.scope("route_companion", "route_trace", "route_data"),
        "parent": [sha(r) for r in raw],
        "first_differing_observed_input": failures,
        "rule": RULE,
        "modes": ["flash", "standard"],
        "positions": list(CELLS + CELLS[::-1]),
        "max_workers": 2,
        "gpu": False,
        "time_comparison": False,
        **p.plan.DENY,
    }
    return [last["id"], proof["id"]], fixed, index


def collect(store, model, profile, protocol):
    c.host.old.prior.artifact(protocol, RULE)
    with p.locked(store) as db:
        parents, fixed, _ = plan(db)
        need(not p.plan.record(db, "companion_claim"), "consumed")
        folder = store / "companion"
        folder.mkdir(mode=0o700)
        c.save(folder / "pair-plan.json", encode(fixed) + b"\n")
        p.claim(db, "companion_claim", fixed["scope"], fixed, parents)
        for setting in fixed["modes"]:
            env = {
                k: os.environ[k]
                for k in (
                    "PATH",
                    "TMPDIR",
                    "IRONMULE_GGML_BINDINGS",
                    "LD_LIBRARY_PATH",
                    "LLAMA_CPP_LIB_PATH",
                )
            }
            env.update(
                PYTHONPATH=str(p.ROOT.parent.parent),
                HOME=str(folder),
                CUDA_VISIBLE_DEVICES="-1",
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                PYTHONNOUSERSITE="1",
                IRONMULE_GGML_GPU_LAYERS="0",
                IRONMULE_GGML_PACK="0",
                IRONMULE_PILOT="0",
                IRONMULE_W4="0",
                IRONMULE_KG="0",
                IRONMULE_GGML_REDUCTION_TRIAL="1",
            )
            cmd = [
                sys.executable,
                "-B",
                "-c",
                "from lab.portable_gpu.dream_route_companion import run,encode; from pathlib import Path; import sys; print(encode(run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='flash')).decode())",
                str(model),
                str(profile),
                setting,
            ]
            result = subprocess.run(
                cmd,
                cwd=folder,
                env=env,
                check=True,
                timeout=240,
                stdout=subprocess.PIPE,
            )
            c.save(folder / (setting + ".json"), result.stdout)
