"""Read the pinned 26 December EPYC records from IronMule 0.2.0.

Recover the exact recorded bytes in memory, without a Git checkout or
execution of the old source. The decoder only accepts the named transition.
Live collection and claims still use their full current source digests.
"""

from pathlib import Path

from ironmule._experience_store import sha

from .dream_native_cpu import need

ROOT = Path(__file__).resolve().parents[2]

# Successor, recorded ancestor, reverse splices in descending zero-based
# [start, stop) order, with the original lines where a replacement occurred.
REVISIONS = {
    "ironmule/ggml_engine.py": (
        "360a403d4e76e82d0b2790ab7d14a026788627e697dbf943dbf12ef6085cc05a",
        "5e11160a1667f3b9a9e97871e1d1411da11bc9822278a926ac90d9cd66f78664",
        (
            (3716, 3717,
                b'    try:\n'
                b'        cache.mkdir(parents=True, exist_ok=True)\n'
                b'        import tempfile\n'
                b'\n'
                b'        with tempfile.NamedTemporaryFile(mode="w", dir=cache, delete=False) as handle:\n'
                b'            try:\n'
                b'                json.dump(result, handle, allow_nan=False)\n'
                b'                handle.close()\n'
                b'                os.replace(handle.name, stored)\n'
                b'            finally:\n'
                b'                Path(handle.name).unlink(missing_ok=True)\n'
                b'    except OSError:\n'
                b'        pass\n'
            ),
            (3700, 3701, b'    if model_identity() != original:\n'),
            (3685, 3686, b""),
            (3675, 3676, b""),
            (3667, 3668, b""),
            (3663, 3664, b""),
            (3620, 3622, b""),
            (3617, 3619, b""),
            (3600, 3601, b'    if model_identity() != original:\n'),
            (3596, 3597, b""),
            (3590, 3592, b""),
            (3587, 3588, b""),
            (3558, 3559,
                b'    folder = checkpoint.directory(cache, key=key, snapshot=snapshot, gguf=gguf, text=text,\n'
            ),
            (3549, 3550, b""),
            (3537, 3538, b'        if model_identity() != original:\n'),
            (3511, 3512, b'        if model_identity() != original:\n'),
            (3494, 3495, b""),
            (3489, 3492, b'            if (model_identity() == original and not optional_failed\n'),
            (3487, 3488, b'            kept = json.loads(stored.read_text())\n'),
            (3472, 3483,
                b'    cacheable = _kernel_digest() is not None and (not experimental or bool(_kg5_files()))\n'
            ),
            (3463, 3466, b'    stored = cache / f"{key}.json"\n'),
            (3440, 3449, b""),
            (3436, 3437, b""),
            (3426, 3428,
                b'def gate(snapshot: str, gguf: str, *, cache: Path | None = None, root: Path | None = None) -> dict[str, Any]:\n'
            ),
            (3253, 3258, b""),
            (3214, 3217,
                b'    if kernel is None or _kernel_digest() != kernel:\n'
                b'        return record\n'
                b'    try:\n'
                b'        cache.mkdir(parents=True, exist_ok=True)\n'
                b'        stored.write_text(json.dumps(record))\n'
                b'    except OSError:\n'
                b'        pass\n'
            ),
            (3144, 3147, b""),
            (3137, 3138, b""),
            (3116, 3123,
                b'            cached = json.loads(stored.read_text())\n'
                b'            if fitting_widths(cached["cell_bytes"], seq_ctx, model_bytes, available, total,\n'
                b'                              max_seqs=max_seqs) == cached["fitting"]:\n'
            ),
            (3108, 3115, b'    if kernel is not None and stored.exists():\n'),
            (3101, 3107, b'    stored = cache / f"width-{key}.json"\n'),
        ),
    ),
    "ironmule_product/ggml_bridge.py": (
        "02a318ae14cf4812ddfdaed6f59dc9108736d1df107ea1b0fb5214ded4d301b8",
        "d8d12c3ad7cd1c82b9a26599c07b44f60672cff3ef2bc022eac45e3e47c8b6f6",
        (
            (933, 938, b'            self._engine.close()\n'),
            (890, 892,
                b'        demand = (getattr(getattr(self._engine, "pilot", None), "learning", None) is not None\n'
            ),
            (822, 823, b""),
            (808, 809, b""),
            (753, 755, b""),
            (706, 714,
                b'                if target is not None and target != self._agent.current and not self._run_lock.locked():\n'
                b'                    self._switch(target)\n'
                b'            except Exception:  # noqa: BLE001 - the agent never stops the server; the incumbent keeps serving\n'
                b'                self._agent.pending_switch = None\n'
            ),
            (704, 705, b""),
            (671, 673, b""),
            (669, 670,
                b'        dreamt_at = -1  # dream again only after new traffic: a quiet server spends no CPU on it\n'
            ),
            (665, 667,
                b'        self._agent.switched(name, seconds=elapsed if self._engine.gpu_layers else None)\n'
            ),
            (647, 664,
                b'            self._engine.reconfigure(int(config["seqs"]), config.get("settings") or {})\n'
                b'            self._bind_pilot_learning()\n'
                b'            self._bind_admission_learning()\n'
            ),
            (641, 646, b""),
            (607, 640, b""),
            (605, 606, b'    def _switch(self, name: str) -> None:\n'),
            (555, 556,
                b'        serving = configs[self._agent.current]  # resumed: what this binding learned last time\n'
                b'        wanted = {k: bool(v) for k, v in (serving.get("settings") or {}).items() if v}\n'
                b'        if self._engine.seqs != int(serving["seqs"]) or wanted != {k: v for k, v in self._engine.settings.items() if v}:\n'
            ),
            (547, 549,
                b'        binding = {"gguf": self._gguf_sha256, "machine": machine_key(), "engine": ENGINE_VERSION,\n'
            ),
            (542, 543, b""),
            (518, 528,
                b'        self._start_agent()\n'
                b'        self._bind_pilot_learning()\n'
                b'        self._bind_admission_learning()\n'
            ),
            (471, 473, b""),
            (444, 448, b""),
            (437, 439, b""),
            (11, 12, b""),
        ),
    ),
    "ironmule_product/service.py": (
        "8c3dae82e6e2ec3c5d11939825ac0c9c21c382c61daca3db649504e34727937c",
        "411a9228ab6928377fdd37b79dbe9b2cec691387b00725cf225a6392745a2011",
        (
            (1443, 1445, b""),
            (1399, 1401, b""),
            (1207, 1208, b'                "span_s": (end - start) / 1e9}\n'),
            (1203, 1205, b""),
            (1155, 1156, b""),
            (1147, 1151, b'                    aborted.wait(0.002)\n'),
            (1144, 1145, b""),
            (1056, 1058, b""),
            (1052, 1054,
                b'                             order_values=None if len(row) < 5 else {"limit": row[3], "predicted": row[4]})\n'
            ),
            (1042, 1043, b""),
            (990, 991, b""),
            (368, 375, b""),
            (299, 301, b""),
            (280, 298, b""),
            (116, 118, b""),
            (27, 28,
                b'_IDENTITY_KEYS = ("model_id", "revision", "device", "execution_variant", "sources_sha256", "engine")\n'
            ),
        ),
    ),
    "ironmule_product/worker.py": (
        "fc6a4e6e301eea9531e455d6b293a0ee016bc90041e6abf926fb20cc3ff83707",
        "1c174f12d1d06773d43ba1456aee28dd8e6dd1b527367bd81db2be928b62cfa4",
        (
            (1564, 1565, b""),
            (1558, 1562, b""),
        ),
    ),
    "lab/portable_gpu/dream_stream_study.py": (
        "d8d6318adb21aaeab9b539850bd4e101d910c77a814d572dce2c65b0f4aac653",
        "e2947a93b2fc2960446ab1e90887fd243da2029038ffd91ac42811e8aa336c6b",
        (
            (
                41,
                43,
                b'        and data["source"] == collect.scope()\n        and serial["source"] == collect.ref.scope()\n',
            ),
            (32, 39, b""),
        ),
    ),
    "lab/portable_gpu/dream_barrier_setup.py": (
        "fb93d06886bca393e382460dd4481029c1283d84184f1557eba63308e2e22b76",
        "7580e0a0019a375db700582255c6b6f27a3d93093682594ba3645c59e6c82ae2",
        (
            (117, 118, b'        serial["plan"] == sha(encode(fixed()))\n'),
            (111, 115, b""),
        ),
    ),
}


def scope(current):
    """Reconstruct the original scope. The caller must also check its immutable plan."""
    parent = dict(current)
    for name in current.keys() & REVISIONS.keys():
        successor, original, changes = REVISIONS[name]
        path = ROOT / name
        need(path.resolve() == path, "redirected source")
        raw = path.read_bytes()
        need(current[name] == sha(raw) == successor, "unknown runtime source")
        lines = raw.splitlines(keepends=True)
        for start, stop, old in changes:
            lines[start:stop] = old.splitlines(keepends=True)
        need(sha(b"".join(lines)) == original, "unverified runtime ancestor")
        parent[name] = original
    return parent
