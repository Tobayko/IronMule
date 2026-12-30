"""Read the pinned 26 December EPYC records across the W4 and cache updates.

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
        "3e7dc318ac424708a67220f1a547a3f93b95a713753252aa7a492b1d28eae2f7",
        "5e11160a1667f3b9a9e97871e1d1411da11bc9822278a926ac90d9cd66f78664",
        (
            (3692, 3693,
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
            (3676, 3677, b'    if model_identity() != original:\n'),
            (3584, 3585, b'    if model_identity() != original:\n'),
            (3546, 3547, b'    folder = checkpoint.directory(cache, key=key, snapshot=snapshot, gguf=gguf, text=text,\n'),
            (3526, 3527, b'        if model_identity() != original:\n'),
            (3500, 3501, b'        if model_identity() != original:\n'),
            (3479, 3482, b'            if (model_identity() == original and not optional_failed\n'),
            (3477, 3478, b'            kept = json.loads(stored.read_text())\n'),
            (3462, 3473, b'    cacheable = _kernel_digest() is not None and (not experimental or bool(_kg5_files()))\n'),
            (3453, 3456, b'    stored = cache / f"{key}.json"\n'),
            (3435, 3436, b''),
            (3253, 3258, b''),
            (3214, 3217,
                b'    if kernel is None or _kernel_digest() != kernel:\n'
                b'        return record\n'
                b'    try:\n'
                b'        cache.mkdir(parents=True, exist_ok=True)\n'
                b'        stored.write_text(json.dumps(record))\n'
                b'    except OSError:\n'
                b'        pass\n'
            ),
            (3144, 3147, b''),
            (3137, 3138, b''),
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
        "e4168fa82dc245ed379f16a63e4e7a214c113fa9412cb13289f69844a20ab897",
        "d8d12c3ad7cd1c82b9a26599c07b44f60672cff3ef2bc022eac45e3e47c8b6f6",
        ((683, 685, b""), (468, 470, b""), (441, 445, b"")),
    ),
    "ironmule_product/service.py": (
        "173ca208578234b4710bba880cd02f57a81696e4a962f9169bf691bdfd122f92",
        "411a9228ab6928377fdd37b79dbe9b2cec691387b00725cf225a6392745a2011",
        ((278, 296, b""),),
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
