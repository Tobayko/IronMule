"""Plan the resident copies of a dense W4 table before GGUF qualification.

Each tensor address can retain a tile-order copy until process exit.
Many token counts can share it. The table key is a *shape*, so admitting one
line commits to every matching tensor. Memory predictions include workspace
estimates. They never qualify a configuration or predict a throughput gain.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import os
import re
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

GIB = 1 << 30
TILES = {12: 2304, 14: 3584}  # native/kernels/w4mma.cu T4 and T6
Shape = tuple[int, int, int]


def _positive(*values):
    if any(type(x) is not int or x <= 0 for x in values):
        raise ValueError("invalid W4 memory geometry")


@dataclass(frozen=True)
class Dense:
    model_bytes: int
    layers: int
    heads: int
    kv_heads: int
    key: int
    value: int
    embedding: int
    ffn: int
    vocabulary: int
    copies: tuple[tuple[Shape, int], ...]

    def __post_init__(self):
        _positive(
            self.model_bytes,
            self.layers,
            self.heads,
            self.kv_heads,
            self.key,
            self.value,
            self.embedding,
            self.ffn,
            self.vocabulary,
        )
        if (
            self.heads % self.kv_heads
            or not self.copies
            or len(dict(self.copies)) != len(self.copies)
        ):
            raise ValueError("inconsistent dense layout")
        for (code, n, k), count in self.copies:
            _positive(code, n, k, count)
            if code not in TILES or k % 256:
                raise ValueError("unsupported W4 matrix")

    def budgets(self):
        return {
            (code, n, k): count * ((n + 15) // 16) * (k // 256) * TILES[code]
            for (code, n, k), count in self.copies
        }

    def kv(self, ctx, width, element):
        _positive(ctx, width, element)
        padded = ((ctx + 255) // 256) * 256
        return (
            padded
            * width
            * self.layers
            * self.kv_heads
            * (self.key + self.value)
            * element
        )

    def scratch(self, ctx, width, physical):
        """Conditional peak scratch across split and unified native contexts.

        A split attention score matrix is bounded per sequence. A unified
        context uses at most the ordinary 512-row micro-batch but can attend
        the whole pool. Allow FP32 logits and intermediate activations.
        Allocator and CUDA context costs also need the engine's own reserve.
        """
        _positive(ctx, width, physical)
        padded = ((ctx + 255) // 256) * 256
        rows = max(512, physical)
        scores = self.heads * padded * max(rows, width * 512)
        activations = rows * (self.vocabulary + 2 * self.ffn + 4 * self.embedding)
        return 4 * (scores + activations)


def describe(reader, model_bytes):
    """Use only the GGUF metadata and tensor directory. No matrix reads."""

    def value(key):
        return reader.fields[key].contents()

    arch = value("general.architecture")
    if (
        arch not in {"qwen3", "qwen2", "llama"}
        or f"{arch}.expert_count" in reader.fields
    ):
        raise ValueError("outside the dense W4 memory model")

    def meta(key):
        return value(f"{arch}.{key}")

    heads = meta("attention.head_count")
    embedding = meta("embedding_length")
    _positive(heads, embedding)
    if f"{arch}.attention.key_length" in reader.fields:
        key = meta("attention.key_length")
    elif embedding % heads == 0:
        key = embedding // heads
    else:
        raise ValueError("missing attention size")
    val = (
        meta("attention.value_length")
        if f"{arch}.attention.value_length" in reader.fields
        else key
    )
    shapes = Counter()
    vocab = set()
    for t in reader.tensors:
        if len(t.shape) > 2:
            raise ValueError("non-dense tensor")
        if len(t.shape) != 2:
            continue
        k, n = map(int, t.shape)
        if t.name in {"token_embd.weight", "output.weight"}:
            vocab.add(n)
        code = int(t.tensor_type)
        if code in TILES:
            shapes[code, n, k] += 1
    if len(vocab) != 1:
        raise ValueError("unknown or conflicting vocabulary")
    return Dense(
        model_bytes,
        meta("block_count"),
        heads,
        meta("attention.head_count_kv"),
        key,
        val,
        embedding,
        meta("feed_forward_length"),
        vocab.pop(),
        tuple(sorted(shapes.items())),
    )


def read_model(path):
    # The same reader and optional bindings as the existing W4 calibrator.
    directory = (
        Path(os.environ.get("IRONMULE_GGML_BINDINGS", ""))
        / "vendor"
        / "llama.cpp"
        / "gguf-py"
    )
    if directory.exists() and str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    import gguf

    return describe(gguf.GGUFReader(str(path)), Path(path).stat().st_size)


def confirm_measurements(record, *, limit):
    """Prove each dispatch winner was measured in all three calibration rounds.

    The record hash covers serialization, not the numerical admission rule.
    Check this independently even if a stale summary was written with a new hash.
    """
    if record.get("error_bound") != limit or not record["entries"]:
        raise ValueError("unrecognised W4 calibration policy")

    def key(row):
        fields = tuple(
            row[name] for name in ("type", "N", "K", "B", "variant", "ksplit")
        )
        if any(type(n) is not int for n in fields):
            raise ValueError("invalid W4 dispatch key")
        return fields

    def admissible(row):
        time, error = row["us"], row["rel_err"]
        return (
            type(row["rc"]) is int
            and row["rc"] == 0
            and type(time) in (float, int)
            and math.isfinite(time)
            and time > 0
            and type(error) in (float, int)
            and 0 <= error <= limit
        )

    winners = {key(e) for e in record["entries"]}
    if len({k[:4] for k in winners}) != len(record["entries"]):
        raise ValueError("duplicate W4 dispatch")
    samples = {k: [] for k in winners}
    for measured in record["measured"]:
        selected = samples.get(key(measured))
        if selected is not None:
            selected.append(measured)
    for entry in record["entries"]:
        rows = samples[key(entry)]
        if (
            len(rows) != 3
            or not admissible(entry)
            or not all(
                type(r["round"]) is int and r["round"] == i and admissible(r)
                for i, r in enumerate(rows)
            )
            or sorted(r["us"] for r in rows)[1] != entry["us"]
            or max(r["rel_err"] for r in rows) != entry["rel_err"]
        ):
            raise ValueError("unconfirmed W4 dispatch")


def _rows(raw, budgets):
    if not raw or len(raw) > 1 << 20 or not raw.endswith(b"\n"):
        raise ValueError("missing or truncated dispatch table")
    seen = set()
    lines = []
    for line in raw.splitlines(keepends=True):
        if not re.fullmatch(rb"[0-9]{1,9}(?: [0-9]{1,9}){5}\n", line):
            raise ValueError("noncanonical dispatch line")
        code, n, k, b, _, split = map(int, line.split())
        shape = (code, n, k)
        if shape not in budgets or not 1 <= b <= 32 or split < 1 or (shape, b) in seen:
            raise ValueError("unknown or duplicate W4 dispatch")
        seen.add((shape, b))
        lines.append((shape, line))
    return lines


def _select(shapes, budgets, allowance):
    """Maximize covered weight bytes, with a deterministic tie break.

    This is a feasibility heuristic. No new shape, width or kernel is added.
    """
    if sum(budgets[s] for s in shapes) <= allowance:
        return shapes
    if len(shapes) > 16:
        raise ValueError("unbounded shape search")
    best = ()
    high = 0
    for size in range(1, len(shapes)):
        for group in itertools.combinations(shapes, size):
            resident = sum(budgets[s] for s in group)
            if high < resident <= allowance:
                high = resident
                best = group
    return best


@dataclass(frozen=True)
class Plan:
    dispatch: bytes
    physical: int
    max_width: int
    repack: int
    workspace: int
    record: dict

    @property
    def extra_bytes(self):
        return self.repack + self.workspace


def repeatable_capacity(free, total):
    """Use one device-local capacity across restarts or decline the study.

    A nominally idle A40 crossed a GiB boundary between launches. Leave
    two complete buckets outside the existing allocator and KV reserves.
    The actual observation never grants more room than the fixed budget.
    """
    _positive(free, total)
    budget = (total // GIB - 2) * GIB
    if budget <= 0 or not budget <= free <= total:
        raise ValueError("insufficient free memory for repeatable W4")
    return budget


def plan(model, table, *, free, total, context, width, physical, max_width=64, extra=0):
    """Reserve the largest tuning KV format and at least one width doubling.

    The ordinary width selector still uses the measured cell size and
    its own reserve. Round available memory down to reduce plan churn.
    """
    _positive(free, total, context, width, physical, max_width)
    if free > total or type(extra) is not int or extra < 0:
        raise ValueError("invalid CUDA memory reading")
    budgets = model.budgets()
    lines = _rows(table, budgets)
    shapes = tuple(sorted({s for s, _ in lines}))
    all_bytes = sum(budgets[s] for s in shapes)
    reserve = max(3 * GIB // 2, total // 10)
    capacity = (free // GIB) * GIB - reserve - model.model_bytes - extra
    target = max(width, min(max_width, 2 * width))
    kv = max(model.kv(context, width, 4), model.kv(context, target, 2))
    peak = model.scratch(context, target, physical)
    original = all_bytes + kv + peak
    micro = physical if original <= capacity else min(512, physical)
    work = model.scratch(context, target, micro)
    chosen = _select(shapes, budgets, capacity - work - kv)
    resident = sum(budgets[s] for s in chosen)
    reduced = b"".join(line for s, line in lines if s in chosen)
    limit = min(target, max_width)
    for count in (8, 16, 32, 64):
        if limit < count <= max_width:
            estimated = model.scratch(context, count, micro)
            if resident + estimated + model.kv(context, count, 2) <= capacity:
                limit, work = count, estimated
    mode = (
        "stock"
        if not reduced
        else "partial"
        if reduced != table
        else "bounded"
        if physical != micro
        else "full"
    )
    record = {
        "schema": "ironmule.w4-memory/1",
        "mode": mode,
        "free_bucket": free // GIB * GIB,
        "total": total,
        "reserve": reserve,
        "model": model.model_bytes,
        "other": extra,
        "context": context,
        "gate_width": width,
        "kv": kv,
        "initial_workspace": peak,
        "initial_repack": all_bytes,
        "workspace": work,
        "repack": resident,
        "initial_shapes": len(shapes),
        "retained_shapes": len(chosen),
        "initial_physical": physical,
        "physical": micro,
        "width_limit": limit,
        "source_sha256": hashlib.sha256(table).hexdigest(),
        "selection_sha256": hashlib.sha256(reduced).hexdigest() if reduced else None,
    }
    return Plan(reduced, micro, limit, resident, work, record)


def install(directory, plan):
    """Publish a content-addressed, read-only table without replacing its parent."""
    data = plan.dispatch
    digest = hashlib.sha256(data).hexdigest()
    if not data or digest != plan.record["selection_sha256"]:
        raise ValueError("unbound selection")
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("invalid W4 state directory")
    path = directory / (digest + ".table")
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fchmod(handle.fileno(), 0o400)
            os.fsync(handle.fileno())
            try:
                os.link(temp, path)
            except FileExistsError:
                pass
        finally:
            temp.unlink(missing_ok=True)
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != len(data)
        or path.read_bytes() != data
    ):
        raise ValueError("corrupt W4 selection")
    return path
