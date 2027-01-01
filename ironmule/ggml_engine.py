"""GG1: llama.cpp's ggml kernels as a CPU engine, with IronMule's scheduling and learned speculation (BACKLOG GG).

The GGUF is served in process through `llama-cpp-python`'s ctypes bindings: one context of `SEQS` sequences of
`SEQ_CTX` tokens; up to `SEQS` requests in flight, each in its own sequence, and a request that arrives while others
run takes a free sequence at the next step. Each step is one decode call carrying every active request's last token
and the drafts `StepPolicy` (policy version 3) gives it, copied from the request's own prompt and answer and verified
in the same call; a request keeps its drafts up to the first that differs from the model's argmax, plus that argmax,
and the rejected positions are removed from its sequence. On ggml a decode of several positions takes another kernel
path than one position, so speculation can change answers slightly (GG0): it serves only behind `gate`, the owner's
condition (BACKLOG GG, 2026-11-10).

The bindings come from an installed `llama-cpp-python`, or from a directory named in `IRONMULE_GGML_BINDINGS` with
the built library in `LLAMA_CPP_LIB_PATH`; nothing here installs anything.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import stat
import sys
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Sequence

from ironmule_devices import bindings, ggml_devices

SEQS, SEQ_CTX, MAX_ROWS = 8, 2048, 16


def _usable_cores() -> int:
    from .pilot import usable_cores

    return usable_cores()


# PI1 (2026-11-14): every core this process may use (affinity and cgroup quota), not a fixed 4; IRONMULE_GGML_THREADS
# sets a number. The Pilot then chooses how many of them a step uses.
THREADS = int(os.environ.get("IRONMULE_GGML_THREADS") or _usable_cores())
# ROW1 (2026-11-12): sequences and per-sequence context can be raised for a run, e.g. 32 requests in one batch
SEQS = int(os.environ.get("IRONMULE_GGML_SEQS", SEQS))
SEQ_CTX = int(os.environ.get("IRONMULE_GGML_SEQ_CTX", SEQ_CTX))
POLL = 50  # llama-server's default busy-wait level
ENGINE_VERSION = 6  # 2 (GG2): warm-up of 8 prompts, staggered prompts; 3 (GG3): llama.cpp's options within 1.005;
# 5 (ST1): a float32 KV cache ranks first in the autotune only 8 % ahead (rank_settings)
# 6: explicit AM1 row status and packed prompt preparation
OPTION_BOUND = 1.005  # GG3 (owner, 2026-11-11): a llama.cpp option serves within NUM1's bound of its default
# Prompt tokens a step may carry beside the running requests' rows (whole prompts, at least one). GG2 used 96, so early
# requests streamed while later prompts waited; ROW1 round 5 (2026-11-12, Qwen3-4B, 32 sequences) measured 7-9 % more
# tokens per second at 16-32 requests when every waiting prompt that fits one call goes in, as llama-server does.
# 0 (the default) means one call's size (the sequence length); a number sets the budget.
PROMPT_BUDGET = int(os.environ.get("IRONMULE_GGML_PROMPT_BUDGET", 0))
PASSED_OVER = 8
DRAFT_GROUP = os.environ.get("IRONMULE_GROUP_DRAFT") == "1"
DRAFT_TAIL = DRAFT_GROUP and os.environ.get("IRONMULE_GROUP_TAIL") == "1"
if DRAFT_TAIL:
    MAX_ROWS = 32  # up to three drafts per stream at width eight, including all gap rows
COLLECTIVE = os.environ.get("IRONMULE_GGML_COLLECTIVE", "1") != "0"  # SP4
# PAD1: measure a step's price by its token count at the start (on GPUs; "1" also on CPUs, "0" never) and fill a step
# with guessed tokens up to a size measured cheaper: llama.cpp's CUDA matmuls switch kernels above 8 tokens, and on a
# T4 a step of 8 rows cost 52 ms against 41 ms for 32 (MG2 v4). Guesses are verified like drafts: answers do not change.
# Only with one unified KV cache: per-sequence caches split a step whose sequences carry different token counts into
# several passes (MG2 v5, 8 requests on a T4: 271 tok/s with the shared pool, 95 per-sequence, 150 per-sequence unpadded).
PAD = os.environ.get("IRONMULE_GGML_PAD", "")
# KVD1 (experiment): llama.cpp's KV defragmentation threshold (0 = off, its default). Every step attends over the cells
# up to the highest one in use, so a pool whose kept and running sequences drift up the cache pays for its holes.
DEFRAG = float(os.environ.get("IRONMULE_GGML_DEFRAG", 0) or 0)
# KVD1 (experiment): the share of the pool's cells that finished sequences may keep as a prefix cache (1 = all, as
# before); beyond it the least recently used go when a request ends, so fewer cells sit in every step's attended range.
KEEP = float(os.environ.get("IRONMULE_GGML_KEEP", 1) or 1)
# KG1 (2026-11-15): a kernel library generated and tuned for this GPU (ironmule/kernel_gen.py), loaded by llama.cpp's
# kg1 hook from IRONMULE_KG_LIB. The engine measures its own step for 1-8 tokens (KG4: and 16 / 24 / 32 for 9-32) with
# the library on and off at startup and keeps it only for the token counts where the step is faster.
KG_LIB = os.environ.get("IRONMULE_KG_LIB", "")
PILOT = os.environ.get("IRONMULE_PILOT", "1") != "0"  # PI1: the decision network, when its weights are present
DRAFT_MAX_RUNNING = int(os.environ.get("IRONMULE_GGML_DRAFT_MAX_RUNNING", 2))  # DM1: it drafts up to this load
DRAFT_SLOTS = int(os.environ.get("IRONMULE_GGML_DRAFT_SLOTS", DRAFT_MAX_RUNNING))  # DM1: its sequences
LLAMA_MAX_SEQ = 64  # llama.cpp's limit on sequence ids in one context (4227c9b)
SHARE_WAIT = 64  # SP1: a prompt waits a step for a fresh one when that one would give it this many more shared tokens
# SD1 (2026-11-23, experiment): on a GPU, IRONMULE_GGML_SD=k gives every running request k drafts of the draft model
# (BatchDrafter) while at most IRONMULE_GGML_SD_MAX_RUNNING requests run; 0 (default) keeps DM1's drafter
SD_K = int(os.environ.get("IRONMULE_GGML_SD", 0) or 0)
SD_MAX_RUNNING = int(os.environ.get("IRONMULE_GGML_SD_MAX_RUNNING", 8))
DRAFT_BUCKET = 200  # DM1: drafts of the draft model (their lengths come from its own stopping rule)
MAX_DRAFT_SLACK = 8  # SP1: cells a running request may take beyond its answer for draft rows (speculation.MAX_DRAFT)  # a waiting request passed over this often by shorter prompts goes first
# ROW1 round 5 (2026-11-12): a finished request's KV stays in its sequence, and a new request takes the free sequence
# whose kept tokens share the longest prefix with its prompt and prefills only the rest, as llama-server's
# `cache_prompt` (its default). The reused positions were computed in another batch, so tokens can differ as on
# llama-server; "0" turns it off.
PREFIX_REUSE = os.environ.get("IRONMULE_GGML_PREFIX_REUSE", "1") != "0"
# MG2 (2026-11-13): a llama.cpp build with a GPU backend (CUDA, Metal, Vulkan, ...) gets every layer offloaded by default;
# IRONMULE_GGML_GPU_LAYERS sets a number (0 keeps the CPU). Several visible GPUs share one model by layers (llama.cpp's
# default); IRONMULE_GGML_SPLIT = layer | row | none chooses llama.cpp's split mode. Serving one model per GPU instead
# (data parallel) is `ironmule serve --gpus all`: a worker per GPU, each seeing only its own.
GPU_LAYERS = os.environ.get("IRONMULE_GGML_GPU_LAYERS")
SPLIT_MODES = {"none": 0, "layer": 1, "row": 2}
SPLIT = os.environ.get("IRONMULE_GGML_SPLIT", "layer")
# PK1 (2026-11-19, experiment): packed prefill on GPUs with one KV stream per sequence. Every prompt that starts in a step
# goes into one native call, in ascending sequence order, so llama.cpp splits it into few rectangular micro-batches
# (all sequences at the shortest remaining length, then the rest) instead of one call per prompt; the step's prompt
# budget becomes PACK_TOKENS. IRONMULE_GGML_UBATCH sets llama.cpp's physical micro-batch (512 by default): larger ones
# give the prompt matmuls more rows per weight read. "1" turns packing on; the agent may choose it per machine.
PACK = os.environ.get("IRONMULE_GGML_PACK", "") == "1"
PACK_TOKENS = int(os.environ.get("IRONMULE_GGML_PACK_TOKENS", 8192))
# PK1: from idle, a packed engine gathers arrivals for up to GATHER_MS (until GATHER_QUIET_MS pass without one), so a
# burst that reaches the server over a few milliseconds is prefilled in one call instead of one prompt first
GATHER_S = float(os.environ.get("IRONMULE_GGML_GATHER_MS", 20)) / 1000
GATHER_QUIET_S = float(os.environ.get("IRONMULE_GGML_GATHER_QUIET_MS", 4)) / 1000
# PK1-B (2026-11-20): once a second request arrives in that window, the arrivals are a burst; the window then waits for
# a longer quiet gap, up to a longer limit. A served A100 burst of 32 HTTP requests reached the engine over about 50 ms:
# with the 4 ms gap two prompts were prefilled first (0.36 s) and the other 30 waited behind them (about 12 % of the
# burst's wall time). A single request still starts after the short gap.
GATHER_BURST_S = float(os.environ.get("IRONMULE_GGML_GATHER_BURST_MS", 150)) / 1000
GATHER_BURST_QUIET_S = float(os.environ.get("IRONMULE_GGML_GATHER_BURST_QUIET_MS", 25)) / 1000
UBATCH = int(os.environ.get("IRONMULE_GGML_UBATCH", 0) or 0)
# Diagnostics: IRONMULE_GGML_TRACE names a file that gets one line per native decode call (monotonic start, seconds,
# rows, sequences, output rows); off by default
TRACE = os.environ.get("IRONMULE_GGML_TRACE", "")


def trace_note(label: str) -> None:
    """A marker line ("# label monotonic") in the IRONMULE_GGML_TRACE file; nothing without it."""
    if TRACE:
        with open(TRACE, "a") as fh:
            fh.write(f"# {label} {time.monotonic():.6f}\n")
# PK2 (2026-11-19): with packing on a CUDA build that has the PK2 patch, the engine measures at its start whether prompt
# matmuls run faster through dequantization + cuBLAS than through llama.cpp's MMQ kernels, and from which row count;
# IRONMULE_CUBLAS_MIN_ROWS fixes the threshold instead (0 = never), IRONMULE_PK2=0 skips the measurement.
PK2_AUTO = os.environ.get("IRONMULE_CUBLAS_MIN_ROWS") is None and os.environ.get("IRONMULE_PK2", "1") != "0"
# W4 (2026-11-19): on a CUDA GPU of compute capability 8.0 or newer, packed engines generate and tune IronMule's W4R
# kernels for this GPU and GGUF (ironmule/w4_kernels.py, cached under IRONMULE_W4_CACHE) and hand them to the kg1 hook,
# unless IRONMULE_KG_LIB names a library; measure_kg then keeps them only for the token counts where the step got
# faster. "0" turns it off. The library repacks a matrix on its first call outside a CUDA graph capture.
W4_AUTO = os.environ.get("IRONMULE_W4", "1") != "0"
W4_CACHE = os.environ.get("IRONMULE_W4_CACHE") or str(Path.home() / ".cache" / "ironmule" / "w4")
CHECK_TEXT = "IronMule checks that the GGUF's tokenizer gives the registered model's token ids: 0123 ÄÖÜ ß -> ok."


def fa1_version() -> int:
    """FA1's version in the loaded ggml CPU library (native/ggml_patches/fa1; 3 = FA1u for several tokens), 0 without it.
    A shared KV pool (SP1) serves only with FA1u: llama.cpp's own CPU attention scans every cell of a unified pool for
    every query (KV1: 1.39 s a step instead of 0.43 s)."""
    import ctypes

    try:
        L = bindings()
        folder = Path(L.llama_cpp._lib._name).parent if hasattr(L, "llama_cpp") else Path(os.environ.get("LLAMA_CPP_LIB_PATH", ""))
        lib = ctypes.CDLL(str(next(folder.glob("libggml-cpu.so*"))))
        return int(lib.ironmule_fa1_version())
    except Exception:  # noqa: BLE001 - no library, no symbol: a stock build
        return 0


def am1_function(L: Any) -> Any:
    from .ggml_argmax import load

    return load(L)


def pk2_set_min_rows(rows: int) -> int | None:
    """PK2: route quantized matmuls with at least `rows` prompt rows through dequantization + cuBLAS (0 = llama.cpp's
    own kernels). Returns the previous threshold, or None where the loaded CUDA library lacks the PK2 patch."""
    import ctypes

    try:
        L = bindings()
        folder = Path(L.llama_cpp._lib._name).parent if hasattr(L, "llama_cpp") else Path(os.environ.get("LLAMA_CPP_LIB_PATH", ""))
        fn = ctypes.CDLL(str(next(folder.glob("libggml-cuda.so*")))).ironmule_pk2_set_min_rows
    except Exception:  # noqa: BLE001 - no CUDA library or a build without PK2
        return None
    fn.argtypes, fn.restype = [ctypes.c_long], ctypes.c_long
    return int(fn(int(rows)))


def gpu_offload(L: Any | None = None) -> bool:
    """Whether the loaded llama.cpp library has a GPU backend to offload layers to."""
    try:
        L = L or bindings()
        return bool(ggml_devices(L))
    except Exception:  # noqa: BLE001 - no library, no GPU
        return False


def cuda_kernel_device(L: Any | None = None) -> bool:
    """KG1/KG5 target a single CUDA GPU. Other registered providers retain their own kernels."""
    devices = ggml_devices(L)
    return len(devices) == 1 and devices[0]["provider"] == "cuda"


def _draft_group(policy, offers, remaining: Sequence[int], prices: dict[int, float]) -> int:
    """Choose a uniform draft depth from measured GPU costs and observed acceptance.

    Split KV needs equal row counts per consecutive stream. The throughput estimate weights
    progress on the longest outstanding responses and across the whole batch equally.
    Empty offers contribute no expected gain, even if a filler happens to be accepted.
    """
    width = len(offers)
    largest = max(remaining)
    if not prices.get(width) or not any(tokens for tokens, _ in offers):
        return 0
    limit = min(3, policy.rows // width - 1, min(remaining) - 1)
    if limit <= 0:
        return 0
    rates = [policy.acceptance(bucket) if tokens else 0. for tokens, bucket in offers]
    best, target = 0, 1.03 / prices[width]
    gain = [0.] * width
    for extra in range(1, limit + 1):
        cost = prices.get(width * (1 + extra))
        if not cost:
            continue
        for i, (tokens, _) in enumerate(offers):
            if len(tokens) >= extra:
                gain[i] += rates[i] ** extra
        longest = [g for g, left in zip(gain, remaining, strict=True) if left == largest]
        progress = 1. + 0.5 * (sum(longest) / len(longest) + sum(gain) / width)
        if progress / cost > target:
            best, target = extra, progress / cost
    return best


def kg_token_mask(counts: Sequence[int]) -> int:
    """The measured 16, 24 and 32 each represent one complete eight-token tile group."""
    if any(type(n) is not int or n not in (*range(1, 9), 16, 24, 32) for n in counts) or len(set(counts)) != len(counts):
        raise ValueError("invalid measured kernel widths")
    return sum(1 << (u - 1) for t in counts for u in ((t,) if t <= 8 else range(t - 7, t + 1)))


def pad_table(prices: dict[int, float], margin: float = 0.95) -> dict[int, int]:
    """PAD1: for each measured token count, the larger one to fill a step to when it was measured at least 5 % cheaper
    (the cheapest; the smaller of equally cheap ones)."""
    pad = {}
    for t in prices:
        best = min((m for m in prices if m >= t), key=lambda m: (prices[m], m))
        if best > t and prices[best] < margin * prices[t]:
            pad[t] = best
    return pad


def gpu_layers(L: Any | None = None) -> int:
    """Layers to offload: IRONMULE_GGML_GPU_LAYERS, else all (-1 means every layer to llama.cpp) where a GPU backend is."""
    if GPU_LAYERS is not None:
        requested = int(GPU_LAYERS)
        if requested < -1:
            raise ValueError("IRONMULE_GGML_GPU_LAYERS must be -1 (all layers) or a nonnegative count")
        if requested and not gpu_offload(L):
            raise ValueError("IRONMULE_GGML_GPU_LAYERS requested offload but GGML registered no GPU")
        return 999 if requested == -1 else requested
    return 999 if gpu_offload(L) else 0


def available() -> str | None:
    """Why this machine cannot serve the ggml engine, or None."""
    try:
        bindings()
    except Exception as exc:  # noqa: BLE001 - a missing or broken library is a reason, not a crash
        return f"llama.cpp's bindings are not available ({type(exc).__name__}: {exc})"[:300]
    return None


def _file_identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _hash_contents(path: str, identity=None) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        if identity is not None and _file_identity(os.fstat(handle.fileno())) != identity:
            raise OSError("file changed before SHA-256 verification")
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
        if identity is not None and _file_identity(os.fstat(handle.fileno())) != identity:
            raise OSError("file changed during SHA-256 verification")
    return digest.hexdigest()


_cached_file_hash = lru_cache(maxsize=32)(_hash_contents)


def file_sha256(path: str) -> str:
    """Reuse a verified large regular file within this process while its identity is stable."""
    path = os.path.abspath(path)
    st = os.stat(path)
    if st.st_size < 1 << 20 or not stat.S_ISREG(st.st_mode):
        return _hash_contents(path)
    identity = _file_identity(st)
    digest = _cached_file_hash(path, identity)
    if _file_identity(os.stat(path)) != identity:
        raise OSError("file changed during SHA-256 verification")
    return digest


@dataclass
class Job:
    """One request: its prompt ids, limit, a callback for each token and an optional cancel predicate."""

    ids: list[int]
    limit: int
    emit: Callable[[int], None] | None = None
    cancelled: Callable[[], bool] | None = None
    tokens: list[int] = field(default_factory=list)
    reason: str | None = None
    reused: int = 0  # prompt tokens the sequence's kept KV already held (prefix reuse)
    first_ns: int = 0
    finished_ns: int = 0
    passed_over: int = 0
    context: Any = None  # speculation.NgramIndex over ids + tokens, kept up to date by the engine

    early_token: int | None = field(default=None, init=False)  # delivered while later native micro-batches run
    hardware_probe: bool = False  # measured device work, excluded from foreground arrival and admission histories

    def full_context(self) -> list[int]:
        """ids + tokens, grown by the new tokens only (the engine's per-step view of a request's context)."""
        if self.context is None:
            from .speculation import NgramIndex

            self.context = NgramIndex(self.ids)
        self.context.follow(self.tokens)
        return self.context.tokens


class _PrefixTrie:
    """The sequences of a SharedPool by the tokens their cells hold, one node per token: the longest prefix any sequence
    shares with a prompt is a walk down the prompt (one dict lookup per token), not a scan of every sequence. A node
    knows the sequences that pass through it; ties go to the sequence that entered the pool first, as the scan's did."""

    __slots__ = ("root", "paths", "order", "_next")

    def __init__(self) -> None:
        self.root: list = [{}, set(), None, None]  # children, sequences, parent, token
        self.paths: dict[int, list[list]] = {}
        self.order: dict[int, int] = {}
        self._next = 0

    def add(self, seq: int) -> None:
        self.paths[seq] = []
        self.order[seq] = self._next
        self._next += 1

    def extend(self, seq: int, tokens: Sequence[int]) -> None:
        path = self.paths[seq]
        node = path[-1] if path else self.root
        for token in tokens:
            child = node[0].get(token)
            if child is None:
                child = [{}, set(), node, token]
                node[0][token] = child
            child[1].add(seq)
            path.append(child)
            node = child

    def truncate(self, seq: int, n: int) -> None:
        path = self.paths[seq]
        for node in reversed(path[n:]):
            node[1].discard(seq)
            if not node[1]:  # no sequence passes here, so none below either
                del node[2][0][node[3]]
        del path[n:]

    def remove(self, seq: int) -> None:
        if seq in self.paths:
            self.truncate(seq, 0)
            del self.paths[seq]
            del self.order[seq]

    def clear(self) -> None:
        self.root[0].clear()
        self.paths.clear()
        self.order.clear()

    def longest(self, ids: Sequence[int]) -> tuple[int | None, int]:
        """The sequence holding the longest prefix of `ids` (the earliest among equals) and its length."""
        node, depth = self.root, 0
        for token in ids:
            child = node[0].get(token)
            if child is None:
                break
            node, depth = child, depth + 1
        if depth == 0:
            return None, 0
        return min(node[1], key=self.order.__getitem__), depth


class SharedPool:
    """SP1 (2026-11-13): one KV pool for every sequence (llama.cpp's unified cache) whose cells a new request shares with
    any running or finished sequence that holds the same leading tokens, as SGLang's RadixAttention does on a GPU.

    llama.cpp gives every sequence of a split cache its own `seq_ctx` cells, and `llama-server` reuses a slot's own
    prompt only. Here a request copies the longest matching prefix from whichever sequence holds it with
    `llama_memory_seq_cp`, which in a unified cache adds the request to those cells instead of copying them, and
    computes only the rest. Each sequence reserves only its prompt and its answer limit, not `seq_ctx`, so more requests
    fit the same memory. FA1u (native/ggml_patches/fa1) reads a shared block once per step for every sequence that sees
    it. The pool counts cells itself: every position of every sequence is a node with a reference count, shared nodes
    once; a request is admitted when the pool's used cells, every running request's remaining answer limit and its own
    need fit, after finished sequences (kept as a cache) have been evicted least recently used first."""

    def __init__(self, engine: "GgmlEngine", cells: int, cap: int, ids: int, slack: int):
        from collections import OrderedDict

        self.e, self.cells, self.cap, self.slack = engine, cells, cap, slack
        self.keep_cells = int(KEEP * cells) if KEEP < 1 else None  # KVD1: the cells finished sequences may hold
        self.free_ids = list(range(ids))
        self.tokens: dict[int, list[int]] = {}  # sequence -> the tokens its cells hold, from position 0
        self.nodes: dict[int, list[int]] = {}  # sequence -> one node per held position
        self.ref: dict[int, int] = {}  # node -> sequences that hold it; a node is one physical cell
        self.next_node = 0
        self.active: set[int] = set()
        self.reserve: dict[int, int] = {}  # running sequence -> cells it may still take
        self.kept: OrderedDict[int, None] = OrderedDict()  # finished sequences kept as a cache, oldest first
        self.shared_tokens = 0
        self.trie = _PrefixTrie()  # self.tokens by prefix: the longest shared prefix in one walk down a prompt

    @property
    def used(self) -> int:
        return len(self.ref)

    def kept_cells(self) -> int:
        """Cells that only finished sequences hold (the prefix cache)."""
        running = {node for seq in self.active for node in self.nodes.get(seq, [])}
        return self.used - len(running)

    def slots(self) -> int:
        return max(0, self.cap - len(self.active))

    def reset(self) -> None:
        self.free_ids = sorted(set(self.free_ids) | set(self.tokens) | set(self.active))
        self.tokens.clear(); self.nodes.clear(); self.ref.clear(); self.active.clear(); self.reserve.clear()
        self.kept.clear()
        self.trie.clear()

    def longest(self, ids: Sequence[int]) -> tuple[int | None, int]:
        """The sequence holding the longest prefix of `ids` and its length (None, 0 when none shares a token)."""
        return self.trie.longest(ids)

    def _unref(self, nodes: list[int]) -> None:
        for node in nodes:
            count = self.ref[node] - 1
            if count:
                self.ref[node] = count
            else:
                del self.ref[node]

    def _evict(self, spare: int | None) -> bool:
        """Drop the least recently used finished sequence other than `spare`; False when there is none."""
        for seq in self.kept:
            if seq != spare:
                del self.kept[seq]
                self.e.L.llama_memory_seq_rm(self.e.memory, seq, -1, -1)
                self._unref(self.nodes.pop(seq, []))
                self.tokens.pop(seq, None)
                self.trie.remove(seq)
                self.free_ids.append(seq)
                return True
        return False

    def place(self, ids: list[int], limit: int) -> tuple[int, int] | None:
        """A sequence for a new request and how many of its prompt tokens it already holds, or None while it does
        not fit (it waits)."""
        best, match = self.trie.longest(ids) if self.e.prefix_reuse else (None, 0)
        keep = min(match, len(ids) - 1)
        if keep <= 0:
            best, keep = None, 0
        # A legal prompt plus its full answer must fit an otherwise empty pool.
        # Draft verification is already capped at the remaining output limit.
        need = len(ids) - keep + limit + min(self.slack, max(0, self.cells - len(ids) - limit))
        reserved = sum(self.reserve.values())
        while self.used + reserved + need > self.cells:
            # Continuing a kept sequence drops its old suffix. Only its private
            # cells become available, since a running peer may still use the rest.
            if best in self.kept:
                deficit = self.used + reserved + need - self.cells
                nodes = self.nodes[best]
                if len(nodes) - keep >= deficit and sum(self.ref[n] == 1 for n in nodes[keep:]) >= deficit:
                    break
            if not self._evict(best):
                return None
        if best is not None and best in self.kept:  # a finished sequence: continue in it, past the shared prefix
            del self.kept[best]
            seq = best
            if len(self.tokens[seq]) > keep:
                if not self.e.L.llama_memory_seq_rm(self.e.memory, seq, keep, -1):
                    # The backend refused a partial trim. Discard its stale
                    # sequence and reconsider capacity without assuming reuse.
                    self.release(seq, None)
                    return self.place(ids, limit)
                self._unref(self.nodes[seq][keep:])
                del self.nodes[seq][keep:]
                del self.tokens[seq][keep:]
                self.trie.truncate(seq, keep)
        else:
            while not self.free_ids:
                if not self._evict(best):
                    return None
            seq = self.free_ids.pop(0)
            self.tokens[seq], self.nodes[seq] = [], []
            self.trie.add(seq)
            if keep:
                self.e.L.llama_memory_seq_cp(self.e.memory, best, seq, 0, keep)
                shared = self.nodes[best][:keep]
                for node in shared:
                    self.ref[node] += 1
                self.nodes[seq], self.tokens[seq] = list(shared), list(ids[:keep])
                self.trie.extend(seq, ids[:keep])
        self.shared_tokens += keep
        self.active.add(seq)
        self.reserve[seq] = len(ids) - keep + limit + self.slack
        return seq, keep

    def sync(self, seq: int, held: Sequence[int], remaining: int, length: int | None = None) -> None:
        """After a step: `seq`'s cells hold the first `length` tokens of `held` (all of them by default); it may still
        take `remaining` cells. Costs the tokens that changed, not the context."""
        n = len(held) if length is None else length
        nodes, tokens = self.nodes[seq], self.tokens[seq]
        if len(nodes) > n:
            self._unref(nodes[n:])
            del nodes[n:]
            del tokens[n:]
            self.trie.truncate(seq, n)
        new = held[len(nodes):n]
        for token in new:
            self.ref[self.next_node] = 1
            nodes.append(self.next_node)
            tokens.append(token)
            self.next_node += 1
        if new:
            self.trie.extend(seq, new)
        self.reserve[seq] = min(self.cells - n, max(0, remaining) + self.slack)

    def release(self, seq: int, held: list[int] | None) -> None:
        """A request ends: keep its cells as a cache (`held`, the tokens they hold) or free them (None)."""
        self.active.discard(seq)
        self.reserve.pop(seq, None)
        if held is not None and held:
            self.sync(seq, held, 0)
            self.reserve.pop(seq, None)
            self.kept[seq] = None
            if self.keep_cells is not None:  # KVD1: the oldest finished sequences go beyond the budget
                while self.kept_cells() > self.keep_cells and self._evict(None):
                    pass
        else:
            self.e.L.llama_memory_seq_rm(self.e.memory, seq, -1, -1)
            self._unref(self.nodes.pop(seq, []))
            self.tokens.pop(seq, None)
            self.trie.remove(seq)
            self.free_ids.append(seq)

    def summary(self) -> dict[str, Any]:
        return {"cells": self.cells, "used": self.used, "running": len(self.active), "cap": self.cap,
                "kept": len(self.kept), "shared_tokens": self.shared_tokens}


def _recurrent_model(lib, model):
    """Hybrid attention also has sequence state that cannot be trimmed like KV."""
    return any(probe(model) for name in ("llama_model_is_hybrid", "llama_model_is_recurrent")
               if callable(probe := getattr(lib, name, None)))


def _attention_params(lib, params, enabled):
    # ctypes permits assigning unknown attributes. Writing the old bool on a
    # modern context silently leaves native attention set to AUTO.
    if hasattr(params, "flash_attn_type"):
        params.flash_attn_type = (lib.LLAMA_FLASH_ATTN_TYPE_ENABLED if enabled
                                  else lib.LLAMA_FLASH_ATTN_TYPE_DISABLED)
    else:
        params.flash_attn = bool(enabled)


def _short_limit() -> int:
    value = os.environ.get("IRONMULE_MOE_SHORT", "0")
    if value not in ("0", "3", "4") or (value != "0" and os.environ.get("IRONMULE_MOE_TRIPLE") == "1"):
        raise ValueError("invalid or conflicting recurrent prefill widths")
    return int(value)


def _lead_trial() -> int:
    value = os.environ.get("IRONMULE_MOE_LEAD", "0")
    if (value not in ("0", "1", "2", "3")
            or (value != "0" and (_short_limit() or os.environ.get("IRONMULE_MOE_TRIPLE") == "1"))):
        raise ValueError("invalid or conflicting recurrent lead trial")
    if value == "3":
        from .mixed_policy import SPLIT

        if os.environ.get("IRONMULE_MOE_LEAD_PROTOCOL") != SPLIT:
            raise ValueError("unbound shallow recurrent lead trial")
    return int(value)


def _bin_trial() -> bool:
    value = os.environ.get("IRONMULE_MOE_BINS")
    if value is None:
        return False
    if (value != "late-bins-v1" or _lead_trial() or _short_limit()
            or os.environ.get("IRONMULE_MOE_TRIPLE", "0") != "0"):
        raise ValueError("invalid or conflicting recurrent late-bin trial")
    return True


def _cohort_trial() -> int:
    value = os.environ.get("IRONMULE_MOE_COHORT")
    if value is None:
        return 0
    if (value not in ("5", "6", "7", "8") or _bin_trial() or _lead_trial() or _short_limit()
            or os.environ.get("IRONMULE_MOE_TRIPLE", "0") != "0"):
        raise ValueError("invalid or conflicting recurrent cohort trial")
    return int(value)


def _join_trial() -> bool:
    value = os.environ.get("IRONMULE_MOE_JOIN")
    if value is None:
        return False
    if (value != "1" or _cohort_trial() or _bin_trial() or _lead_trial() or _short_limit()
            or os.environ.get("IRONMULE_MOE_TRIPLE", "0") != "0"):
        raise ValueError("invalid or conflicting recurrent join trial")
    return True


def _odd_trial() -> bool:
    value = os.environ.get("IRONMULE_MOE_ODD")
    if value is None:
        return False
    if (value != "1" or _join_trial() or _cohort_trial() or _bin_trial() or _lead_trial() or _short_limit()
            or os.environ.get("IRONMULE_MOE_TRIPLE", "0") != "0"
            or os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") != "1"
            or os.environ.get("IRONMULE_GGML_PREFILL_BATCH") != "1"):
        raise ValueError("invalid or conflicting recurrent odd triple trial")
    return True


def _late_pair_trial() -> bool:
    value = os.environ.get("IRONMULE_MOE_LATE_PAIR")
    if value is None:
        return False

    from . import wave_policy

    if (value != wave_policy.LATE_PAIR
            or any(os.environ.get(key) != expected for key, expected in {
                "IRONMULE_ARGMAX": "1", "IRONMULE_GGML_REDUCTION_TRIAL": "1",
                "IRONMULE_GGML_PREFILL_BATCH": "1", "IRONMULE_MOE_BURST": "1",
                "IRONMULE_MOE_GATHER": "0", "IRONMULE_MOE_TRIPLE": "0",
            }.items())
            or os.environ.get("IRONMULE_MOE_ORDERED", "0") != "0"
            or _lead_trial() or _short_limit()
            or any(key in os.environ for key in ("IRONMULE_MOE_COHORT", "IRONMULE_MOE_JOIN", "IRONMULE_MOE_ODD"))):
        raise ValueError("invalid or unbound recurrent late pair trial")
    return True


def _handoff_trial() -> bool:
    value = os.environ.get("IRONMULE_MOE_HANDOFF")
    if value is None:
        return False
    if (value != "cold-regroup-v1" or any(os.environ.get(key) != expected for key, expected in {
            "IRONMULE_ARGMAX": "1", "IRONMULE_GGML_REDUCTION_TRIAL": "1",
            "IRONMULE_GGML_PREFILL_BATCH": "1", "IRONMULE_MOE_BURST": "1",
            "IRONMULE_MOE_GATHER": "0", "IRONMULE_MOE_TRIPLE": "0",
            "IRONMULE_MOE_ORDERED": "0",
    }.items()) or _lead_trial() or _short_limit()
            or any("IRONMULE_MOE_" + key in os.environ
                   for key in ("LATE_PAIR", "ODD", "JOIN", "COHORT", "BINS"))):
        raise ValueError("invalid or unbound recurrent cold handoff trial")
    return True


class GgmlEngine:
    recurrent = False
    _recurrent_plan = None
    _verification = None
    observer: Callable[[int, int, int, float], None] | None = None  # AG10: (rows, prompt, kv, seconds) of each step
    prefill_batch = False
    prefill_batch_long = False
    prefill_long_shapes: dict[int, tuple[int, ...]] | None = None
    prefill_long_pairs = prefill_long_quads = 0
    prefill_batch_calls = prefill_batch_prompts = prefill_batch_rows = 0
    pack = False
    pack_calls = pack_prompts = pack_rows = 0
    early_tokens = compact_rows = full_fallback_rows = 0
    _early_prefill = False
    _prompt_batch = None
    _moe_prompt_batch = None
    _moe_ordered = False
    _moe_burst = _moe_triple = False
    _moe_lead = 0
    moe_leads = 0
    _moe_bins = False
    moe_bin_moves = 0
    _moe_cohort = 0
    moe_cohort_deferrals = 0
    _profile_regroup = False
    profile_regroups = 0
    _profile_short = False
    profile_short_steps = 0
    _profile_prefix = False
    profile_prefix_steps = 0
    _moe_join = False
    moe_join_steps = moe_join_early = moe_join_late = 0
    _moe_odd = _moe_late_pair = False
    moe_late_pair_checks = moe_late_pairs = 0
    _moe_handoff = False
    moe_handoff_checks = moe_handoff_initial = moe_handoff_early = 0
    moe_handoff_arrived = moe_handoff_joint = 0
    moe_handoff_events: list[dict[str, Any]] | None = None
    _moe_short = 0
    moe_short_triples = moe_short_quads = 0
    moe_column_calls = moe_ordered_steps = 0
    moe_triples = moe_bursts = 0
    gpu_layers = 0
    kg4_scope = None
    pool: "SharedPool | None" = None
    pilot: Any = None
    pilot_refused: str | None = None
    collective: Any = None
    drafter: Any = None
    draft_refused: str | None = None

    def __init__(self, gguf: str, *, threads: int = THREADS, seqs: int = SEQS, seq_ctx: int = SEQ_CTX,
                 speculate: bool = True, max_rows: int = MAX_ROWS, flash_attn: bool = False,
                 kv_unified: bool = False, kv_f32: bool = False, kv_q8: bool = False, model: Any = None,
                 shared: bool = False, cap: int | None = None, draft_gguf: str | None = None,
                 kernel_mask: bool = True, _recurrent_plan=None):
        import numpy as np

        if _recurrent_plan is not None and (speculate is not False or shared or draft_gguf or kv_unified):
            raise ValueError("use a dedicated split context for recurrent verification")
        self._recurrent_plan = _recurrent_plan
        L = bindings()
        self.L, self.np = L, np
        L.llama_backend_init()
        self._owns_model = model is None  # SEQ1: a width measurement opens several contexts on one loaded model
        self.gpu_layers = gpu_layers(L)  # the same for a context opened on an already loaded model (SEQ1)
        self.w4 = self._attach_w4(gguf) if model is None else {}
        self.prefill_batch = self.gpu_layers > 0 and os.environ.get("IRONMULE_GGML_PREFILL_BATCH") == "1"
        # The long-only mode is dormant until this worker verifies its own measured receipt and holdout.
        self.prefill_batch_long = (bool(self.gpu_layers) and os.environ.get("IRONMULE_GGML_PREFILL_BATCH") == "long-444"
                                  and cuda_kernel_device(L))
        if self.gpu_layers and KG_LIB and not cuda_kernel_device(L):
            raise ValueError("a generated CUDA kernel library needs exactly one GGML CUDA device")
        if model is None:
            mparams = L.llama_model_default_params()
            mparams.n_gpu_layers = self.gpu_layers
            if self.gpu_layers:
                mparams.split_mode = SPLIT_MODES.get(SPLIT, 1)
        self.model = model or L.llama_model_load_from_file(str(gguf).encode(), mparams)
        if not self.model:
            raise ValueError(f"llama.cpp could not load {gguf}")
        self.recurrent = _recurrent_model(L, self.model)
        if self.recurrent and (shared or draft_gguf):
            if self._owns_model:
                L.llama_model_free(self.model)
            raise ValueError("recurrent GGUF models require independent sequences without a draft model")
        self.threads, self.max_rows = threads, max_rows
        # The default recurrent state has no historical snapshots. Never rewind
        # an accepted prefix or roll back rejected speculative tokens.
        self.speculate = speculate and not self.recurrent
        self.prefix_reuse = PREFIX_REUSE and not self.recurrent
        self.prompt_tokens = self.reused_tokens = 0
        self._lock = threading.Lock()
        self.shared = bool(shared)  # SP1: one pool, prefixes shared; `seqs * seq_ctx` cells, up to `cap` running
        self.cap = int(cap or min(LLAMA_MAX_SEQ, 2 * seqs)) if shared else seqs
        context_started = time.perf_counter()
        try:
            self._open(seqs, seq_ctx, flash_attn=flash_attn, kv_unified=kv_unified or self.shared, kv_f32=kv_f32,
                       kv_q8=kv_q8)
        except BaseException:
            if _recurrent_plan is not None:
                self.close()
            raise
        self.steps = 0
        self._warm_up()
        self._argmax_only = self._check_argmax() if self.gpu_layers else None
        self.context_build_s = time.perf_counter() - context_started
        self.kg: dict[str, Any] = {}
        if KG_LIB and os.environ.get("IRONMULE_KG4_SCOPE") == "low-width8":
            from .kg4_scope import Kg4Scope

            try:
                self.kg4_scope, self.kg = Kg4Scope.calibrate(self, gguf, KG_LIB)
            except BaseException:
                self.close()
                raise
        elif KG_LIB and self.gpu_layers and kernel_mask:
            # SD1 (2026-11-23): the library's token-count mask is one per process; a second engine in the same process
            # (a draft model, kernel_mask=False) must not measure and overwrite the served model's mask
            self.kg = self.measure_kg(KG_LIB)
        self.pk2: dict[str, Any] = self.measure_pk2() if PK2_AUTO and getattr(self, "pack", False) else {}
        self.pad_to: dict[int, int] = {}
        self.pad_prices: dict[int, float] = {}
        self.padded = 0
        if self.speculate and PAD != "0" and (self.gpu_layers or PAD == "1") and (
                self.settings.get("kv_unified") or self.gpu_layers):  # PAD3: KV streams on a GPU pad evenly
            self.pad_to = self.measure_padding()
        self.drafter = None
        if draft_gguf and speculate:  # DM1: a small model of the same family drafts, this one verifies
            self.drafter = self._open_drafter(draft_gguf, threads)
        self.pilot = None
        # PI1: the decision network, with this machine's measured step costs; its cost measurement decodes past 256
        # tokens of one sequence, so a context too small for that (SEQ1's KV-size probe opens 256 cells) runs without it
        if PILOT and model is None and seq_ctx >= 512:
            from .pilot import Pilot

            pilot = Pilot(self, self.measure_costs(), max_cap=self.cap if self.pool is not None else self.seqs,
                          gpu=bool(self.gpu_layers))
            self.pilot = pilot if pilot.active else None
            self.pilot_refused = None if pilot.active else pilot.reason

    def _step_prices(self, counts: Any, repeats: int = 5) -> dict[int, float]:
        """Seconds of a step of t tokens of one sequence at positions 64+ (median of `repeats`), for each t in `counts`."""
        bos = max(0, int(self.L.llama_vocab_bos(self.vocab)))
        self._clear()
        self._decode([(bos, j, 0, j == 63) for j in range(64)])
        prices: dict[int, float] = {}
        for t in counts:
            times = []
            for _ in range(repeats + 1):
                started = time.perf_counter()
                self._decode([(bos, 64 + j, 0, True) for j in range(t)])
                times.append(time.perf_counter() - started)
                self.L.llama_memory_seq_rm(self.memory, 0, 64, -1)
            prices[t] = sorted(times[1:])[len(times[1:]) // 2]
        self._clear()
        return prices

    def _check_argmax(self) -> Any:
        """Check sparse output IDs against full logits. For early delivery also test reordered KV streams."""
        self._early_prefill = False
        self._argmax_only = None
        fn = am1_function(self.L)
        if fn is None:
            return None
        bos = max(0, int(self.L.llama_vocab_bos(self.vocab)))
        early = (self.pack and self.seqs >= 2 and fn.subscribe is not None
                 and os.environ.get("IRONMULE_EARLY_PREFILL") == "1")
        lengths = (35, 13) if early else (48,)
        sequences = list(enumerate(lengths))
        trial = os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1"
        if trial and self.recurrent and self.seqs >= 3:
            # Exercise gaps, sparse outputs and native reordering before trusting compact IDs.
            sequences = [(2, 35), (0, 13)]
        rows = [((bos + (j + seq) % 7) % self.n_vocab, j, seq, j % 9 == 8 or j + 1 == length)
                for seq, length in sequences for j in range(length)]
        notified = []
        before = self.compact_rows
        try:
            self._clear()
            full = self._decode(rows)
            self._clear()
            self._argmax_only = fn
            fast = self._decode_once(rows, notify=(lambda i, t: notified.append((i, t))) if early else None)
        except Exception:  # noqa: BLE001 - keep the full logits
            return None
        finally:
            self._argmax_only = None
            self._clear()
        if full != fast or self.compact_rows == before:
            return None
        if trial and self.compact_rows - before != len(full):
            return None
        if early:
            expected = list(zip((i for i, row in enumerate(rows) if row[3]), full, strict=True))
            self._early_prefill = sorted(notified) == expected
        return fn

    def _attach_w4(self, gguf: str) -> dict[str, Any]:
        """W4: this GPU's tuned W4R library for this GGUF (built and measured once, then cached), set as the kg1 hook's
        library before the first native call. {} where it does not apply."""
        global KG_LIB
        if not (W4_AUTO and PACK and self.gpu_layers and not KG_LIB and "IRONMULE_KG_LIB" not in os.environ
                and cuda_kernel_device(self.L)):
            return {}
        try:
            from .w4_kernels import ensure

            got = ensure(str(gguf), Path(W4_CACHE), log=lambda *a, **k: None)
        except Exception as exc:  # noqa: BLE001 - a failed build or measurement leaves llama.cpp's kernels serving
            return {"error": f"{type(exc).__name__}: {exc}"[:200]}
        if got is None:
            return {}
        lib, table = got
        os.environ["IRONMULE_KG_LIB"], os.environ["IRONMULE_W4_TABLE"] = str(lib), str(table)
        KG_LIB = str(lib)
        return {"lib": lib.name, "table": table.name}

    def measure_pk2(self, thresholds: Sequence[int] = (256, 512, 1024), repeats: int = 3) -> dict[str, Any]:
        """PK2: time one packed prompt burst (eight 444-token prompts on eight KV streams, as a busy step carries) with
        llama.cpp's own matmul kernels and with the cuBLAS path from each row threshold on, alternating arms; keep the
        fastest threshold when it is at least 5 % faster and its teacher-forced likelihood on a 512-token chunk stays
        within OPTION_BOUND of the incumbent's. {} where the loaded CUDA library lacks PK2 or there is no GPU."""
        if not self.gpu_layers or not getattr(self, "pack", False) or pk2_set_min_rows(0) is None:
            return {}
        bos = max(0, int(self.L.llama_vocab_bos(self.vocab)))
        ids = self.tokenize(" ".join(f"Site {1000 + j} measured {20 + j % 60} units." for j in range(400)))
        width = min(8, self.seqs)
        length = min(444, self.seq_ctx - 8, max(64, (len(ids) - 1) // width))
        group = [(seq, Job([bos] + ids[seq * length:(seq + 1) * length - 1], 1), 0) for seq in range(width)]

        def burst() -> float:
            self._clear()
            started = time.perf_counter()
            self._pack_prefill(group)
            return time.perf_counter() - started

        arms = (0, *thresholds)
        times: dict[int, list[float]] = {t: [] for t in arms}
        try:
            for t in arms:  # warm each path once (cuBLAS handles, dequantization buffers)
                pk2_set_min_rows(t)
                burst()
            for _ in range(repeats):
                for t in arms:
                    pk2_set_min_rows(t)
                    times[t].append(burst())
            med = {t: sorted(v)[len(v) // 2] for t, v in times.items()}
            # the smallest threshold within 2 % of the fastest: a single prompt of a few hundred rows gains too
            fastest = min(med[t] for t in thresholds)
            best = min(t for t in thresholds if med[t] <= 1.02 * fastest)
            chosen, reason = 0, "llama.cpp's kernels were as fast"
            if med[best] <= 0.95 * med[0]:
                chunk = ids[:min(len(ids), max(513, best + 65), self.seq_ctx - 1)]
                pk2_set_min_rows(0)
                ref = self.chunk_nll(chunk, [bos])
                pk2_set_min_rows(best)
                cand = self.chunk_nll(chunk, [bos])
                ratio = math.exp(cand - ref)
                if ratio <= OPTION_BOUND:
                    chosen, reason = best, f"{med[0] / med[best]:.2f}x a packed burst, likelihood ratio {ratio:.5f}"
                else:
                    reason = f"likelihood ratio {ratio:.5f} above {OPTION_BOUND}"
        finally:
            self._clear()
        pk2_set_min_rows(chosen)
        return {"min_rows": chosen, "reason": reason, "rows": width * length,
                "burst_ms": {str(t): round(1000 * v, 1) for t, v in med.items()}}

    def measure_kg(self, path: str, repeats: int = 7) -> dict[str, Any]:
        """KG1: the step for 1-8 tokens (KG4: and 16, 24, 32) with the generated kernels on and off (alternating, median
        of `repeats`); the library keeps the token counts where it was at least 3 % faster. {} where it is not loaded."""
        import ctypes

        try:
            lib = ctypes.CDLL(path)  # the handle llama.cpp's hook opened: the same mask
            lib.ironmule_kg_set_mask.argtypes = [ctypes.c_uint32]
            lib.ironmule_kg_table.restype = ctypes.c_char_p
        except (OSError, AttributeError) as exc:
            return {"error": f"{type(exc).__name__}: {exc}"[:200]}
        # KG4: 9-32 tokens run the tensor-core kernels of one tile count (8 tokens each) at about one price, so 16, 24
        # and 32 stand for 9-16, 17-24 and 25-32. Q6_K is chosen on its own where the library has a mask for it: the
        # step with Q4_K alone, and with Q4_K and Q6_K, each against the better of the arms without it
        counts = list(range(1, 9)) + [16, 24, 32]
        six = hasattr(lib, "ironmule_kg_set_mask6")
        if six:
            lib.ironmule_kg_set_mask6.argtypes = [ctypes.c_uint32]
        arms = ((0, 0), (0xFFFFFFFF, 0), (0xFFFFFFFF, 0xFFFFFFFF)) if six else ((0, None), (0xFFFFFFFF, None))
        prices: list[dict[int, list[float]]] = [{t: [] for t in counts} for _ in arms]
        for _ in range(repeats):
            for (mask4, mask6), store in zip(arms, prices):
                lib.ironmule_kg_set_mask(mask4)
                if mask6 is not None:
                    lib.ironmule_kg_set_mask6(mask6)
                for t, v in self._step_prices(counts, repeats=1).items():
                    store[t].append(v)
        med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
        off, on = prices[0], prices[1]
        keep = [t for t in counts if med(on[t]) <= 0.97 * med(off[t])]
        keep6 = [t for t in counts if six and med(prices[2][t]) <= 0.97 * min(med(off[t]), med(on[t]))]
        mask = kg_token_mask(keep)
        if six:
            lib.ironmule_kg_set_mask6(kg_token_mask(keep6))
        lib.ironmule_kg_set_mask(mask)
        self._kg_lib = lib
        try:
            entries = len(json.loads(lib.ironmule_kg_table().decode()).get("entries", []))
        except (ValueError, AttributeError):
            entries = None
        out = {"lib": os.path.basename(path), "entries": entries, "tokens_served": keep,
               "step_ms_on": {str(t): round(med(on[t]) * 1000, 2) for t in on},
               "step_ms_off": {str(t): round(med(off[t]) * 1000, 2) for t in off}}
        if six:
            out["q6k_tokens_served"] = keep6
            out["step_ms_q6k"] = {str(t): round(med(prices[2][t]) * 1000, 2) for t in counts}
        return out

    def measure_padding(self, repeats: int = 5) -> dict[int, int]:
        """PAD1: a verify step's seconds for 1 to `max_rows` tokens of one sequence (median of `repeats`), and for each
        token count the larger count to fill it to when that one is measured at least 5 % cheaper."""
        bos = max(0, int(self.L.llama_vocab_bos(self.vocab)))
        self._clear()
        self._decode([(bos, j, 0, j == 63) for j in range(64)])
        prices: dict[int, float] = {}
        for t in range(1, self.max_rows + 1):
            times = []
            for _ in range(repeats + 1):
                started = time.perf_counter()
                self._decode([(bos, 64 + j, 0, True) for j in range(t)])
                times.append(time.perf_counter() - started)
                self.L.llama_memory_seq_rm(self.memory, 0, 64, -1)
            prices[t] = sorted(times[1:])[len(times[1:]) // 2]
        self._clear()
        self.pad_prices = prices
        return pad_table(prices)

    def measure_costs(self) -> dict[str, float]:
        """PI1: what a step costs on this machine, for the Pilot's features (seconds): one row at a 64-token context,
        each further row, 1,000 prompt tokens, 1,000 attended tokens. About a second for a 4B model on a 4-core CPU."""
        bos = max(0, int(self.L.llama_vocab_bos(self.vocab)))
        rows8 = min(8, self.seqs if self.pool is None else LLAMA_MAX_SEQ)

        def median(fn, n=4):
            times = []
            for _ in range(n):
                started = time.perf_counter()
                fn()
                times.append(time.perf_counter() - started)
            return sorted(times)[len(times) // 2]

        self._clear()
        started = time.perf_counter()
        self._decode([(bos, j, 0, j == 255) for j in range(256)])
        prefill_1k = (time.perf_counter() - started) * 1000 / 256
        pos = [256]

        def one_long():
            self._decode([(bos, pos[0], 0, True)])
            pos[0] += 1
        t_long = median(one_long)
        self._clear()
        self._decode([(bos, j, s, j == 63) for s in range(rows8) for j in range(64)])
        pos = [64]

        def one():
            self._decode([(bos, pos[0], 0, True)])
            pos[0] += 1
        t_one = median(one)
        pos8 = [pos[0]]

        def eight():
            self._decode([(bos, pos8[0], s, True) for s in range(rows8)])
            pos8[0] += 1
        for s in range(1, rows8):  # the other sequences to the same position
            for p in range(64, pos[0]):
                self._decode([(bos, p, s, False)])
        t_eight = median(eight)
        self._clear()
        return {"step_one": t_one, "row": max(1e-5, (t_eight - t_one) / max(1, rows8 - 1)),
                "prefill_1k": prefill_1k, "kv_1k": max(1e-5, (t_long - t_one) / 0.192)}

    def _open_drafter(self, gguf: str, threads: int) -> Any:
        """The draft model with `DRAFT_SLOTS` sequences, or None (with the reason in `draft_refused`) where its
        tokenizer is not this model's."""
        from .draft_model import BatchDrafter, Drafter

        sd = SD_K > 0 and bool(self.gpu_layers)  # SD1: one draft per running request, all in one call
        engine = GgmlEngine(gguf, threads=threads, seqs=self.seqs if sd else DRAFT_SLOTS, seq_ctx=self.seq_ctx,
                            speculate=False, flash_attn=True, kernel_mask=False)
        if engine.n_vocab != self.n_vocab or engine.tokenize(CHECK_TEXT) != self.tokenize(CHECK_TEXT):
            engine.close()
            self.draft_refused = "the draft GGUF's tokenizer is not the model's"
            return None
        if sd:
            return BatchDrafter(engine, k=SD_K, max_running=SD_MAX_RUNNING)
        return Drafter(engine, max_running=DRAFT_MAX_RUNNING)

    def _batch_for(self, count: int) -> Any:
        # ctypes' row pointers have no Python bounds. n_batch is the usable
        # limit even when extra native slots were reserved for speculative rows.
        cap = getattr(self, "batch_cap", self.seq_ctx)
        if count > cap:
            raise ValueError(f"{count} decode rows exceed the context batch limit of {cap}")
        self.batch.n_tokens = count
        return self.batch

    def _decode_conf(self, rows: list[tuple[int, int, int, bool]]) -> list[tuple[int, float]]:
        """As `_decode`, but per row that asks for logits its top token and that token's probability."""
        b, np = self._batch_for(len(rows)), self.np
        for i, (token, pos, seq, logits) in enumerate(rows):
            b.token[i], b.pos[i], b.n_seq_id[i], b.logits[i] = token, pos, 1, int(logits)
            b.seq_id[i][0] = seq
        if self.L.llama_decode(self.ctx, b) != 0:
            raise RuntimeError("llama_decode failed")
        out = []
        for i, (_, _, _, logits) in enumerate(rows):
            if logits:
                row = np.ctypeslib.as_array(self.L.llama_get_logits_ith(self.ctx, i), shape=(self.n_vocab,))
                top = int(row.argmax())
                out.append((top, float(1.0 / np.exp(row - row[top]).sum())))
        return out

    def _open(self, seqs: int, seq_ctx: int, *, flash_attn: bool = False, kv_unified: bool = False,
              kv_f32: bool = False, kv_q8: bool = False) -> None:
        """A context of `seqs` sequences of `seq_ctx` tokens on the loaded model, with its batch and thread pool."""
        from .speculation import StepPolicy

        L, threads = self.L, self.threads
        params = L.llama_context_default_params()
        shared = getattr(self, "shared", False)
        ids = LLAMA_MAX_SEQ if shared else seqs  # SP1: running sequences and finished ones kept as a cache
        physical = getattr(self, "_study_ubatch", 512)
        if physical != 512 and not (physical in (1024, 2048) and self.prefill_batch_long and self.gpu_layers
                                    and seqs == 32 and seq_ctx == 2048 and not shared and not kv_unified and flash_attn):
            raise ValueError("larger physical batches require the isolated split-KV long-prompt study")
        self.pack = PACK and bool(self.gpu_layers) and not shared and not kv_unified
        moe_trial = (self.recurrent and bool(self.gpu_layers) and not shared and not kv_unified
                     and os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1")
        paired_trial = moe_trial and not self.pack and not self.prefill_batch_long
        self._moe_short = _short_limit() if paired_trial and self.prefill_batch and not self.prefix_reuse else 0
        self._moe_lead = _lead_trial() if paired_trial and self.prefill_batch and not self.prefix_reuse else 0
        self._moe_bins = paired_trial and self.prefill_batch and not self.prefix_reuse and _bin_trial()
        self._moe_cohort = _cohort_trial() if paired_trial and self.prefill_batch and not self.prefix_reuse else 0
        self._profile_regroup = False  # Opt in separately for each checked context.
        self._profile_short = False
        self._profile_prefix = False
        self._moe_join = paired_trial and self.prefill_batch and not self.prefix_reuse and _join_trial()
        self._moe_odd = _odd_trial() and paired_trial and self.prefill_batch and not self.prefix_reuse
        self._moe_late_pair = (_late_pair_trial() and paired_trial and seqs == 16
                               and self.prefill_batch and not self.prefix_reuse and not self.speculate)
        self._moe_handoff = (_handoff_trial() and paired_trial and seqs == 16
                             and self.prefill_batch and not self.prefix_reuse and not self.speculate)
        logical = seq_ctx
        if self.pack:  # PK1: one call carries a step's prompts; its micro-batch as set (or llama.cpp's 512)
            logical = max(seq_ctx, PACK_TOKENS)
            physical = min(logical, UBATCH or physical)
        params.n_ctx, params.n_batch, params.n_ubatch = seqs * seq_ctx, logical, physical
        params.n_seq_max, params.n_threads, params.n_threads_batch = ids, threads, threads
        _attention_params(L, params, flash_attn)
        params.kv_unified = bool(kv_unified)
        if DEFRAG > 0:  # KVD1: llama.cpp compacts the cache when holes reach this share of its attended range
            params.defrag_thold = DEFRAG
        if kv_f32:  # GG1, second amendment: the KV cache in full precision (GGML_TYPE_F32) instead of f16
            params.type_k = params.type_v = 0
        if kv_q8:  # KV1 (2026-11-13): llama.cpp's 8-bit KV cache (GGML_TYPE_Q8_0, `-ctk q8_0 -ctv q8_0`), half the bytes
            if kv_f32 or not flash_attn:
                raise ValueError("an 8-bit KV cache needs flash attention and excludes kv_f32 (llama.cpp's rule)")
            params.type_k = params.type_v = 8
        if self.gpu_layers:
            params.offload_kqv = True  # the KV cache lives beside the offloaded layers
        self.settings = {"flash_attn": bool(flash_attn), "kv_unified": bool(kv_unified), "kv_f32": bool(kv_f32)}
        if kv_q8:
            self.settings["kv_q8"] = True
        if self._recurrent_plan is not None:
            from .ggml_recurrent import RecurrentVerifier

            self._verification = RecurrentVerifier(self._recurrent_plan, self, params, seqs, kv_unified)
        self.ctx = L.llama_init_from_model(self.model, params)
        if not self.ctx:
            raise ValueError("llama.cpp could not create a context")
        self._threadpool = self._attach_threadpool(threads, POLL)
        self.vocab = L.llama_model_get_vocab(self.model)
        self.n_vocab = L.llama_vocab_n_tokens(self.vocab)
        self.memory = L.llama_get_memory(self.ctx)
        self.seqs, self.seq_ctx = seqs, seq_ctx
        self.admission_ubatch = physical
        self.batch_cap = max(logical, self.max_rows)
        if self._verification is not None:
            self._verification.bind(self)
        self.batch = L.llama_batch_init(self.batch_cap, 0, seqs)
        self._moe_ordered = moe_trial and os.environ.get("IRONMULE_MOE_ORDERED") == "1"
        self._moe_burst = paired_trial and os.environ.get("IRONMULE_MOE_BURST") == "1"
        self._moe_triple = paired_trial and os.environ.get("IRONMULE_MOE_TRIPLE") == "1"
        moe_packed = moe_trial and not TRACE and os.environ.get("IRONMULE_MOE_PACKED") == "1"
        self._moe_prompt_batch = None
        if self.pack or moe_packed:
            from .ggml_batch import PromptBatch

            writer = PromptBatch.create(type(self.batch), self.batch_cap)
            if self.pack:
                self._prompt_batch = writer
            if moe_packed:
                self._moe_prompt_batch = writer
        self.policy = StepPolicy(self.max_rows) if self.speculate else None
        if self.speculate and COLLECTIVE and getattr(self, "collective", None) is None:
            from .speculation import CollectiveIndex

            self.collective = CollectiveIndex()  # SP4: drafts from other requests' answers
        self._free = list(range(seqs))
        self._kept: dict[int, list[int]] = {}  # free sequence -> the tokens its KV still holds (prefix reuse)
        self.pool = SharedPool(self, seqs * seq_ctx, self.cap, ids, MAX_DRAFT_SLACK) if shared else None
        if shared:
            self.settings["shared_prefix"] = True

    def reconfigure(self, seqs: int, settings: dict[str, bool]) -> None:
        """AG10: serve with another width or KV cache on the same loaded model; only between runs (the caller holds the
        run lock). The old context and its KV go; the new one is warmed up as at the start."""
        if self._recurrent_plan is not None:
            raise RuntimeError("recurrent verification requires a fresh context")
        if self.prefill_batch_long:
            self.prefill_batch = False  # the previous receipt and holdout apply only to their original context
            self._study_ubatch = 512
        self.close_context()
        self._open(seqs, self.seq_ctx, **{k: bool(v) for k, v in settings.items() if k in SETTING_KEYS})
        # A split context has one slot per sequence. A shared pool has its own running cap.
        # The Pilot and isolated replay must see the same cap as a freshly opened engine.
        if not self.shared:
            self.cap = self.seqs
        if self.pilot is not None:
            self.pilot.max_cap = self.cap
        self._argmax_only = None
        self._early_prefill = False
        self._warm_up()
        if self.gpu_layers:
            self._argmax_only = self._check_argmax()

    def _warm_up(self) -> None:
        """As `llama-server` does at its start: one call of a prompt's size and one of a step's, so a request never pays
        for llama.cpp's first graphs and weight repacking; the cache is cleared after."""
        bos = max(0, int(self.L.llama_vocab_bos(self.vocab)))
        self._decode([(bos, j, 0, j == 63) for j in range(64)])
        self._clear()
        # GG2: the first call that carries several sequences' prompts cost about 0.3 s once; pay it here
        rows = [(bos, j, seq, j == 63) for seq in range(self.seqs) for j in range(64)]
        for start in range(0, len(rows), self.seq_ctx):  # in pieces of the batch size when many sequences
            self._decode(rows[start:start + self.seq_ctx])
        self._clear()  # the warm-up's KV is not a prompt
        self._decode([(bos, 64, seq, True) for seq in range(self.seqs)])
        self._decode([(bos, 65, 0, True)])
        self.L.llama_memory_clear(self.memory, True)

    def set_threads(self, threads: int, poll: int | None = None) -> None:
        """PI1: change how many CPU threads the next steps use (and how long they busy-wait between a graph's
        operations), on the live context; between steps only. A few milliseconds: a new thread pool is attached."""
        threads = max(1, int(threads))
        poll = POLL if poll is None else int(poll)
        if threads == self.threads and poll == getattr(self, "poll", POLL):
            return
        if getattr(self, "_threadpool", None):
            try:
                self._free_pool()
            except Exception:  # noqa: BLE001 - the context's own pool serves meanwhile
                pass
            self._threadpool = None
        self.L.llama_set_n_threads(self.ctx, threads, threads)
        self.threads, self.poll = threads, poll
        self._threadpool = self._attach_threadpool(threads, poll)

    def _attach_threadpool(self, threads: int, poll: int) -> Any:
        """llama-server's own thread pool: `threads` threads that busy-wait up to `poll` (its default 50) between a
        graph's operations instead of sleeping; without it a context uses a pool that does not poll. Returns the pool,
        or None where the library does not offer it (the context's default pool then serves)."""
        import ctypes

        class Params(ctypes.Structure):
            _fields_ = [("cpumask", ctypes.c_bool * 512), ("n_threads", ctypes.c_int), ("prio", ctypes.c_int),
                        ("poll", ctypes.c_uint32), ("strict_cpu", ctypes.c_bool), ("paused", ctypes.c_bool)]

        try:
            folder = Path(self.L.llama_cpp._lib._name).parent if hasattr(self.L, "llama_cpp") else None
            folder = folder or Path(os.environ.get("LLAMA_CPP_LIB_PATH", ""))
            base = ctypes.CDLL(str(next(folder.glob("libggml-base.so*"))))
            cpu = ctypes.CDLL(str(next(folder.glob("libggml-cpu.so*"))))
            llama = ctypes.CDLL(str(next(folder.glob("libllama.so*"))))
            base.ggml_threadpool_params_init.argtypes = [ctypes.POINTER(Params), ctypes.c_int]
            cpu.ggml_threadpool_new.argtypes = [ctypes.POINTER(Params)]
            cpu.ggml_threadpool_new.restype = ctypes.c_void_p
            llama.llama_attach_threadpool.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            params = Params()
            base.ggml_threadpool_params_init(ctypes.byref(params), threads)
            params.poll = poll
            pool = cpu.ggml_threadpool_new(ctypes.byref(params))
            if not pool:
                return None
            llama.llama_attach_threadpool(ctypes.c_void_p(self.ctx), ctypes.c_void_p(pool), ctypes.c_void_p(pool))
            self._free_pool = lambda: (llama.llama_detach_threadpool(ctypes.c_void_p(self.ctx)),
                                       setattr(cpu.ggml_threadpool_free, "argtypes", [ctypes.c_void_p]),
                                       cpu.ggml_threadpool_free(ctypes.c_void_p(pool)))
            return pool
        except Exception:  # noqa: BLE001 - the default pool still serves
            return None

    # --- the model's vocabulary -------------------------------------------------------------------------------------
    def tokenize(self, text: str) -> list[int]:
        raw = text.encode()
        size = len(raw) + 16
        buf = (self.L.llama_token * size)()
        n = self.L.llama_tokenize(self.vocab, raw, len(raw), buf, size, False, True)
        if n < 0:
            raise ValueError("llama.cpp could not tokenize the text")
        return list(buf[:n])

    def eog(self, token: int) -> bool:
        return bool(self.L.llama_vocab_is_eog(self.vocab, token))

    def eos_ids(self, candidates: Sequence[int] = ()) -> tuple[int, ...]:
        found = {t for t in candidates if 0 <= t < self.n_vocab and self.eog(t)}
        eos = self.L.llama_vocab_eos(self.vocab)
        if eos >= 0:
            found.add(int(eos))
        return tuple(sorted(found))

    # --- decode calls -------------------------------------------------------------------------------------------------
    def _decode(self, rows: list[tuple[int, int, int, bool]], *, evict: bool = True) -> list[int]:
        if TRACE:
            started = time.monotonic()
            out = self._decode_once(rows, evict=evict)
            with open(TRACE, "a") as fh:
                fh.write(f"{started:.6f} {time.monotonic() - started:.6f} {len(rows)} "
                         f"{len({r[2] for r in rows})} {sum(1 for r in rows if r[3])}\n")
            return out
        return self._decode_once(rows, evict=evict)

    def _decode_once(self, rows: list[tuple[int, int, int, bool]], *, evict: bool = True,
                     notify: Callable[[int, int], None] | None = None) -> list[int]:
        b = self._batch_for(len(rows))
        for i, (token, pos, seq, logits) in enumerate(rows):
            b.token[i], b.pos[i], b.n_seq_id[i], b.logits[i] = token, pos, 1, int(logits)
            b.seq_id[i][0] = seq
        return self._decode_batch(b, [i for i, row in enumerate(rows) if row[3]], evict=evict, notify=notify)

    def _decode_batch(self, batch, outputs, *, evict=True, notify=None):
        am = getattr(self, "_argmax_only", None)
        decode = self.L.llama_decode
        status = decode(self.ctx, batch) if am is None else am.decode(decode, self.ctx, batch, notify)
        if status == 1 and evict and self.pool is not None and notify is None:
            # A shared pool may evict cached sequences. Never retry after a notification.
            with self._lock:
                while self.pool._evict(None):
                    pass
            status = decode(self.ctx, batch) if am is None else am.decode(decode, self.ctx, batch, None)
        if status != 0:
            raise RuntimeError("llama_decode failed")
        out = []
        for i in outputs:
            if am is not None:
                token = am.token(self.ctx, i)
                if 0 <= token < self.n_vocab:
                    self.compact_rows += 1
                    out.append(token)
                    continue
                if token != -1:
                    self._argmax_only = None
                    self._early_prefill = False
                    raise RuntimeError("invalid native argmax token")
                self.full_fallback_rows += 1
            ptr = self.L.llama_get_logits_ith(self.ctx, i)
            out.append(int(self.np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)).argmax()))
        return out

    def _clear(self) -> None:
        self.L.llama_memory_clear(self.memory, True)
        self._kept.clear()
        if getattr(self, "pool", None) is not None:
            self.pool.reset()

    @staticmethod
    def _common(a: Sequence[int], b: Sequence[int]) -> int:
        """The length of the longest common prefix: compared 64 tokens per slice in C, then token by token."""
        if type(a) is not type(b):
            a, b = list(a), list(b)
        n = min(len(a), len(b))
        i = 0
        while i + 64 <= n and a[i:i + 64] == b[i:i + 64]:
            i += 64
        while i < n and a[i] == b[i]:
            i += 1
        return i

    def _take_sequence(self, ids: list[int]) -> tuple[int, int]:
        """A free sequence for a prompt and how many of its first tokens the sequence's KV already holds (at least one
        prompt token is always computed, for its logits). Call with the lock held."""
        best, keep = self._free[0], 0
        settings = getattr(self, "settings", None)
        if settings is not None and not settings.get("kv_unified"):
            # KG3: with one KV stream per sequence llama.cpp keeps a call in one pass only for consecutive sequence
            # ids, so a new request takes the lowest free id unless a kept prefix of 64 tokens or more is elsewhere
            best = min(self._free)
            if self.prefix_reuse and self._kept:
                lowest = best
                for seq in self._free:
                    n = self._common(self._kept.get(seq) or [], ids)
                    # Reuse even a short match when the preferred stream already holds it.
                    if (seq == lowest and n >= keep) or (n >= 64 and n > keep):
                        best, keep = seq, n
            return best, min(keep, len(ids) - 1)
        if self.prefix_reuse and self._kept:
            for seq in self._free:
                held = self._kept.get(seq)
                if held:
                    n = self._common(held, ids)
                    if n > keep:
                        best, keep = seq, n
        return best, min(keep, len(ids) - 1)

    def _claim(self, seq: int, keep: int) -> int:
        """Take `seq` off the free list with its first `keep` positions; returns the positions really kept."""
        self._free.remove(seq)
        held = self._kept.pop(seq, None)
        if held is not None and len(held) > keep:
            if keep == 0 or not self.L.llama_memory_seq_rm(self.memory, seq, keep, -1):
                self.L.llama_memory_seq_rm(self.memory, seq, -1, -1)
                keep = 0
        return keep

    def _prefill(self, ids: list[int], seq: int, start: int = 0) -> int:
        first = None
        for start in range(start, len(ids), self.seq_ctx):
            chunk = ids[start:start + self.seq_ctx]
            last = start + len(chunk) == len(ids)
            rows = [(t, start + j, seq, last and j == len(chunk) - 1) for j, t in enumerate(chunk)]
            observer = self.observer
            if observer is not None:
                started = time.perf_counter()
            picks = self._decode(rows)
            if observer is not None:
                observer(0, len(chunk), start, time.perf_counter() - started)
            first = picks[-1] if picks else first
        return first

    def _short_width(self, fresh: list[tuple[int, Job, int]], start: int, length: int) -> int:
        """Bound a cold rectangle and avoid leaving one prompt after a full group."""
        cap = min(self._moe_short, min(512, self.admission_ubatch, self.seq_ctx) // length)
        if cap <= 1:
            return 1
        # Only the next two neighbours beyond the cap can affect this decision.
        first = fresh[start][0]
        run = 1
        for seq, job, keep in fresh[start + 1:start + cap + 2]:
            if keep or seq != first + run or len(job.ids) != length:
                break
            run += 1
        return cap - 1 if cap > 2 and run == cap + 1 else min(cap, run)

    def _odd_starts(self, fresh: list[tuple[int, Job, int]]) -> set[int]:
        """One triple at the head of each cold odd run crossing 128 prompt rows."""
        if (self._moe_odd is not True or len(fresh) < 3 or self._moe_short or self._moe_triple
                or self._moe_join or self._moe_bins or self._moe_cohort or self._moe_lead
                or not self.recurrent or not self.gpu_layers or not self.prefill_batch or self.prefill_batch_long
                or self.settings.get("kv_unified") is not False or self.pack or self.prefix_reuse or self._kept
                or self.pool is not None or self.policy is not None or self.pilot is not None or self.drafter is not None
                or getattr(self, "_argmax_only", None) is None or PROMPT_BUDGET or getattr(self, "admission_budgets", None)
                or any(not 0 <= seq < self.seqs or seq != fresh[0][0] + i or keep or job.reused or job.hardware_probe
                       or job.tokens or job.first_ns or job.passed_over or job.reason is not None
                       for i, (seq, job, keep) in enumerate(fresh))):
            return set()
        starts = set()
        limit = min(512, self.seq_ctx, self.admission_ubatch)
        i = 0
        while i < len(fresh):
            length = len(fresh[i][1].ids)
            end = i + 1
            while end < len(fresh) and len(fresh[end][1].ids) == length:
                end += 1
            if 43 <= length <= 64 and 3 * length <= limit and end - i >= 3 and (end - i) % 2:
                starts.add(i)
            i = end
        return starts

    @staticmethod
    def _cold_late_pair_job(job: Job) -> bool:
        return (not job.hardware_probe and not job.tokens and not job.reused and not job.passed_over
                and not job.first_ns and job.early_token is None and job.reason is None
                and (job.cancelled is None or not job.cancelled()))

    def _late_pair_ready(self, fresh: list[tuple[int, Job, int]]) -> bool:
        """Only extend one cold, rectangular three-stream prompt wave."""
        if (self._moe_late_pair is not True or len(fresh) != 3 or self.seqs != 16
                or not self.recurrent or not self.gpu_layers or not self.prefill_batch or not self._moe_burst
                or self.prefill_batch_long or self.pack or self._moe_ordered or self._moe_short
                or self._moe_lead or self._moe_triple or self._moe_cohort or self._moe_join or self._moe_odd
                or self.settings.get("kv_unified") is not False or self.prefix_reuse or self._kept
                or self.pool is not None or self.policy is not None or self.pilot is not None or self.drafter is not None
                or getattr(self, "_argmax_only", None) is None or PROMPT_BUDGET or getattr(self, "admission_budgets", None)):
            return False
        start, first, _ = fresh[0]
        length = len(first.ids)
        return (0 <= start <= 12 and 64 < length <= min(512, self.seq_ctx, self.admission_ubatch) // 2
                and all(seq == start + i and keep == 0 and len(job.ids) == length and job.limit == first.limit
                        and self._cold_late_pair_job(job) for i, (seq, job, keep) in enumerate(fresh)))

    def _prefill_groups(self, fresh: list[tuple[int, Job, int]]):
        """Adjacent KV stream IDs with equally long uncached suffixes can share rectangular native batches."""
        # On the 35B recurrent fixture larger rectangles changed a greedy
        # continuation. Only the explicit reduction trial uses this cap.
        pairs = self.recurrent and os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1"
        odd = self._odd_starts(fresh) if pairs and self._moe_odd else ()
        start = 0
        while start < len(fresh):
            if start in odd:
                yield fresh[start:start + 3]
                start += 3
                continue
            seq, job, keep = fresh[start]
            length = len(job.ids) - keep
            if pairs and self._moe_short and not keep and 1 < length <= 64:
                end = start + self._short_width(fresh, start, length)
                yield fresh[start:end]
                start = end
                continue
            end = start + 1
            pair_cap = (3 if self._moe_triple and not keep and 128 <= length <= 170
                        and 3 * length <= min(512, self.admission_ubatch) else 2)
            widths = (self.prefill_long_shapes or {}).get(length, ()) if self.prefill_batch_long else ()
            if self.prefill_batch_long:
                # The machine's receipt names the cold rectangles its holdout and measured workload exercised.
                if keep or not widths:
                    yield fresh[start:end]
                    start = end
                    continue
            while length > 1 and end < len(fresh) and (end - start + 1) * length <= self.seq_ctx:
                next_seq, other, kept = fresh[end]
                if pairs and (end - start >= pair_cap or (end - start == 2 and kept)):
                    break
                if self.prefill_batch_long and (kept or end - start >= max(widths)):
                    break
                if next_seq != seq + end - start or len(other.ids) - kept != length:
                    break
                if kept:
                    pair_cap = 2
                end += 1
            if self.prefill_batch_long:
                end = start + max((width for width in widths if width <= end - start), default=1)
            yield fresh[start:end]
            start = end

    def _group_prefill(self, group: list[tuple[int, Job, int]]) -> list[int]:
        if self._moe_odd and len(group) > 2 and (len(group) != 3 or self._odd_starts(group) != {0}):
            raise ValueError("invalid odd triple rectangle")
        columns = (len(group) == 2 or ((self._moe_triple or self._moe_odd) and len(group) == 3)
                   or 3 <= len(group) <= self._moe_short)
        writer = self._moe_prompt_batch if columns else None
        if writer is None:
            rows = [(job.ids[pos], pos, seq, pos + 1 == len(job.ids))
                    for seq, job, keep in group for pos in range(keep, len(job.ids))]
            row_count = len(rows)
        else:
            batch, outputs = writer.fill(group)
            row_count = batch.n_tokens
        observer = self.observer
        if observer is not None:
            started = time.perf_counter()
        if writer is None:
            picks = self._decode(rows)
        else:
            picks = self._decode_batch(batch, outputs)
            self.moe_column_calls += 1
        if observer is not None:
            observer(0, row_count, sum(keep for _, _, keep in group), time.perf_counter() - started)
        if self.prefill_batch_long:
            if len(group) == 2:
                self.prefill_long_pairs += 1
            else:
                self.prefill_long_quads += 1
        self.prefill_batch_calls += 1
        self.prefill_batch_prompts += len(group)
        self.prefill_batch_rows += row_count
        if self._moe_triple and len(group) == 3:
            self.moe_triples += 1
        if self._moe_short or self._moe_odd:
            self.moe_short_triples += int(len(group) == 3)
            self.moe_short_quads += int(len(group) == 4)
        return picks

    def _pack_prefill(self, group: list[tuple[int, Job, int]]) -> list[int]:
        """Pack whole suffixes in KV stream order. Keep the same native boundaries with either writer."""
        result = []
        start, total = 0, 0
        for index, (_, job, keep) in enumerate(group):
            length = len(job.ids) - keep
            if not 0 <= keep < len(job.ids) or length > self.batch_cap:
                raise ValueError("invalid packed prompt suffix")
            if total and total + length > self.batch_cap:
                result.extend(self._packed_call(group[start:index], total))
                start, total = index, 0
            total += length
        if total:
            result.extend(self._packed_call(group[start:], total))
        self.pack_prompts += len(group)
        return result

    def _packed_call(self, group, total):
        observer = self.observer
        started = time.perf_counter() if observer is not None else 0.
        stamp = time.monotonic() if TRACE else 0.
        early = (self._early_prefill and len(group) > 1 and self._argmax_only is not None
                 and any(job.limit > 1 and not job.hardware_probe for _, job, _ in group))
        writer = self._prompt_batch
        if writer is not None:
            batch, indices = writer.fill(group)
        else:
            rows = [(job.ids[pos], pos, seq, pos + 1 == len(job.ids))
                    for seq, job, keep in group for pos in range(keep, len(job.ids))]
            indices = [i for i, row in enumerate(rows) if row[3]]

        notify = None
        if early:
            # AM1 identifies each sparse output by its original input row, even when
            # llama.cpp completes a shorter stream before an earlier stream.
            pending = dict(zip(indices, (job for _, job, _ in group), strict=True))

            def ready(row, token):
                job = pending.pop(row, None)
                if job is None or not 0 <= token < self.n_vocab:
                    self._early_prefill = False
                    raise RuntimeError("unexpected packed argmax notification")
                # No terminal frames, KV edits, or context calls during native execution.
                if (job.hardware_probe or job.limit <= 1 or self.eog(token)
                        or (job.cancelled is not None and job.cancelled())):
                    return
                job.first_ns = time.monotonic_ns()
                job.early_token = token
                if job.emit is not None:
                    job.emit(token)
                    self.early_tokens += 1

            notify = ready
        if writer is not None:
            picks = self._decode_batch(batch, indices, notify=notify)
        else:
            picks = self._decode_once(rows, notify=notify)
        if early:
            for (_, job, _), token in zip(group, picks, strict=True):
                if job.early_token is not None and job.early_token != token:
                    self._early_prefill = False
                    raise RuntimeError("packed argmax notification did not match the final result")
        if TRACE:
            with open(TRACE, "a") as fh:
                fh.write(f"{stamp:.6f} {time.monotonic() - stamp:.6f} {total} {len(group)} {len(picks)}\n")
        if observer is not None:
            observer(0, total, 0, time.perf_counter() - started)
        self.pack_calls += 1
        self.pack_rows += total
        return picks

    def check_prefill_batch(self, ids: list[int], *, report: bool = False) -> dict[str, Any]:
        """Compare the same real greedy requests with grouping disabled and enabled.

        The explicit odd trial can report its first failing shape and reason.
        The report never includes prompts, completions, token IDs, or stop text.
        """
        if type(report) is not bool or report and (
                self._moe_odd is not True or self._moe_short or self._moe_triple):
            raise ValueError("prefill diagnosis requires the explicit odd trial")

        def failure(reason, length, width, calls=0):
            result = {"matches": False, "calls": calls}
            if report:
                result["diagnosis"] = {"reason": reason, "length": length, "width": width}
            return result

        limit = 8
        width = min(self.seqs, 8)
        length = min(33, self.seq_ctx // 2, self.seq_ctx - limit)
        if width < 2 or length < 2:
            return failure("unsupported_shape", length, width)
        prompts = [ids[i * length:(i + 1) * length] for i in range(width)]
        if any(len(p) != length for p in prompts):
            if report:
                return failure("missing_input", length, width)
            raise ValueError("insufficient tokens for the grouped prefill gate")
        enabled = self.prefill_batch
        outputs = []
        calls = self.prefill_batch_calls
        triples = self.moe_triples
        try:
            groups = [prompts]
            if self._moe_triple:
                if self.seqs < 3 or self.seq_ctx < 149 + limit:
                    return {"matches": False, "calls": 0}
                long_ids = (ids * ((447 + len(ids) - 1) // len(ids)))[:447]
                groups.append([long_ids[i:i + 149] for i in range(0, 447, 149)])
            if self._moe_short:
                if width < self._moe_short:
                    return {"matches": False, "calls": 0}
                groups.extend(prompts[:count] for count in range(3, self._moe_short + 1) if count != width)
            if self._moe_odd:
                # Preserve the original 33-token gate. Exercise the new native
                # rectangle separately at both boundaries and on the observed shape.
                offset = width * length
                for size in (43, 55, 64):
                    if width < 3 or self.seq_ctx < size + limit:
                        return failure("unsupported_shape", size, 3)
                    if offset + 3 * size > len(ids):
                        return failure("missing_input", size, 3)
                    groups.append([ids[offset + i * size:offset + (i + 1) * size] for i in range(3)])
                    offset += 3 * size
            for group in groups:
                outputs.clear()
                before = self.moe_short_triples, self.moe_short_quads
                for mode in (False, True):
                    self._clear()
                    self.prefill_batch = mode
                    jobs = [Job(prompt, limit) for prompt in group]
                    self.run(jobs)
                    outputs.append([(job.tokens, job.reason) for job in jobs])
                if self._moe_short and 3 <= len(group) <= self._moe_short:
                    hits = (self.moe_short_triples - before[0], self.moe_short_quads - before[1])
                    if hits != ((1, 0) if len(group) == 3 else (0, 1)):
                        return {"matches": False, "calls": self.prefill_batch_calls - calls}
                if self._moe_odd and (self.moe_short_triples - before[0], self.moe_short_quads - before[1]) != (
                        int(len(group) == 3 and len(group[0]) >= 43), 0):
                    return failure("dispatch", len(group[0]), len(group), self.prefill_batch_calls - calls)
                if (outputs[0] != outputs[1]
                        or not all(tokens and stop in ("length", "eos") for tokens, stop in outputs[0])):
                    if not report:
                        return {"matches": False, "calls": self.prefill_batch_calls - calls}
                    reason = "tokens" if (any(not tokens for arm in outputs for tokens, _ in arm)
                                          or any(a[0] != b[0] for a, b in zip(*outputs, strict=True))) else "stop"
                    return failure(reason, len(group[0]), len(group), self.prefill_batch_calls - calls)
            result = {"matches": not self._moe_triple or self.moe_triples > triples,
                      "calls": self.prefill_batch_calls - calls}
            if report:
                result["diagnosis"] = None
            return result
        finally:
            self.prefill_batch = enabled
            self._clear()

    def free_slots(self) -> int:
        with self._lock:
            return self.pool.slots() if self.pool is not None else len(self._free)

    def _slots(self) -> int:
        return self.pool.slots() if self.pool is not None else len(self._free)

    def _lead_size(self, count: int) -> bool:
        # Recheck after cancellation. Modes 2 and 3 select deep and shallow queues.
        return (1 < count < self._slots()
                and (self._moe_lead == 1 or (self._moe_lead == 2 and 4 * count > self.seqs)
                     or (self._moe_lead == 3 and count <= 4 and 4 * count <= self.seqs)))

    def _lead_width(self, queue: list[Job], budget: int) -> int:
        """One short native call before admitting arrivals, only on a partial cold wave."""
        if (not self._lead_size(len(queue)) or self._moe_short or self._moe_triple
                or not self.recurrent or not self.prefill_batch or self.prefix_reuse or self._kept
                or self.pool is not None or self.policy is not None or self.drafter is not None
                or self.pilot is not None or PROMPT_BUDGET or getattr(self, "admission_budgets", None)
                or any(j.hardware_probe or not 2 <= len(j.ids) <= 64 or len(j.ids) + j.limit > self.seq_ctx
                       for j in queue)):
            return 0
        lengths = [len(j.ids) for j in queue]
        if len(set(lengths)) == 1:
            return 0
        width = 2 if lengths[0] == lengths[1] else 1
        # A lead must defer work that would otherwise start now.
        if sum(lengths[:width + 1]) > budget or width * lengths[0] > min(self.seq_ctx, self.admission_ubatch):
            return 0
        return width

    def _late_bins(self, active: dict[int, Job],
                   fresh: list[tuple[int, Job, int]]) -> list[tuple[int, Job, int]]:
        """Give late arrivals' longest bin the free slots next to the first wave's longest bin."""
        n = len(active)
        if (not self._moe_bins or n < 2 or len(fresh) < 2 or n + len(fresh) > self.seqs
                or self.settings.get("kv_unified") is not False or self._moe_lead or self._moe_short or self._moe_triple
                or not self.recurrent or not self.gpu_layers or not self.prefill_batch or self.prefill_batch_long
                or self.pack or self.prefix_reuse or self._kept or self.pool is not None or self.policy is not None
                or self.drafter is not None or self.pilot is not None or getattr(self, "_argmax_only", None) is None
                or PROMPT_BUDGET or getattr(self, "admission_budgets", None)
                or sorted(active) != list(range(n)) or self._free != list(range(n + len(fresh), self.seqs))
                or any(seq != n + i or keep or job.tokens or job.first_ns
                       for i, (seq, job, keep) in enumerate(fresh))
                or any(len(job.tokens) != 1 or not job.first_ns for job in active.values())):
            return fresh
        first = [active[seq] for seq in range(n)]
        late = [job for _, job, _ in fresh]
        if any(job.hardware_probe or job.reused or job.passed_over or job.reason is not None
               or not 2 <= len(job.ids) <= 64 for job in first + late):
            return fresh
        head = [len(job.ids) for job in first]
        tail = [len(job.ids) for job in late]
        if head != sorted(head) or tail != sorted(tail) or head[-1] != tail[-1] or tail[0] == tail[-1]:
            return fresh
        # All of these slots have been claimed, none has received its first row. Never move a live state.
        if any(self.L.llama_memory_seq_pos_max(self.memory, seq) != -1 for seq, _, _ in fresh):
            raise RuntimeError("claimed recurrent stream still holds state")
        # split_equal needs consecutive live IDs. Keep admission and prefill order, and assign each equal-length
        # bin an ascending run of IDs so every original pair is still a pair. Only the order of the bins changes.
        moved = fresh.copy()
        for seq, i in enumerate(sorted(range(len(tail)), key=tail.__getitem__, reverse=True), n):
            moved[i] = (seq, late[i], 0)
        self.moe_bin_moves += 1
        return moved

    def _handoff_start(self, queue: list[Job], budget: int) -> list[Job]:
        """Issue one short cold prefill while retaining the rest for the next admission."""
        if (self._moe_handoff is not True or self.seqs != 16 or not 2 <= len(queue) < 16
                or not self._moe_burst or self._moe_ordered or self._moe_bins or self._moe_join
                or self._moe_lead or self._moe_cohort or self._moe_short or self._moe_triple
                or self._moe_late_pair or self._moe_odd or not self.recurrent or not self.gpu_layers
                or self.settings.get("kv_unified") is not False or not self.prefill_batch
                or self.prefill_batch_long or self.prefix_reuse or self._kept or self.pack
                or self.pool is not None or self.pilot is not None or self.policy is not None
                or self.drafter is not None or self.collective is not None or self.kg4_scope is not None
                or getattr(self, "pad_to", None) or PROMPT_BUDGET or getattr(self, "admission_budgets", None)
                or getattr(self, "_argmax_only", None) is None or self.full_fallback_rows
                or self._free != list(range(16)) or len({id(j) for j in queue}) != len(queue)
                or any(not 2 <= len(j.ids) <= 64 or type(j.limit) is not int or not 2 <= j.limit <= 64
                       or len(j.ids) + j.limit > self.seq_ctx or j.finished_ns
                       or not self._cold_late_pair_job(j) for j in queue)):
            return []
        lengths = [len(j.ids) for j in queue]
        if (lengths != sorted(lengths) or lengths[0] == lengths[-1] or sum(lengths) > budget
                or 2 * lengths[-1] > min(self.seq_ctx, self.batch_cap, self.admission_ubatch)):
            return []
        if len(queue) == 2:
            return queue[:1]
        if lengths[::2] == lengths[1::2]:  # every job already has a partner
            return []
        for i in range(len(queue) - 1):
            if lengths[i] == lengths[i + 1]:
                return queue[i:i + 2]
        return []

    def _record_handoff(self, event, slots):
        """Retain bounded anonymous slot evidence only after the second admission."""
        self.moe_handoff_checks += 1
        self.moe_handoff_initial += len(event["initial"])
        self.moe_handoff_early += len(event["early"])
        self.moe_handoff_arrived += len(event["arrived"])
        self.moe_handoff_joint += len(slots)
        self.moe_handoff_events = (self.moe_handoff_events or [])[-63:] + [dict(event, joint=len(slots), slots=slots)]

    def _join_ready(self, order: list[int], fresh: list[tuple[int, Job, int]], active: dict[int, Job],
                    *, handoff=False) -> bool:
        """Only extend the first decode after all the new prompts have delivered their first token."""
        early, total = len(order), len(active)
        if handoff:
            if self._moe_handoff is not True or early not in (1, 2) or not fresh:
                return False
        elif self._moe_join is not True or not 3 <= early <= 15 or len(fresh) < 2:
            return False
        if (total != early + len(fresh) or total > min(16, self.seqs, self.batch_cap, self.admission_ubatch)
                or self._moe_lead or self._moe_bins or self._moe_cohort or self._moe_short or self._moe_triple
                or not self.recurrent or not self.gpu_layers or self.settings.get("kv_unified") is not False
                or not self.prefill_batch or self.prefill_batch_long or self.pack or self.prefix_reuse or self._kept
                or self.pool is not None or self.policy is not None or self.drafter is not None or self.pilot is not None
                or self.collective is not None or getattr(self, "pad_to", None) or PROMPT_BUDGET
                or getattr(self, "admission_budgets", None) or getattr(self, "_argmax_only", None) is None
                or self.full_fallback_rows or order != list(range(early))
                or self._free != list(range(total, self.seqs))
                or any(keep or seq != i or active.get(seq) is not job
                       for i, (seq, job, keep) in enumerate(fresh, early))):
            return False
        return all(not j.hardware_probe and not j.reused and not j.passed_over and j.reason is None
                   and j.first_ns and not j.finished_ns and j.early_token is None and len(j.tokens) == 1
                   and 2 <= len(j.ids) <= 64 and type(j.limit) is int and 2 <= j.limit <= 64
                   and (j.cancelled is None or not j.cancelled()) for j in active.values())

    def _cohort_ready(self) -> bool:
        return (not self._moe_lead and not self._moe_bins and not self._moe_short and not self._moe_triple
                and self.recurrent and self.gpu_layers and self.settings.get("kv_unified") is False
                and self.prefill_batch and not self.prefill_batch_long and not self.pack and not self.prefix_reuse
                and not self._kept and self.pool is None and self.policy is None and self.drafter is None
                and self.pilot is None and getattr(self, "_argmax_only", None) is not None
                and self._free == list(range(self.seqs)) and not PROMPT_BUDGET
                and not getattr(self, "admission_budgets", None))

    def _profile_idle_ready(self) -> bool:
        # The reduction trial caps rectangular prefills at two. Never rely
        # on a caller's earlier check if the context or policy changed.
        return (self.seqs == 16 and self.gpu_layers > 0 and not getattr(self, "shared", False)
                and not self._moe_ordered and not self._moe_cohort
                and not self._moe_handoff and not self._moe_join and not self._moe_odd and not self._moe_late_pair
                and self.collective is None and self.kg4_scope is None and not getattr(self, "pad_to", None)
                and not self.full_fallback_rows and os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1"
                and self._cohort_ready())

    def enable_profile_short(self) -> None:
        """Respect shortest-first for two unmatched cold prompts in the private MMQ trial."""
        if not self._profile_idle_ready():
            raise ValueError("incompatible MMQ profile short trial")
        self._profile_short = True

    def _profile_short_wave(self, queue: list[Job]) -> bool:
        return (len(queue) == 2 and 2 <= len(queue[0].ids) < len(queue[1].ids) <= 64
                and self._profile_idle_ready()
                and all(not job.finished_ns and self._cold_late_pair_job(job) for job in queue))

    def enable_profile_prefix(self) -> None:
        """Opt into the isolated unequal-prefix trial on an idle short-wave worker."""
        if (not self._profile_short or not self._profile_idle_ready()
                or min(self.batch_cap, self.admission_ubatch, self.seq_ctx) < 52):
            raise ValueError("incompatible MMQ profile prefix trial")
        self._profile_prefix = True

    def _profile_prefix_batches(self, singles):
        from .ggml_batch import paired_prefix_batches

        # Admission has claimed both slots. No other sequence may have KV.
        if ([(seq, len(job.ids), keep) for seq, job, keep in singles] != [(0, 26, 0), (1, 55, 0)]
                or self._free != list(range(2, self.seqs))
                or any(not self._cold_late_pair_job(job) for _, job, _ in singles)):
            return None
        capacity = min(self.batch_cap, self.admission_ubatch, self.seq_ctx)
        if capacity < 52:
            return None
        return paired_prefix_batches([job.ids for _, job, _ in singles], capacity)

    def _profile_regroup_ready(self) -> bool:
        return self._moe_burst is True and self._profile_idle_ready()

    def enable_profile_regroup(self) -> None:
        """Enable one re-pairing poll for the caller's verified, zero-wait MMQ trial."""
        if not self._profile_regroup_ready():
            raise ValueError("incompatible MMQ profile regroup trial")
        self._profile_regroup = True

    def _cohort_pairs(self, queue: list[Job], budget: int) -> list[Job]:
        """Return the complete pairs to run now, leaving each odd tail for one normal admission."""
        target = 7 if self._profile_regroup else self._moe_cohort
        if (type(target) is not int or not 5 <= target <= 8 or abs(len(queue) - target) > 1
                or len(queue) >= self.seqs
                or not (self._profile_regroup_ready() if self._profile_regroup else self._cohort_ready())
                or any(j.hardware_probe or j.passed_over or j.reused or j.tokens or j.first_ns or j.reason is not None
                       or not 2 <= len(j.ids) <= 64 or len(j.ids) + j.limit > self.seq_ctx for j in queue)):
            return []
        if self._profile_regroup and (len({id(j) for j in queue}) != len(queue)
                                     or any(j.finished_ns or j.early_token is not None or type(j.limit) is not int
                                            or not 2 <= j.limit <= 64 for j in queue)):
            return []
        lengths = [len(j.ids) for j in queue]
        if (lengths != sorted(lengths) or lengths[0] == lengths[-1] or sum(lengths) > budget
                or 2 * lengths[-1] > min(self.admission_ubatch, self.seq_ctx)):
            return []
        ready = []
        unmatched = None
        for job in queue:
            if unmatched is None or len(unmatched.ids) != len(job.ids):
                unmatched = job
            else:
                ready.extend((unmatched, job))
                unmatched = None
        return ready if len(ready) < len(queue) else []

    # --- serving ------------------------------------------------------------------------------------------------------
    def run(self, jobs: list[Job], admit: Callable[[int], list[Job]] | None = None) -> list[Job]:
        """Serve `jobs` and every job `admit(free sequences)` hands over while they run; returns all, in order."""
        from .speculation import MAX_DRAFT, accept

        verifier = self._verification
        if verifier is not None:
            verifier.begin(self)
        served: list[Job] = list(jobs)
        pending = list(jobs)
        admission_observer = getattr(self, "admission_observer", None)
        cohort = None
        active: dict[int, Job] = {}
        history = None
        signatures: dict[int, frozenset[int]] = {}
        streams = getattr(self, "settings", None) is not None and not self.settings.get("kv_unified")
        tail_enabled = (DRAFT_TAIL and streams and self.gpu_layers and self.policy is not None
                        and bool(getattr(self, "pad_prices", None)))
        if tail_enabled and self.collective is not None:
            from .speculation import Continuations

            if self.policy.continuations is None:
                self.policy.continuations = Continuations()
            history = self.policy.continuations

        def finish(seq: int, job: Job, reason: str, keep: bool = True) -> None:
            job.reason, job.finished_ns = reason, time.monotonic_ns()
            signature = signatures.pop(seq, None)
            if self.collective is not None and reason in ("eos", "length") and job.tokens:
                self.collective.add(job.tokens)  # SP4: this answer becomes a draft source for later requests
                if history is not None and not job.hardware_probe:
                    history.add(signature if signature is not None else history.signature(job.ids), job.tokens)
            if self.drafter is not None:
                self.drafter.release(seq)
            held = len(job.ids) + len(job.tokens) - 1  # every token but the last went through the model
            if self.pool is not None:  # SP1: the pool keeps its cells as a cache, or frees them
                ok = (keep and self.prefix_reuse and held > 0
                      and self.L.llama_memory_seq_rm(self.memory, seq, held, -1))
                active.pop(seq, None)
                with self._lock:
                    self.pool.release(seq, (job.ids + job.tokens)[:held] if ok else None)
                return
            if (keep and self.prefix_reuse and held > 0
                    and self.L.llama_memory_seq_rm(self.memory, seq, held, -1)):
                kept = (job.ids + job.tokens)[:held]
            else:
                cleared = self.L.llama_memory_seq_rm(self.memory, seq, -1, -1)
                if self.recurrent and not cleared:
                    raise RuntimeError("could not release recurrent sequence state")
                kept = None
            active.pop(seq, None)
            with self._lock:
                if kept is not None:
                    self._kept[seq] = kept
                self._free.append(seq)
                self._free.sort()

        def take(seq: int, job: Job, token: int) -> bool:
            """Accept one token; True when the job is done."""
            delivered = job.early_token is not None
            if delivered:
                if job.tokens or job.early_token != token:
                    raise RuntimeError("early token differs from the native result")
                job.early_token = None
            if job.cancelled is not None and job.cancelled():
                # The native call finished successfully after the client saw
                # this token. Preserve its count without emitting a second time.
                if delivered and job.emit is not None:
                    job.tokens.append(token)
                finish(seq, job, "cancelled")
                return True
            job.tokens.append(token)
            if job.first_ns == 0:
                job.first_ns = time.monotonic_ns()
            if job.emit is not None and not delivered:
                job.emit(token)
            if self.eog(token):
                finish(seq, job, "eos")
                return True
            if len(job.tokens) >= job.limit:
                finish(seq, job, "length")
                return True
            return False

        trace_note("run")
        learning = getattr(self.pilot, "learning", None)
        fresh: list[tuple[int, Job, int]] = []
        decision = {"cap": 1 << 30, "budget": 1 << 30, "draft": True}
        arrived = 0
        try_lead = self._moe_lead and streams and admit is not None
        try_bins = self._moe_bins and streams and admit is not None and not self._kept
        cohort_target = 7 if self._profile_regroup else self._moe_cohort
        try_cohort = cohort_target and streams and admit is not None
        try_join = self._moe_join and streams and admit is not None and not self._kept
        try_handoff = self._moe_handoff and streams and admit is not None
        next_handoff = None
        deferred = False

        def admission_room() -> int:
            # The waiting suffix already belongs to this run and needs its own slots.
            reserved = len(pending) if deferred else 0
            return max(0, min(self._slots(), decision["cap"] - len(active)) - reserved)

        scope = self.kg4_scope
        if scope is not None:
            scope.begin()
        try:
            while True:
                if self.pilot is not None:  # PI1: threads, running cap, prompt budget and drafting for this step
                    ctx = (sum(len(j.ids) + len(j.tokens) for j in active.values()) / len(active)) if active else 0.0
                    decision = self.pilot.decide(len(active), len(pending), sum(len(j.ids) for j in pending), ctx)

                # Only a new cohort arriving after the first token can change its slot assignment.
                late_wave = try_bins and len(active) >= 2 and len(active) == len(served)
                handoff, next_handoff = next_handoff, None
                if admit is not None and admission_room():
                    room = admission_room()
                    more = admit(room)
                    if self._profile_regroup and deferred and (
                            len(more) > room or len({id(j) for j in served + more}) != len(served) + len(more)):
                        raise RuntimeError("invalid MMQ profile regroup admission")
                    if handoff is not None:
                        if len(more) > room or len({id(j) for j in served + more}) != len(served) + len(more):
                            raise RuntimeError("invalid cold handoff admission")
                        handoff["arrived"] = sorted(len(j.ids) for j in more)
                    served.extend(more)
                    pending.extend(more)
                    arrived += len(more)
                    if (getattr(self, "pack", False) and not active and pending and GATHER_S > 0
                            and (more or arrived == 0)):
                        # PK1: gather the rest of a burst before the first packed prefill
                        started_wait = last = time.monotonic()
                        limit, quiet = GATHER_S, GATHER_QUIET_S
                        if len(pending) > 1:  # PK1-B: the window opened on a burst
                            limit, quiet = max(limit, GATHER_BURST_S), max(quiet, GATHER_BURST_QUIET_S)
                        # SV2 (2026-11-23): a burst that already fills every free sequence has nothing to wait for
                        while time.monotonic() - started_wait < limit and admission_room() and len(pending) < self._slots():
                            got = admit(admission_room())
                            now = time.monotonic()
                            if got:
                                served.extend(got)
                                pending.extend(got)
                                arrived += len(got)
                                last = now
                                if len(pending) > 1:  # PK1-B: a burst; wait for the rest of it
                                    limit, quiet = max(limit, GATHER_BURST_S), max(quiet, GATHER_BURST_QUIET_S)
                            elif now - last >= quiet:
                                break
                            else:
                                time.sleep(0.0005)
                        trace_note(f"gathered {len(pending)}")
                if scope is not None:
                    scope.update(len(active) + len(pending))
                if self.pilot is not None and learning is None and decision["threads"] != self.threads:
                    self.set_threads(decision["threads"])
                # GG2: the requests that start in this step: the shortest prompts first, within the step's prompt
                # budget (whole prompts, at least one), and one passed over too often first
                fresh = []
                budget = min(PROMPT_BUDGET or self.seq_ctx, decision["budget"])
                if self.pool is not None and not PROMPT_BUDGET and decision["budget"] >= 1 << 30:
                    budget = 1 << 62  # the shared pool takes every waiting prompt that fits, unless a budget is set
                if (not PROMPT_BUDGET and self.pool is None and self.gpu_layers
                        and not getattr(self, "settings", {}).get("kv_unified", True)):
                    # PB1: one KV stream per request on a GPU: the Pilot's prompt budget cost 2-9 % on a T4 and gained
                    # nothing there, so the step takes what the Pilot-off engine takes
                    budget = self.seq_ctx
                    if getattr(self, "pack", False):  # PK1: a step's prompts share one packed call
                        budget = self.batch_cap
                proposed = withheld = 0
                limited = False
                normal_budget = budget
                if not active and len(pending) > 1 and getattr(self, "admission_budgets", None):
                    from .compare_learning import shape

                    first_limit = pending[0].limit
                    if all(not j.hardware_probe and j.limit == first_limit for j in pending):
                        local = self.admission_budgets.get(shape([len(j.ids) for j in pending], first_limit))
                        if local is not None and local < budget and sum(len(j.ids) for j in pending) > local:
                            withheld = budget - local
                            budget = proposed = local
                # Requests arriving during the very first prefill can still belong to the
                # same burst. Never widen the prompt budget once a stream is decoding.
                burst = (self._moe_burst and self.prefill_batch and len(pending) > 1
                         and all(len(job.tokens) <= 1 for job in active.values())
                         and self.pilot is None and not PROMPT_BUDGET and not proposed
                         and all(len(job.ids) <= min(512, self.admission_ubatch) // 2 for job in pending))
                if burst:
                    budget = self.seqs * self.seq_ctx
                observed = None
                if (admission_observer is not None and cohort is None and not active and 2 <= len(pending) <= 64
                        and all(not j.hardware_probe and j.limit == pending[0].limit for j in pending)):
                    # The same actual admission boundary the runtime rule can influence.
                    observed = (time.monotonic_ns(), tuple(pending))
                queue = sorted(pending, key=lambda j: (j.passed_over < PASSED_OVER, len(j.ids)))
                short_wave = (self._profile_short and not active and len(served) == 2
                              and self._profile_short_wave(queue))
                lead = 0
                if try_handoff:
                    try_handoff = False
                    # The next ordinary poll can see work received during this one
                    # prefill. Keep untouched jobs pending, with their slots reserved.
                    start = self._handoff_start(queue, budget) if burst and not active else []
                    if start:
                        next_handoff = {"initial": [len(j.ids) for j in queue],
                                        "early": [len(j.ids) for j in start], "arrived": []}
                        queue = start
                check_lead = try_lead and not active and self._lead_size(len(queue))
                check_cohort = try_cohort and not active and abs(len(queue) - cohort_target) <= 1
                try_lead = try_cohort = False
                defer_odd = False
                if check_lead or check_cohort:
                    # Check cancellation once before counting ready pairs or reserving any slots.
                    live = []
                    for job in queue:
                        if job.cancelled is not None and job.cancelled():
                            job.reason, job.finished_ns = "cancelled", time.monotonic_ns()
                            pending.remove(job)
                        else:
                            live.append(job)
                    if check_lead:
                        lead = self._lead_width(live, budget)
                        queue = live[:lead] if lead else live
                    else:
                        ready = self._cohort_pairs(live, budget)
                        defer_odd = bool(ready)
                        queue = ready or live
                deferred = bool(lead or defer_odd or next_handoff)
                for job in queue:
                    if not (check_lead or check_cohort) and job.cancelled is not None and job.cancelled():
                        job.reason, job.finished_ns = "cancelled", time.monotonic_ns()
                        pending.remove(job)
                        continue
                    if not self._slots() or len(active) + len(fresh) >= decision["cap"]:
                        job.passed_over += 1
                        continue
                    if len(job.ids) + job.limit > self.seq_ctx:
                        raise ValueError(f"{len(job.ids) + job.limit} tokens do not fit a {self.seq_ctx}-token sequence")
                    if self.pool is not None:  # SP1: a sequence that shares the longest prefix any sequence holds
                        # a prompt that shares a long prefix with one starting in this step waits one step and then
                        # shares its cells, instead of computing the same prefix again (a burst with one system prompt)
                        with self._lock:
                            pooled = self.pool.longest(job.ids)[1]
                        if any(self._common(other.ids, job.ids) >= pooled + SHARE_WAIT for _, other, _ in fresh):
                            continue
                        if fresh and len(job.ids) - pooled > budget:  # PI2: the step's prompt budget (the Pilot's)
                            limited |= len(job.ids) - pooled <= budget + withheld
                            job.passed_over += 1
                            continue
                        with self._lock:
                            placed = self.pool.place(job.ids, job.limit)
                        if placed is None:  # the pool is full until a running request ends
                            job.passed_over += 1
                            continue
                        seq, keep = placed
                    else:
                        with self._lock:
                            seq, keep = self._take_sequence(job.ids)
                        if fresh and len(job.ids) - keep > budget:
                            limited |= len(job.ids) - keep <= budget + withheld
                            job.passed_over += 1
                            continue
                        with self._lock:
                            keep = self._claim(seq, keep)
                    pending.remove(job)
                    job.reused = keep
                    budget -= len(job.ids) - keep
                    self.prompt_tokens += len(job.ids)
                    self.reused_tokens += keep
                    fresh.append((seq, job, keep))
                if late_wave and not pending and len(served) == len(active) + len(fresh):
                    try_bins = False
                    fresh = self._late_bins(active, fresh)
                if burst and budget < self.seqs * self.seq_ctx - normal_budget:
                    self.moe_bursts += 1
                # Count a rule only if it delayed a prompt the original budget could fit.
                # A Pilot cap, a full KV pool or prefix reuse can leave the rule inert.
                if limited:
                    self.admission_budget_hits += 1
                if observed is not None:
                    cohort = (*observed, proposed if limited else 0)
                if fresh and learning is not None and decision["threads"] != self.threads:
                    self.set_threads(decision["threads"])  # includes separate prefills issued before the main decode
                if not active and not fresh:
                    if handoff is not None:
                        self._record_handoff(handoff, [])
                    if pending:
                        raise RuntimeError("no request fits the idle engine")
                    if admit is not None:
                        more = admit(admission_room())
                        if more:
                            served.extend(more)
                            pending.extend(more)
                            continue
                    break
                # One call per step, as llama-server batches: every active request's last token and its drafts, and
                # the prompts of the requests that start now (beyond one call's tokens, the rest go first on their own).
                order = sorted(active)
                offers = []
                modelled: dict[int, list[int]] = {}
                if (self.drafter is not None and order and len(order) < self.max_rows
                        and decision["draft"]):  # DM1: the draft model's drafts, where the Pilot allows them
                    wants = {}
                    # the step's free rows, shared by the requests the draft model has slots for: a draft beyond a
                    # request's share would be computed and then not verified
                    share = (self.max_rows - len(order)) // max(1, min(len(order), len(self.drafter.held)))
                    for seq in order:
                        job = active[seq]
                        pos = len(job.ids) + len(job.tokens) - 1
                        room = min(MAX_DRAFT, job.limit - len(job.tokens) - 1, self.seq_ctx - 1 - pos, share)
                        if room > 0:
                            wants[seq] = (job.full_context(), room)
                    modelled = self.drafter.draft(wants, len(order)) if wants else {}
                # SV3 (2026-11-23): with no row left for a draft and no PAD size to fill, the policy chooses none, so
                # the per-request context drafts are not looked up (about 1 ms a step at 32 requests)
                policy_rows = getattr(self.policy, "rows", None)
                tail = tail_enabled and len(order) >= 2 and not fresh and not modelled and decision["draft"]
                if tail:
                    span = order[-1] - order[0] + 1
                    capacity = min(policy_rows, self.seq_ctx, getattr(self, "admission_ubatch", policy_rows))
                    depth = min(MAX_DRAFT, capacity // span - 1,
                                min(self.seq_ctx - len(active[s].ids) - len(active[s].tokens) for s in order))
                no_room = (not modelled and isinstance(policy_rows, int) and policy_rows - len(order) <= 0
                           and not (getattr(self, "pad_to", None) or {}).get(len(order)))
                for seq in order:
                    job = active[seq]
                    pos = len(job.ids) + len(job.tokens) - 1
                    room = min(MAX_DRAFT, job.limit - len(job.tokens) - 1, self.seq_ctx - 1 - pos)
                    if tail:
                        room = min(room, depth)
                    if no_room or (tail and room <= 0):
                        offers.append(([], 0))
                        continue
                    if seq in modelled:
                        offers.append((modelled[seq], DRAFT_BUCKET))
                        continue
                    if verifier is not None:
                        # The verifier looks only at a pure decode step, after
                        # normal scheduling and cancellation checks.
                        offers.append(([], 0))
                        continue
                    context = job.full_context()
                    offer = job.context.draft(room) if self.policy is not None and room > 0 else ([], 0)
                    if tail and history is not None and not job.hardware_probe:
                        if seq not in signatures:
                            signatures[seq] = history.signature(job.ids)
                        other = history.draft(signatures[seq], job.tokens, room)
                        # A lone token match is a fallback. Prefer a longer suffix or the longer continuation of a tie.
                        match = other[1] % 10
                        if match > offer[1] or (match == offer[1] and len(other[0]) > len(offer[0])):
                            offer = other
                    if self.collective is not None and room > 0 and len(offer[0]) < 2 and offer[1] < 300:
                        other = self.collective.draft(context, room)
                        offer = other if len(other[0]) > len(offer[0]) else offer
                    offers.append(offer)
                if tail:
                    # The whole rectangle is priced below. A greedy per-row allocation would be thrown away.
                    ks = [0] * len(order)
                elif modelled:  # the stopping rule chose these lengths; the others share what the step's rows leave
                    rest = [([], 0) if seq in modelled else offer for seq, offer in zip(order, offers)]
                    ks = self.policy.choose(rest) if self.policy is not None else [0] * len(order)
                    budget = self.max_rows - len(order) - sum(ks)
                    for i, seq in enumerate(order):
                        if seq in modelled:
                            ks[i] = max(0, min(len(modelled[seq]), budget))
                            budget -= ks[i]
                else:
                    ks = self.policy.choose(offers) if self.policy is not None and order else [0] * len(order)
                if ks and streams and len(set(ks)) > 1:
                    # KG3: with one KV stream per sequence llama.cpp splits a call whose sequences carry different token
                    # counts into a pass per count; every sequence verifies as many drafts as the one with the fewest
                    ks = [min(ks)] * len(ks)
                real = list(ks)
                pad_to = getattr(self, "pad_to", None)
                want = pad_to.get(len(order) + sum(ks)) if pad_to else None
                if tail:
                    remaining = [active[s].limit - len(active[s].tokens) for s in order]
                    extra = self.policy.rectangle(offers, remaining, span, depth, self.pad_prices)
                    real = [min(extra, len(tokens)) for tokens, _ in offers]
                    want = len(order) * (1 + extra) if extra else None
                elif (DRAFT_GROUP and streams and not modelled and not fresh and self.policy is not None
                        and 2 <= len(order) <= self.policy.rows // 2 and self.gpu_layers and decision["draft"]
                        and order[-1] - order[0] + 1 == len(order)):
                    remaining = [active[s].limit - len(active[s].tokens) for s in order]
                    extra = _draft_group(self.policy, offers, remaining, self.pad_prices)
                    # Route through the split-KV padding path. Only target-verified guesses can be emitted.
                    if extra:
                        real = [min(extra, len(tokens)) for tokens, _ in offers]
                        want = len(order) * (1 + extra)
                if want and streams:
                    # PAD3: with one KV stream per sequence every stream must carry the same number of tokens, or the
                    # call splits; each verifies `per` (its own drafts first, then its last token again), so the step
                    # reaches the size measured cheaper, or the step is not padded
                    per = -(-want // len(order))
                    # On the tail path a nearly finished job may carry throwaway rows. Its physical context
                    # still bounds the rectangle and the response limit bounds verification below.
                    caps = [min(MAX_DRAFT, MAX_DRAFT if tail else active[sq].limit - len(active[sq].tokens) - 1,
                                self.seq_ctx - len(active[sq].ids) - len(active[sq].tokens)) for sq in order]
                    if not modelled and all(per - 1 <= cap for cap in caps):
                        for i, sq in enumerate(order):
                            job = active[sq]
                            drafts = list(offers[i][0][:per - 1])
                            drafts += [job.tokens[-1]] * (per - 1 - len(drafts))
                            offers[i] = (drafts, offers[i][1])
                            ks[i] = per - 1
                        self.padded += sum(ks) - sum(real)
                    want = None
                if want:  # PAD1: guesses (the last token again) fill the step to the size measured cheaper
                    extra = want - len(order) - sum(ks)
                    for i, seq in enumerate(order * MAX_DRAFT):
                        if extra <= 0:
                            break
                        i %= len(order)
                        job = active[order[i]]
                        pos = len(job.ids) + len(job.tokens) - 1
                        cap = min(MAX_DRAFT, job.limit - len(job.tokens) - 1, self.seq_ctx - 1 - pos)
                        if ks[i] < cap and order[i] not in modelled:  # the draft model's rows keep its own lengths
                            if ks[i] >= len(offers[i][0]):
                                offers[i] = (list(offers[i][0][:ks[i]]) + [job.tokens[-1]], offers[i][1])
                            ks[i] += 1
                            extra -= 1
                    self.padded += sum(ks) - sum(real)
                rectangle = None
                if verifier is not None and order and not fresh and not pending and decision["draft"]:
                    rectangle = verifier.offer(self, order, active)
                    if rectangle is not None:
                        offers = [(draft, 0) for draft in rectangle]
                        ks = [len(draft) for draft in rectangle]
                        real = list(ks)
                rows: list[tuple[int, int, int, bool]] = []
                for seq, (drafts, _), k in zip(order, offers, ks):
                    job = active[seq]
                    pos = len(job.ids) + len(job.tokens) - 1
                    rows += [(t, pos + j, seq, True) for j, t in enumerate([job.tokens[-1]] + list(drafts[:k]))]
                decode_rows = len(rows)
                room = self.seq_ctx - decode_rows  # one call's tokens
                batched: list[tuple[int, Job]] = []
                singles = fresh
                delayed_groups = None
                if getattr(self, "pack", False) and streams and fresh:
                    group = sorted(fresh, key=lambda item: item[0])
                    for sq, other, _ in group:
                        active[sq] = other
                    for (sq, other, _), pick in zip(group, self._pack_prefill(group), strict=True):
                        take(sq, other, pick)
                    singles = []
                elif self.prefill_batch and streams and len(fresh) > 1:
                    def deliver_group(group):
                        for sq, other, _ in group:
                            active[sq] = other
                        try:
                            for (sq, other, _), pick in zip(group, self._group_prefill(group), strict=True):
                                take(sq, other, pick)
                        except BaseException:
                            active.update((sq, other) for sq, other, _ in fresh if other.reason is None)
                            raise

                    late_pair = (admit is not None and not order and not pending and len(served) == 3
                                 and self._late_pair_ready(fresh))
                    compact_before = self.compact_rows
                    singles = []
                    delayed_groups = {} if self.prefill_batch_long or self._moe_ordered else None
                    for group in self._prefill_groups(fresh):
                        if len(group) == 1:
                            singles.extend(group)
                        elif delayed_groups is None:
                            deliver_group(group)
                        else:
                            # Keep short and partially cached requests in the incumbent's arrival/admission order.
                            # Dispatch the rectangle when the incumbent would have reached its first member.
                            singles.append(group[0])
                            delayed_groups[group[0][0]] = group
                    # The first pair has already delivered. Sample ingress once before the singleton
                    # starts. Only one compatible newcomer may take the next physical stream here.
                    if (late_pair and len(singles) == 1 and self.compact_rows == compact_before + 2
                            and all(len(job.tokens) == 1 and job.first_ns and job.reason != "cancelled"
                                    for _, job, _ in fresh[:2])):
                        seq, waiting, _ = singles[0]
                        next_seq = seq + 1
                        room_to_admit = admission_room()
                        if (room_to_admit and next_seq in self._free and self._cold_late_pair_job(waiting)
                                and self._argmax_only is not None):
                            self.moe_late_pair_checks += 1
                            more = admit(room_to_admit)
                            served.extend(more)
                            pending.extend(more)
                            arrived += len(more)
                            if waiting.cancelled is not None and waiting.cancelled():
                                finish(seq, waiting, "cancelled", keep=False)
                                singles = []
                            elif len(more) == 1:
                                other = more[0]
                                if (len(other.ids) == len(waiting.ids) and other.limit == waiting.limit
                                        and self._cold_late_pair_job(waiting) and self._cold_late_pair_job(other)):
                                    with self._lock:
                                        self._claim(next_seq, 0)
                                    added = (next_seq, other, 0)
                                    fresh.append(added)
                                    pending.pop()
                                    self.prompt_tokens += len(other.ids)
                                    deliver_group([singles[0], added])
                                    singles = []
                                    if self.compact_rows != compact_before + 4:
                                        raise RuntimeError("late pair requires compact argmax for both prompts")
                                    self.moe_late_pairs += 1
                    if late_pair and len(singles) == 1:
                        # The first delivery itself can cancel the waiting job
                        # and make the poll ineligible. Release its claimed slot.
                        seq, waiting, _ = singles[0]
                        if waiting.cancelled is not None and waiting.cancelled():
                            finish(seq, waiting, "cancelled", keep=False)
                            singles = []
                # With independent multi-token stream calls there is nothing to batch
                # beside the first prompt. Holding it for the final decode makes the
                # shortest request wait for all the longer ones. Keep single-row joins.
                separate = (streams and not order and (not self.prefill_batch or self.prefill_batch_long)
                            and len(singles) > 1
                            and all(len(job.ids) - keep > 1 for _, job, keep in singles))
                # Preserve the scheduler's fresh order, including unmatched prompts
                # at the front of a paired wave. Active one-token joins stay intact.
                if self._moe_ordered and delayed_groups is not None:
                    if delayed_groups and len(singles) > len(delayed_groups):
                        self.moe_ordered_steps += 1
                    separate |= not order
                # Holding the first single for the final decode would run the longer
                # prompt first. Preserve both serial calls unless testing the prefix.
                short_wave = (short_wave and self.prefill_batch and streams
                              and len(singles) == 2 and not pending and not order)
                prefix = self._profile_prefix_batches(singles) if short_wave and self._profile_prefix else None
                if prefix:
                    # Preserve fresh for cleanup on any failed native call or callback.
                    # The first call touches both slots but produces only stream 0's token.
                    active.update((sq, other) for sq, other, _ in singles)
                    for (sq, other, _), part in zip(singles, prefix, strict=True):
                        if sq == 1 and other.cancelled is not None and other.cancelled():
                            finish(sq, other, "cancelled", keep=False)
                            continue
                        observer = self.observer
                        if observer is not None:
                            started = time.perf_counter()
                        pick, = self._decode(part)
                        if observer is not None:
                            observer(0, len(part), part[0][1], time.perf_counter() - started)
                        take(sq, other, pick)
                elif short_wave:
                    separate = True
                for seq, job, keep in (() if prefix else singles):
                    if delayed_groups and seq in delayed_groups:
                        deliver_group(delayed_groups[seq])
                        continue
                    # KG3: with one KV stream per sequence a prompt beside others' rows would split the call into passes
                    if (not separate and len(job.ids) - keep <= room
                            and not (streams and (rows or batched) and len(job.ids) - keep > 1)):
                        rows += [(t, j, seq, j == len(job.ids) - 1) for j, t in enumerate(job.ids) if j >= keep]
                        room -= len(job.ids) - keep
                        batched.append((seq, job))
                    else:  # too long to share this call: its own prefill first
                        active[seq] = job
                        if short_wave and job.cancelled is not None and job.cancelled():
                            finish(seq, job, "cancelled", keep=False)
                            continue
                        take(seq, job, self._prefill(job.ids, seq, keep))
                if (short_wave and self.compact_rows == compact_before + 2 and not self.full_fallback_rows
                        and all(job.first_ns and job.reason != "cancelled" for _, job, _ in singles)):
                    self.profile_short_steps += 1
                    if prefix:
                        self.profile_prefix_steps += 1
                # The ordinary admission poll and every prefill above stay in their original order.
                # While those prompts ran the early streams' first tokens were waiting in rows.
                # Append the late streams' first tokens once, in place, before that same native call.
                joined = 0
                joint_slots = []
                if (try_join or handoff is not None) and order:
                    try_join = False
                    if (fresh and not pending and not batched and len(active) == len(served)
                            and len(order) == decode_rows == len(rows)
                            and (handoff is None or len(order) == len(handoff["early"]))
                            and self._join_ready(order, fresh, active, handoff=handoff is not None)):
                        joined = len(fresh)
                        for seq, job, _ in fresh:
                            rows.append((job.tokens[0], len(job.ids), seq, True))
                            order.append(seq)
                            offers.append(([], 0))
                            ks.append(0)
                            real.append(0)
                        decode_rows = len(rows)
                        if handoff is not None:
                            joint_slots = [len(active[seq].ids) for seq in order]
                prompt_rows = len(rows) - decode_rows
                fillers: list[tuple[int, int]] = []
                # A recurrent stream cannot rewind the placeholder rows below.
                if streams and not self.recurrent and order and not batched and max(order) - min(order) + 1 > len(order):
                    # KG3: llama.cpp splits a call over KV streams into a pass per run of consecutive sequence ids; a
                    # free id between running ones gets placeholder rows (the BOS token past what its stream holds,
                    # no logits), removed again after the step, so the step stays one pass. Computed after this
                    # step's own prompt calls, from llama.cpp's own record of each stream.
                    per = len(rows) // len(order)
                    by_seq: dict[int, list[tuple[int, int, int, bool]]] = {}
                    for row in rows:
                        by_seq.setdefault(row[2], []).append(row)
                    bos = max(0, int(self.L.llama_vocab_bos(self.vocab)))
                    rows = []
                    for sq in range(min(order), max(order) + 1):
                        if sq in by_seq:
                            rows += by_seq[sq]
                            continue
                        held = int(self.L.llama_memory_seq_pos_max(self.memory, sq)) + 1
                        if held + per > self.seq_ctx:  # a full stream gives up its kept prefix for the placeholder
                            self.L.llama_memory_seq_rm(self.memory, sq, -1, -1)
                            self._kept.pop(sq, None)
                            held = 0
                        rows += [(bos, held + j, sq, False) for j in range(per)]
                        fillers.append((sq, held))
                if rows and learning is not None:
                    threads = decision["threads"]
                    # The learned trials priced only one real decode row per sequence. Draft selection,
                    # padding and late admissions above finish before this test of the actual call.
                    if (not fresh and not pending and not fillers and not modelled and len(rows) == len(order)
                            and len(order) <= learning.max_rows and not self.pilot.last_fallback):
                        band = int(ctx) // learning.bin_size
                        if all((len(active[s].ids) + len(active[s].tokens)) // learning.bin_size == band
                               for s in order):
                            threads = learning.choose(ctx, self.pilot.load.foreign, threads, len(order))
                    if threads != self.threads:
                        self.set_threads(threads)
                started = time.perf_counter()
                try:
                    picks = self._decode(rows) if rows else []
                    seconds = time.perf_counter() - started
                finally:
                    for sq, held in fillers:  # Idle streams are outside active's failure cleanup.
                        if not self.L.llama_memory_seq_rm(self.memory, sq, held, -1):
                            self.L.llama_memory_seq_rm(self.memory, sq, -1, -1)
                            self._kept.pop(sq, None)
                if self.policy is not None and decode_rows and not batched:  # a prompt in the call is not a step's price
                    self.policy.observe_step(len(rows) if tail_enabled else decode_rows, seconds, any(ks))
                if self.observer is not None and rows:  # AG10: the agent's world model learns every step's price
                    # Gap fillers execute in the decode batch and carry no request prompt.
                    self.observer(len(rows) - prompt_rows, prompt_rows,
                                  sum(len(j.ids) + len(j.tokens) for j in active.values()), seconds)
                self.steps += 1
                at = produced = 0
                verified = (verifier.settle(self, order, active, rectangle, picks)
                            if rectangle is not None else None)
                for seq, (drafts, bucket), k, r in zip(order, offers, ks, real):
                    job = active[seq]
                    pos = len(job.ids) + len(job.tokens) - 1
                    verify = min(k, job.limit - len(job.tokens) - 1) if tail else k
                    new = (verified[at // (k + 1)] if verified is not None else
                           accept(list(drafts[:verify]), picks[at:at + verify + 1]))
                    at += k + 1
                    produced += len(new)
                    if seq in modelled:
                        self.drafter.settle(seq, r, min(r, len(new) - 1))
                    elif r and self.policy is not None:  # PAD1's guesses are not the drafts' acceptance
                        self.policy.observe_drafts(bucket, r, min(r, len(new) - 1))
                    if k and verified is None:
                        self.L.llama_memory_seq_rm(self.memory, seq, pos + len(new), -1)  # rejected positions
                    for token in new:
                        if take(seq, job, token):
                            break
                if self.drafter is not None and order and not batched:  # DM1: what this step cost and made
                    self.drafter.end_step(seconds, len(order), decode_rows - len(order), produced)
                if self.pilot is not None and rows:
                    acc = (self.drafter.stop.accepted / self.drafter.stop.drafted
                           if self.drafter is not None and self.drafter.stop.drafted else None)
                    self.pilot.observe(seconds, produced + len(batched), arrived, acc)
                    arrived = 0
                for seq, job in batched:  # each prompt asked for logits at its last position only
                    active[seq] = job
                    take(seq, job, picks[at])
                    at += 1
                if lead and len(fresh) == lead and all(job.first_ns for _, job, _ in fresh):
                    self.moe_leads += 1
                if defer_odd and len(fresh) == len(queue) and all(job.first_ns for _, job, _ in fresh):
                    if not self._profile_regroup:
                        self.moe_cohort_deferrals += 1
                    elif not self.full_fallback_rows:
                        self.profile_regroups += 1
                if handoff is not None:
                    self._record_handoff(handoff, joint_slots if not self.full_fallback_rows else [])
                elif joined:
                    self.moe_join_steps += 1
                    self.moe_join_early += len(order) - joined
                    self.moe_join_late += joined
                if self.pool is not None:  # SP1: what every running sequence's cells hold now
                    with self._lock:
                        for seq, job in active.items():
                            self.pool.sync(seq, job.full_context(), job.limit - len(job.tokens),
                                           length=len(job.ids) + len(job.tokens) - 1)
        finally:
            if verifier is not None:
                verifier.discard()
            if scope is not None:
                scope.end()
            # A bad prompt or failed first call can strand later reserved streams
            # before they enter active. Their KV must not survive the failed step.
            active.update((sq, other) for sq, other, _ in fresh if other.reason is None)
            for seq in list(active):  # a run that ends here leaves no KV it cannot vouch for
                finish(seq, active[seq], active[seq].reason or "cancelled", keep=False)
        if cohort is not None:
            started, group, applied = cohort
            if all(j.reason in ("eos", "length") and started < j.first_ns <= j.finished_ns for j in group):
                seconds = (max(j.finished_ns for j in group) - started) / 1e9
                firsts = sorted((j.first_ns - started) / 1e6 for j in group)
                admission_observer(started, tuple(len(j.ids) for j in group), group[0].limit,
                                   sum(len(j.tokens) for j in group) / seconds,
                                   firsts[(95 * len(group) + 99) // 100 - 1], applied)
        return served

    # --- the quality gate ---------------------------------------------------------------------------------------------
    def chunk_nll(self, ids: list[int], lead: list[int]) -> float:
        """Mean next-token negative log-likelihood of `ids[1:]` after `lead + ids[:-1]`, in one multi-position decode
        (the verify path), as `numeric_choice.nll_per_chunk` scores a chunk."""
        np = self.np
        self._clear()
        tokens = lead + ids[:-1]
        b = self._batch_for(len(tokens))
        for i, token in enumerate(tokens):
            b.token[i], b.pos[i], b.n_seq_id[i], b.logits[i] = token, i, 1, int(i >= len(lead))
            b.seq_id[i][0] = 0
        if self.L.llama_decode(self.ctx, b) != 0:
            raise RuntimeError("llama_decode failed")
        total = 0.0
        for j, target in enumerate(ids[1:]):
            row = np.ctypeslib.as_array(self.L.llama_get_logits_ith(self.ctx, len(lead) + j),
                                        shape=(self.n_vocab,)).astype(np.float64)
            top = row.max()
            total += float(top + math.log(np.exp(row - top).sum()) - row[target])
        self._clear()
        return total / (len(ids) - 1)

    def summary(self) -> dict[str, Any]:
        return {"engine": "ggml", "engine_version": ENGINE_VERSION, "settings": dict(self.settings),
                "gpu": {"layers": self.gpu_layers, "split": SPLIT} if self.gpu_layers else None,
                "threadpool_poll": POLL if self._threadpool else None,
                "threads": self.threads, "sequences": self.seqs,
                "sequence_tokens": self.seq_ctx, "steps": self.steps,
                "recurrent": self.recurrent,
                "prefill_batch": {"enabled": self.prefill_batch, "calls": self.prefill_batch_calls,
                                  "mode": ("long-444" if self.prefill_batch_long else "all") if self.prefill_batch else "off",
                                  **({"long_shape_hits": {"2": self.prefill_long_pairs, "4": self.prefill_long_quads}}
                                     if self.prefill_batch_long else {}),
                                  **({"moe_column_calls": self.moe_column_calls}
                                     if self._moe_prompt_batch is not None else {}),
                                  **({"moe_ordered_steps": self.moe_ordered_steps} if self._moe_ordered else {}),
                                  **({"moe_triples": self.moe_triples} if self._moe_triple else {}),
                                  **({"moe_leads": self.moe_leads} if self._moe_lead else {}),
                                  **({"moe_bin_moves": self.moe_bin_moves} if self._moe_bins else {}),
                                  **({"moe_cohort_deferrals": self.moe_cohort_deferrals} if self._moe_cohort else {}),
                                  **({"moe_join_steps": self.moe_join_steps, "moe_join_early": self.moe_join_early,
                                      "moe_join_late": self.moe_join_late} if self._moe_join else {}),
                                  **({"moe_short_triples": self.moe_short_triples,
                                      "moe_short_quads": self.moe_short_quads} if self._moe_short or self._moe_odd else {}),
                                  **({"moe_bursts": self.moe_bursts} if self._moe_burst else {}),
                                  **({"moe_late_pair_checks": self.moe_late_pair_checks,
                                      "moe_late_pairs": self.moe_late_pairs} if self._moe_late_pair else {}),
                                  **({"moe_handoff_checks": self.moe_handoff_checks,
                                      "moe_handoff_initial": self.moe_handoff_initial,
                                      "moe_handoff_early": self.moe_handoff_early,
                                      "moe_handoff_arrived": self.moe_handoff_arrived,
                                      "moe_handoff_joint": self.moe_handoff_joint,
                                      "moe_handoff_events": self.moe_handoff_events or []} if self._moe_handoff else {}),
                                  "prompts": self.prefill_batch_prompts, "rows": self.prefill_batch_rows},
                **({"pack": {"calls": self.pack_calls, "prompts": self.pack_prompts, "rows": self.pack_rows,
                             "ubatch": self.admission_ubatch, "batch": self.batch_cap,
                             "early_prefill": self._early_prefill, "early_tokens": self.early_tokens,
                             "column_batch": self._prompt_batch is not None,
                             "pk2": getattr(self, "pk2", {})}} if self.pack else {}),
                "prefix_reuse": {"on": self.prefix_reuse, "prompt_tokens": self.prompt_tokens,
                                 "reused_tokens": self.reused_tokens},
                **({"shared_pool": self.pool.summary()} if self.pool is not None else {}),
                **({"kernels": self.kg} if getattr(self, "kg", None) else {}),
                **({"w4": self.w4} if getattr(self, "w4", None) else {}),
                "argmax_on_device": getattr(self, "_argmax_only", None) is not None,
                "argmax_rows": {"compact": self.compact_rows, "fallback": self.full_fallback_rows},
                **({"kg4_scope": self.kg4_scope.status()} if self.kg4_scope is not None else {}),
                **({"padding": {"to": {str(k): v for k, v in self.pad_to.items()}, "guesses": self.padded,
                                "step_ms_by_tokens": {str(k): round(v * 1000, 2) for k, v in self.pad_prices.items()}}}
                   if self.pad_prices else {}),
                **({"pilot": self.pilot.status()} if self.pilot is not None else
                   {"pilot": {"active": False, "reason": self.pilot_refused}} if self.pilot_refused else {}),
                **({"draft_model": self.drafter.summary()} if self.drafter is not None else
                   {"draft_model": {"refused": self.draft_refused}} if self.draft_refused else {}),
                **({"speculation": self.policy.summary()} if self.policy is not None else {"speculation": "off"})}

    def close(self) -> None:
        if getattr(self, "pilot", None) is not None:
            self.pilot.close()
        if getattr(self, "drafter", None) is not None:
            self.drafter.close()
            self.drafter = None
        self.close_context()
        if getattr(self, "model", None):
            if getattr(self, "_owns_model", True):
                self.L.llama_model_free(self.model)
            self.model = None

    def close_context(self) -> None:
        """Free the context, its KV cache, batch and thread pool; the loaded model stays."""
        self._prompt_batch = None
        if getattr(self, "batch", None) is not None:
            self.L.llama_batch_free(self.batch)
            self.batch = None
        if getattr(self, "_threadpool", None) and getattr(self, "ctx", None):
            try:
                self._free_pool()
            except Exception:  # noqa: BLE001 - freeing the context frees what is left
                pass
            self._threadpool = None
        if getattr(self, "ctx", None):
            self.L.llama_free(self.ctx)
            self.ctx = None

    def kv_cell_bytes(self, context: int | None = None) -> int:
        """Effective bytes per token, including fixed recurrent state at this context length."""
        def meta(key: str) -> str | None:
            buf = __import__("ctypes").create_string_buffer(256)
            n = self.L.llama_model_meta_val_str(self.model, key.encode(), buf, len(buf))
            return buf.value.decode() if n > 0 else None

        layers, kv_heads = self.L.llama_model_n_layer(self.model), self.L.llama_model_n_head_kv(self.model)
        arch = meta("general.architecture") or ""
        fallback = self.L.llama_model_n_embd(self.model) // max(1, self.L.llama_model_n_head(self.model))
        k_len = int(meta(f"{arch}.attention.key_length") or fallback)
        v_len = int(meta(f"{arch}.attention.value_length") or k_len)
        if self.settings.get("kv_q8"):  # Q8_0: 34 bytes per 32 values
            unit = kv_heads * ((k_len + 31) // 32 + (v_len + 31) // 32) * 34
        else:
            unit = kv_heads * (k_len + v_len) * (4 if self.settings.get("kv_f32") else 2)
        if self.recurrent and arch in ("qwen35", "qwen35moe"):
            from .ggml_memory import qwen35_memory

            context = self.seq_ctx if context is None else context
            inner, state, groups, conv = (
                int(meta(f"{arch}.ssm.{name}") or 0)
                for name in ("inner_size", "state_size", "group_count", "conv_kernel")
            )
            # The native metadata API omits layer masks. Use an upper bound
            # that also covers models whose masks override the default layout.
            snapshots = self._verification.plan.depth if self._verification is not None else 0
            per_sequence = qwen35_memory(layers, unit, context, inner=inner,
                                         state=state, groups=groups, conv=conv, snapshots=snapshots)
            return -(-per_sequence // context)
        return layers * unit


SETTINGS = tuple({"flash_attn": fa, "kv_unified": unified, "kv_f32": f32}
                 for fa in (False, True) for unified in (False, True) for f32 in (False, True))


# The extended FFN caches use up to 26 GiB, leaving room for Q8 KV at 32 x 2048.
# This is an opt-in numerical candidate. The qualification reference keeps FP16.
if os.environ.get("IRONMULE_ROTATE") in ("4", "5", "7", "8"):
    # The FFN-only cache fits next to 32 short FP16 streams on the 80 GB A100.
    # Exclude F32 candidates here. They would exceed the available memory.
    _short_ffn = os.environ["IRONMULE_ROTATE"] in ("4", "7", "8") and SEQ_CTX <= 1280
    SETTINGS = tuple({"flash_attn": True, "kv_unified": unified, "kv_f32": False,
                      **({} if _short_ffn else {"kv_q8": True})} for unified in (False, True))


KV_F32_MARGIN = 1.08


def rank_settings(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The autotune's order: highest score first, a float32 KV cache's score divided by KV_F32_MARGIN."""
    return sorted(rows, key=lambda row: -row["score"] / (KV_F32_MARGIN if row.get("kv_f32") else 1.0))


def autotune(gguf: str, steps: int = 24, repeats: int = 3) -> dict[str, Any]:
    """GG1 (amendment of 2026-11-10): llama.cpp's flash attention and unified KV cache, each on and off, timed on a fixed
    synthetic workload (up to 8 configured sequences of a fixed 64-token prompt and one sequence alone, `steps` decode steps each,
    median of `repeats`); the setting with the highest geometric mean of the two rates."""
    rows = []
    # W4 keeps a tile-order copy per weight address for the process lifetime.
    # Reloading the weights for every KV layout can fill the device with stale
    # copies. Rank the layouts on a single model with one measured matmul plan.
    # The qualification children still load and check each candidate independently.
    reuse = bool(KG_LIB and os.environ.get("IRONMULE_W4_TABLE"))
    engine = None
    try:
        for setting in SETTINGS:
            if engine is None:
                engine = GgmlEngine(gguf, speculate=False, **setting)
            else:
                engine.reconfigure(engine.seqs, setting)
            prompt = (engine.tokenize(CHECK_TEXT) * 8)[:64]
            rates = {}
            wide = min(8, engine.seqs)
            for width in dict.fromkeys((wide, 1)):
                times = []
                for _ in range(repeats):
                    engine.L.llama_memory_clear(engine.memory, True)
                    engine._decode([(t, j, seq, j == len(prompt) - 1) for seq in range(width)
                                    for j, t in enumerate(prompt)])
                    started = time.perf_counter()
                    for k in range(steps):
                        engine._decode([(prompt[k % len(prompt)], len(prompt) + k, seq, True) for seq in range(width)])
                    times.append(time.perf_counter() - started)
                rates[str(width)] = width * steps / statistics.median(times)
            rows.append({**setting, "tokens_per_s": rates, "score": math.sqrt(rates[str(wide)] * rates["1"])})
            # Reopen only the context for a recurrent model. Loading all MoE
            # experts for every layout can dominate the actual measurements.
            if not reuse and not getattr(engine, "recurrent", False):
                current, engine = engine, None
                current.close()
    finally:
        if engine is not None:
            engine.close()
    # ST1 (2026-11-15): a float32 KV cache moves twice the bytes per attended token, which a 64-token tuning context
    # does not show: it ranks first only where it beats the rest by KV_F32_MARGIN (two fresh starts on the 4-vCPU Xeon
    # ranked it first and third on 1-6 % noise, and it then served 30 % slower at the context of real requests)
    rows = rank_settings(rows)
    return {"order": [{k: row[k] for k in SETTING_KEYS if k in row} for row in rows], "measured": rows}


# --- SEQ1: the engine chooses how many sequences it serves at once (owner, 2026-11-13: "like an agent") ----------------
WIDTHS = (8, 16, 32, 64)  # the sequence counts it may choose; fewer only where 8 does not fit the memory
WIDTH_GAIN = 1.10  # a doubling must buy at least 10 % more tokens per second, else the memory is not spent
WIDTH_VERSION = 3  # 2 (AG10): also the default setting and a longer context; 3: and the prefill's price
AGENT_LONG_CTX = 512


def _cgroup_memory() -> tuple[int, int] | None:
    """(limit, usage) of this process's memory cgroup (v2 `memory.max`, v1 `memory.limit_in_bytes`), or None."""
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        _, controllers, path = line.split(":", 2)
        if controllers == "":  # v2
            folder, names = Path("/sys/fs/cgroup") / path.lstrip("/"), ("memory.max", "memory.current")
        elif "memory" in controllers.split(","):  # v1
            folder, names = Path("/sys/fs/cgroup/memory") / path.lstrip("/"), ("memory.limit_in_bytes",
                                                                              "memory.usage_in_bytes")
        else:
            continue
        try:
            limit, usage = ((folder / name).read_text().strip() for name in names)
            if not (limit.isdigit() and int(limit) < 2**60):
                continue
            # page cache of files on disk can be reclaimed, and the cgroup counts it as used: a GGUF just read stays
            # cached (and is counted once more as the model's own bytes); shared memory (tmpfs) cannot be reclaimed
            stat = dict(line.split() for line in (folder / "memory.stat").read_text().splitlines() if " " in line)
            cache = int(stat.get("total_cache", stat.get("file", 0)))
            shmem = int(stat.get("total_shmem", stat.get("shmem", 0)))
            return int(limit), max(0, int(usage) - max(0, cache - shmem))
        except (OSError, ValueError):
            continue
    return None


def memory_bytes() -> tuple[int, int]:
    """(available, total) bytes this process may use: /proc/meminfo, narrowed by the memory cgroup's limit where one is
    set (a container's limit can be below the host's memory), else half of physical memory."""
    try:
        values = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            name, _, rest = line.partition(":")
            values[name] = int(rest.split()[0]) * 1024
        available, total = values["MemAvailable"], values["MemTotal"]
    except (OSError, KeyError, ValueError, IndexError):
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        available = total // 2
    group = _cgroup_memory()
    if group is not None:
        limit, usage = group
        available, total = min(available, max(0, limit - usage)), min(total, limit)
    return available, total


def gpu_memory_bytes(devices: str | None = None) -> tuple[int, int] | None:
    """Free and total memory from the same GGML registry that runs the model.

    A selected CUDA worker may remap a physical index or UUID. Query its registry in a
    child before opening the model, never sum cards from another provider by host index.
    """
    rows = ggml_devices()
    if devices is not None:
        if not rows or any(row["provider"] != "cuda" for row in rows):
            return None
        if devices != os.environ.get("CUDA_VISIBLE_DEVICES"):
            import subprocess
            query = "import json;from ironmule_devices import ggml_devices;print(json.dumps(ggml_devices()))"
            try:
                proc = subprocess.run([sys.executable, "-c", query], capture_output=True, text=True, check=True,
                                      env={**os.environ, "CUDA_VISIBLE_DEVICES": devices}, timeout=15)
                rows = json.loads(proc.stdout)
            except (OSError, ValueError, subprocess.SubprocessError):
                return None
            if any(row["provider"] != "cuda" for row in rows):
                return None
    if SPLIT == "none":
        rows = rows[:1]  # llama.cpp's main GPU is device 0
    if not rows or any(not (0 <= row["free_memory"] <= row["total_memory"] and row["total_memory"] > 0) for row in rows):
        return None
    return sum(row["free_memory"] for row in rows), sum(row["total_memory"] for row in rows)


def fitting_widths(cell_bytes: int, seq_ctx: int, model_bytes: int, available: int, total: int,
                   *, max_seqs: int = WIDTHS[-1]) -> list[int]:
    """The widths whose KV cache (every sequence `seq_ctx` tokens long) fits beside the model and a reserve of a tenth of
    the machine's memory (at least 1.5 GiB); 8 or the largest of 4, 2, 1 that fits where none of WIDTHS does."""
    budget = available - model_bytes - max(int(1.5 * 2**30), total // 10)
    fits = [w for w in WIDTHS if w <= max_seqs and w * seq_ctx * cell_bytes <= budget]
    if fits:
        return fits
    small = [w for w in (4, 2, 1) if w <= max_seqs and w * seq_ctx * cell_bytes <= budget]
    return [small[0] if small else 1]


def decide_width(rates: dict[int, float]) -> int:
    """From the measured tokens per second per width: start at the narrowest, double while that buys WIDTH_GAIN."""
    widths = sorted(rates)
    chosen = widths[0]
    for wider in widths[1:]:
        if rates[wider] >= WIDTH_GAIN * rates[chosen]:
            chosen = wider
        else:
            break
    return chosen


def measure_widths(gguf: str, settings: dict[str, bool], seq_ctx: int, widths: Sequence[int], steps: int = 16,
                   repeats: int = 3, long_ctx: int = 0, experience: dict | None = None) -> dict[str, Any]:
    """Tokens per second of every width at full load on this machine: per width one context on the same loaded model,
    each sequence a 64-token prompt, then `steps` decode steps of every sequence, median of `repeats`."""
    first = GgmlEngine(gguf, seqs=min(widths), seq_ctx=seq_ctx, speculate=False, **settings)
    out: dict[str, Any] = {"cell_bytes": first.kv_cell_bytes(), "rates": {}, "step_s": {}, "step_one_s": {},
                           "settings": dict(settings)}
    model = first.model
    try:
        prompt = (first.tokenize(CHECK_TEXT) * 8)[:64]
        for index, width in enumerate(sorted(widths)):
            # one context at a time: the previous one's KV cache is freed before the next is allocated
            if not index:
                engine = first
            elif KG_LIB and os.environ.get("IRONMULE_W4_TABLE"):
                # Price width alone. A second W4 race would change the comparison
                # and repeat the same model's entire matmul calibration.
                started = time.perf_counter()
                first.reconfigure(width, settings)
                first.context_build_s = time.perf_counter() - started
                engine = first
            else:
                engine = GgmlEngine(gguf, seqs=width, seq_ctx=seq_ctx, speculate=False, model=model, **settings)
            try:
                times = []
                for _ in range(repeats):
                    engine._clear()
                    rows = [(t, j, seq, j == len(prompt) - 1) for seq in range(width) for j, t in enumerate(prompt)]
                    for start in range(0, len(rows), seq_ctx):
                        engine._decode(rows[start:start + seq_ctx])
                    started = time.perf_counter()
                    for k in range(steps):
                        engine._decode([(prompt[k % len(prompt)], len(prompt) + k, seq, True) for seq in range(width)])
                    times.append(time.perf_counter() - started)
                out["rates"][str(width)] = width * steps / statistics.median(times)
                out["step_s"][str(width)] = statistics.median(times) / steps
                ones = []  # AG10: one row on the same context, the agent's world model's other end
                for repeat in range(repeats):
                    if getattr(engine, "recurrent", False):
                        if repeat:
                            # Recreate the same predecessor state outside the
                            # timer. A recurrent memory cannot rewind a suffix.
                            engine._clear()
                            prefix = prompt + [prompt[k % len(prompt)] for k in range(steps)]
                            for seq in range(width):
                                engine._decode([(t, j, seq, j == len(prefix) - 1) for j, t in enumerate(prefix)])
                    else:
                        engine.L.llama_memory_seq_rm(engine.memory, 0, len(prompt) + steps, -1)
                    started = time.perf_counter()
                    for k in range(steps):
                        engine._decode([(prompt[k % len(prompt)], len(prompt) + steps + k, 0, True)])
                    ones.append(time.perf_counter() - started)
                out["step_one_s"][str(width)] = statistics.median(ones) / steps
                # AG10: the same full-load step at a longer context, so the agent's world model knows what a step
                # pays per attended KV token under these settings (flash attention or not differ most here)
                if long_ctx and long_ctx + steps <= seq_ctx:
                    engine._clear()
                    longer = (prompt * (long_ctx // len(prompt) + 1))[:long_ctx]
                    rows = [(t, j, seq, j == long_ctx - 1) for seq in range(width) for j, t in enumerate(longer)]
                    started = time.perf_counter()
                    for start in range(0, len(rows), seq_ctx):
                        engine._decode(rows[start:start + seq_ctx])
                    out.setdefault("prefill_per_1k", {})[str(width)] = (time.perf_counter() - started) / (len(rows) / 1000)
                    started = time.perf_counter()
                    for k in range(steps):
                        engine._decode([(longer[k % long_ctx], long_ctx + k, seq, True) for seq in range(width)])
                    out.setdefault("step_long_s", {})[str(width)] = (time.perf_counter() - started) / steps
                    out["long_ctx"], out["short_ctx"] = long_ctx, len(prompt)
                if experience:
                    # Before adding a new width to AG10, compare its real greedy outputs to the
                    # local incumbent's at this workload. Different arrival limits can change matmul paths.
                    engine._clear()
                    length = experience["prompt_tokens"]
                    jobs = []
                    for index in range(experience["concurrency"]):
                        ids = engine.tokenize(f"Check {index}. List the next numbers after {index + 2}. ")
                        jobs.append(Job((ids * ((length + len(ids) - 1) // len(ids)))[:length], 6))
                    engine.run(jobs)
                    outputs = [(job.reason, job.tokens) for job in jobs]
                    if all(reason in ("length", "eos") and tokens for reason, tokens in outputs):
                        out.setdefault("output_digests", {})[str(width)] = hashlib.sha256(
                            json.dumps(outputs).encode()).hexdigest()
                if experience and width in experience["widths"]:
                    # Imported predictions decide which additional point to measure. Only the local
                    # decode time enters the agent. Benchmark throughput is never a per-step cost.
                    length = experience["prompt_tokens"]
                    rows_now = min(experience["concurrency"], width)
                    context = (prompt * ((length + len(prompt) - 1) // len(prompt)))[:length]
                    prices = []
                    for _ in range(repeats):
                        engine._clear()
                        for seq in range(rows_now):
                            engine._decode([(t, j, seq, j == length - 1) for j, t in enumerate(context)])
                        began = time.perf_counter()
                        for k in range(steps):
                            engine._decode([(prompt[k % len(prompt)], length + k, s, True) for s in range(rows_now)])
                        prices.append((time.perf_counter() - began) / steps)
                    out.setdefault("workload_steps", {})[str(width)] = {
                        "rows": rows_now, "kv": rows_now * (length + (steps - 1) // 2),
                        "seconds": statistics.median(prices)}
            finally:
                releasing = time.perf_counter()
                engine.close_context()
                out.setdefault("context_release_s", {})[str(width)] = time.perf_counter() - releasing
                out.setdefault("context_build_s", {})[str(width)] = engine.context_build_s
    finally:
        first.close_context()
        first.L.llama_model_free(model)
    return out


WIDTH_CHILD = r"""
import json, sys
from ironmule.ggml_engine import measure_widths
data = json.loads(sys.stdin.read())
print(json.dumps(measure_widths(sys.argv[1], data["settings"], data["seq_ctx"], data["widths"],
                                long_ctx=data.get("long_ctx", 0), experience=data.get("experience"))))
"""

CELL_CHILD = r"""
import json, os, sys
# Only the layout and model metadata enter kv_cell_bytes. The width
# measurement runs the real calibration in its own process.
os.environ["IRONMULE_PK2"] = "0"
from ironmule.ggml_engine import GgmlEngine
data = json.loads(sys.stdin.read())
engine = GgmlEngine(sys.argv[1], seqs=1, seq_ctx=256, speculate=False, kernel_mask=False, **data["settings"])
print(json.dumps({"cell_bytes": engine.kv_cell_bytes(data.get("seq_ctx"))}))
engine.close()
"""


def _kernel_digest() -> str | None:
    """Empty for stock kernels, a content hash for a pinned library, or None for an unresolved loader path."""
    name = os.environ.get("IRONMULE_KG_LIB")
    if not name:
        return ""
    path = Path(name)
    if path.is_absolute() and path.is_file():
        try:
            return file_sha256(str(path))
        except OSError:
            pass
    return None


def choose_sequences(gguf: str, settings: dict[str, bool] | None = None, *, seq_ctx: int | None = None,
                     cache: Path | None = None, root: Path | None = None, device: str | None = None,
                     extra_bytes: int = 0, experience_root: Path | None = None) -> dict[str, Any]:
    """SEQ1: how many sequences the engine serves, chosen on this machine. It sees the memory the KV cache may take at
    the request length it promises (`seq_ctx`), measures the widths that fit (`measure_widths`), and keeps doubling
    while a doubling buys `WIDTH_GAIN` (`decide_width`). Remembered per GGUF, settings, request length, engine and
    machine, so a changed machine or model is measured again. IRONMULE_GGML_MAX_SEQS bounds GPU width
    calibration when additional caches need VRAM. A fixed IRONMULE_GGML_SEQS skips automatic selection."""
    import subprocess

    settings = {k: bool(v) for k, v in (settings or {}).items() if k in SETTING_KEYS}
    seq_ctx = seq_ctx or SEQ_CTX
    available, total = memory_bytes()
    on_gpu = gpu_layers() > 0
    max_seqs = WIDTHS[-1]
    if on_gpu:  # MG2: the KV cache and the weights live in the GPU's memory
        max_seqs = int(os.environ.get("IRONMULE_GGML_MAX_SEQS") or max_seqs)
        if max_seqs < 1:
            raise ValueError("IRONMULE_GGML_MAX_SEQS must be positive")
        found = gpu_memory_bytes(device)
        if found is None:
            return {"sequences": 1, "memory": "gpu-unknown", "seq_ctx": seq_ctx,
                    "reason": "visible GGML device memory unavailable; width measurement skipped"}
        available, total = found
    # Under generated matmuls even the default attention setting can change answers. AG10 may then
    # vary width only within the settings actually chosen by the gate.
    kernel = _kernel_digest()
    default_alternative = kernel == ""
    model_digest = file_sha256(gguf)
    machine = machine_key()
    experience = None
    if experience_root is not None and on_gpu:
        from .gpu_experience import suggest

        experience = suggest(experience_root, model_digest, ggml_devices(), machine, seq_ctx)
    key_parts = [model_digest, settings, seq_ctx, ENGINE_VERSION, WIDTH_VERSION, WIDTHS, default_alternative,
                 int(extra_bytes) >> 28, WIDTH_GAIN, machine, device, round(total / 2**30)]
    if max_seqs < WIDTHS[-1]:
        key_parts.append({"max_seqs": max_seqs})
    if not default_alternative:
        key_parts.append(kernel)
    if experience:
        key_parts.append(experience)
    key = hashlib.sha256(json.dumps(key_parts, sort_keys=True).encode()).hexdigest()[:24]
    cache = cache or Path(os.path.expanduser("~/.cache/ironmule/ggml_gate"))
    from . import ggml_cache
    from . import ggml_gate_checkpoint as checkpoint

    cache = ggml_cache.private_root(cache)
    binding = checkpoint.binding(cache, gguf, gguf)
    stored = cache / f"width-{key}.json" if binding else None
    model_bytes = os.path.getsize(gguf) + int(extra_bytes)

    def verify_inputs():
        if (machine_key() != machine or _kernel_digest() != kernel or file_sha256(gguf) != model_digest
                or binding != checkpoint.binding(cache, gguf, gguf)):
            raise ValueError("the GGML configuration changed during width qualification")

    if kernel is not None and stored is not None and stored.exists():
        try:
            cached = ggml_cache.load(stored, "width", binding=binding)
            if (cached and cached["machine"] == machine and cached["version"] == WIDTH_VERSION
                    and cached["seq_ctx"] == seq_ctx and cached["model_bytes"] == model_bytes
                    and type(cached["sequences"]) is int and cached["sequences"] in cached["fitting"]
                    and cached["fitting"] == fitting_widths(cached["cell_bytes"], seq_ctx, model_bytes,
                                                            available, total, max_seqs=max_seqs)):
                verify_inputs()
                return cached
        except (OSError, ValueError, KeyError, TypeError):
            pass
    root = root or Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")])),
           "HF_HUB_OFFLINE": "1",
           "IRONMULE_PILOT": "0"}  # SEQ1: its engines measure widths; the Pilot is not part of that
    env.pop("IRONMULE_GGML_SEQS", None)
    env["IRONMULE_CUDA_GRAPHS_ROWS"] = "1"  # GR3: one-row graphs in the measuring children (see the gate's children)
    if device is not None:  # MG2: a worker per GPU; measure on one of them
        env["CUDA_VISIBLE_DEVICES"] = device
    started = time.perf_counter()

    def child(code: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        verify_inputs()
        try:
            done = subprocess.run([sys.executable, "-c", code, gguf], env=env, input=json.dumps(payload),
                                  capture_output=True, text=True, timeout=3600, check=False)
            return json.loads(done.stdout.strip().splitlines()[-1]) if done.returncode == 0 else None
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            return None
        finally:
            # Even a failed child cannot choose a fallback for a different GPU.
            verify_inputs()

    cell = child(CELL_CHILD, {"settings": settings, "seq_ctx": seq_ctx})
    record: dict[str, Any] = {"seq_ctx": seq_ctx, "memory_available": available, "memory_total": total,
                              "memory": "gpu" if on_gpu else "host",
                              "model_bytes": model_bytes, "gain_rule": WIDTH_GAIN, "machine": machine_key(),
                              "version": WIDTH_VERSION}
    if max_seqs < WIDTHS[-1]:
        record["max_seqs"] = max_seqs
    fallback = min(SEQS, max_seqs)
    if cell is None:
        return {**record, "sequences": fallback,
                "reason": f"the KV size could not be read; {fallback} sequences as before"}
    widths = fitting_widths(cell["cell_bytes"], seq_ctx, model_bytes, available, total, max_seqs=max_seqs)
    record.update(cell_bytes=cell["cell_bytes"], fitting=widths)
    trial_widths = widths
    if experience:
        # Every width is bounded by the local KV budget. The default single-width
        # emergency fallback has no headroom for exploratory allocations.
        budget = available - model_bytes - max(int(1.5 * 2**30), total // 10)
        fitting = [w for w in experience["widths"] if w <= max(widths) and w * seq_ctx * cell["cell_bytes"] <= budget]
        if len(fitting) == 2:
            trial_widths = sorted(set(widths) | set(fitting))
        else:
            experience = None
    if len(trial_widths) == 1:
        record.update(sequences=widths[0], reason="only this width fits the memory and sequence limit")
    else:
        payload = {"settings": settings, "seq_ctx": seq_ctx, "widths": trial_widths, "long_ctx": AGENT_LONG_CTX}
        if experience:
            payload["experience"] = experience
        measured = child(WIDTH_CHILD, payload)
        if measured is None and experience:
            # An optional workload probe must not prevent the usual width qualification.
            experience = None
            payload = {"settings": settings, "seq_ctx": seq_ctx, "widths": widths, "long_ctx": AGENT_LONG_CTX}
            measured = child(WIDTH_CHILD, payload)
        if measured is None:
            return {**record, "sequences": fallback,
                    "reason": f"the width measurement failed; {fallback} sequences as before"}
        rates = {int(w): r for w, r in measured["rates"].items() if int(w) in widths}
        incumbent = decide_width(rates)
        if experience:
            digests = measured.get("output_digests", {})
            reference = digests.get(str(incumbent))
            checked = {int(w) for w, digest in digests.items() if reference and digest == reference}
            # Existing settings/widths keep their own gate and baseline; only matched new
            # widths may join the agent's choices. Unmatched anchors never train its model.
            for w in set(trial_widths) - checked:
                measured.get("workload_steps", {}).pop(str(w), None)
                if w not in widths:
                    measured["step_s"].pop(str(w), None)
                    measured["rates"].pop(str(w), None)
            record["experience_probe"] = {**experience, "locally_matched_widths": sorted(checked)}
        record.update(sequences=incumbent, rates=measured["rates"], step_s=measured["step_s"],
                      step_one_s=measured.get("step_one_s", {}), settings=settings,
                      reason="the widest width whose doubling still bought the gain rule")
        # AG10: the agent's alternatives -- the same widths under llama.cpp's default setting, which passes the gate
        # by definition and differs from flash attention in what a step pays per attended token
        alternatives = [measured]
        default = {k: False for k in DEFAULT_SETTINGS}
        if default_alternative and any(settings.values()) and os.environ.get("IRONMULE_GGML_AGENT", "1") != "0":
            other = child(WIDTH_CHILD, {"settings": default, "seq_ctx": seq_ctx, "widths": widths,
                                        "long_ctx": AGENT_LONG_CTX})
            if other is not None:
                alternatives.append(other)
        record["measured"] = alternatives
    record["seconds"] = round(time.perf_counter() - started, 1)
    verify_inputs()
    if kernel is not None and stored is not None and record["sequences"] in widths and record["machine"] == machine:
        ggml_cache.save(stored, "width", record, binding=binding)
    return record


def machine_key() -> str:
    """Bind GGML measurements to the CPU, visible backend devices and driver context."""
    import platform

    model = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    from ironmule_devices import runtime_binding

    from .ggml_binary import identity as native_identity

    binding = {**runtime_binding(ggml_devices()), "native": native_identity(),
               "argmax": os.environ.get("IRONMULE_ARGMAX", "1") != "0",
               "early_prefill": os.environ.get("IRONMULE_EARLY_PREFILL") == "1"}
    # The same generated library can select different variants after retuning.
    # Gate and width caches must follow the actual dispatch table and launch settings.
    from .prefill_trial import identity as trial_identity
    trial = trial_identity()
    if trial:
        binding["prefill_trial"] = trial
    if os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1":
        binding["reduction_trial"] = "fixed_streams_recurrent_pairs_v2"
    if "IRONMULE_PK6" in os.environ:
        binding["pk6"] = os.environ["IRONMULE_PK6"]
    if DRAFT_GROUP:
        binding["group_draft"] = 1
    if DRAFT_TAIL:
        binding["group_tail"] = {"version": 1, "rows": MAX_ROWS, "collective": COLLECTIVE}
    if os.environ.get("IRONMULE_GGML_W4_PLAN") or os.environ.get("IRONMULE_W4") == "0":
        # A stock retry may no longer recreate the failed generated library.
        # Keep older aggregate gates and width trials out of that decision.
        binding["w4_memory_policy"] = {"version": 1, "auto_attach": os.environ.get("IRONMULE_W4") != "0",
                                       "packing": os.environ.get("IRONMULE_GGML_PACK") == "1"}
    if os.environ.get("IRONMULE_KG_LIB"):
        table = os.environ.get("IRONMULE_W4_TABLE")
        if table:
            binding["w4_dispatch_sha256"] = file_sha256(table)
            binding["w4_layout_tuning"] = "one_model_v1"
        options = ("IRONMULE_MQ1", "IRONMULE_W4_SPLIT64", "IRONMULE_GGML_PACK", "IRONMULE_GGML_PACK_TOKENS",
                   "IRONMULE_GGML_UBATCH", "IRONMULE_CUBLAS_MIN_ROWS", "IRONMULE_PK2", "IRONMULE_CUDA_GRAPHS_ROWS",
                   "GGML_CUDA_DISABLE_GRAPHS")
        binding["kernel_options"] = {k: os.environ[k] for k in options if k in os.environ}
    if os.environ.get("IRONMULE_KG_LIB") and os.environ.get("IRONMULE_KG4_SCOPE") == "low-width8":
        binding["kg4_scope"] = {"mode": "low-width8", "graphs": os.environ.get("GGML_CUDA_DISABLE_GRAPHS"),
                                "source": file_sha256(str(Path(__file__).with_name("kg4_scope.py")))}
    if os.environ.get("IRONMULE_GGML_PREFILL_BATCH") == "1":
        binding["grouped_prefill"] = 1
    if os.environ.get("IRONMULE_GGML_PREFILL_BATCH") == "long-444":
        binding["grouped_prefill"] = "cold-pairs-quads-444-v1"
    digest = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    return f"{platform.machine()}|{os.cpu_count()}|{model}|{digest}"


TUNE_CHILD = r"""
import json, sys
from ironmule.ggml_engine import autotune
print(json.dumps(autotune(sys.argv[1])))
"""

GATE_CANDIDATE = r"""
import json, sys
from ironmule.ggml_engine import GgmlEngine, SEQ_CTX
from ironmule.ggml_gate_checkpoint import fixture_signature
from ironmule.numeric_choice import CHUNKS, CHUNK_TOKENS, gate_lead
from ironmule.factual_gate import ggml_scores
from pathlib import Path
data = json.loads(sys.stdin.read())
fixture = {"seqs": 32, "seq_ctx": 1024, "max_rows": 32} if data["kg5_shape"] else {}
ids, bos, rows = data["ids"], data["bos"], []
serving_ctx = fixture.get("seq_ctx", SEQ_CTX)
# Gate2 scores 512 positions plus an optional BOS, in one native call.
fixture["seq_ctx"] = max(serving_ctx, CHUNK_TOKENS + int(bos is not None))
engine = GgmlEngine(sys.argv[1], speculate=False, shared=data["shared"], **fixture, **data["settings"])
from ironmule.prefill_trial import counters
before_chunks = counters()
for index in range(CHUNKS):
    chunk = ids[index * CHUNK_TOKENS:(index + 1) * CHUNK_TOKENS + 1]
    if len(chunk) < CHUNK_TOKENS + 1:
        break
    rows.append(engine.chunk_nll(chunk, gate_lead(chunk, bos)))
after_chunks = counters()
prefill_calls = {name: after_chunks[name] - n for name, n in before_chunks.items()}
if engine.seq_ctx != serving_ctx:
    engine.close_context()
    cache_settings = {k: v for k, v in engine.settings.items() if k != "shared_prefix"}
    engine._open(engine.seqs, serving_ctx, **cache_settings)
    engine._warm_up()
snapshot = Path(data["snapshot"])
if snapshot.suffix.lower() == ".gguf":
    from ironmule.gguf_tokenizer import GgufTokenizer
    tokenizer = GgufTokenizer(snapshot)
else:
    from mlx_lm.tokenizer_utils import load
    tokenizer = load(snapshot)
if fixture_signature(tokenizer, data["kg5_shape"]) != data["facts_sha256"]:
    raise ValueError("the factual qualification fixture changed between children")
import os
require_dispatch = os.environ.get("IRONMULE_KG5") == "1" and data["settings"].get("flash_attn")
if require_dispatch:
    from ironmule.factual_gate import kg5_counter
    launches = kg5_counter(engine)
    before = launches()
facts = ggml_scores(engine, tokenizer, kg5=data["kg5_shape"])
dispatched = launches() - before if require_dispatch else None
repeat = ggml_scores(engine, tokenizer, kg5=data["kg5_shape"]) if data["reference"] else None
grouped = None
if data.get("check_prefill_batch"):
    if engine.prefill_batch_long:
        from ironmule.long_prefill_gate import check as check_long
        engine.prefill_batch = True
        grouped = check_long(engine, tokenizer)
    else:
        grouped = engine.check_prefill_batch(ids)
engine.close()
print(json.dumps({"nll": rows, "facts": facts, "repeat": repeat, "kg5_launches": dispatched,
                  "prefill_batch": grouped, "prefill_calls": prefill_calls, "recurrent": engine.recurrent}))
"""


GATE_IDS = r"""
import json, os, sys
from pathlib import Path
from ironmule.ggml_gate_checkpoint import fixture_signature
from ironmule.factual_gate import KG5_SHAPE
from ironmule.numeric_choice import CHUNKS, CHUNK_TOKENS, _text_ids, gate_bos
if sys.argv[1].lower().endswith(".gguf"):  # GG4: a GGUF served on its own tokenizes the gate's text itself
    from ironmule.gguf_tokenizer import GgufTokenizer
    tokenizer = GgufTokenizer(sys.argv[1])
else:
    from mlx_lm.tokenizer_utils import load
    tokenizer = load(Path(sys.argv[1]))
shape = os.environ.get("IRONMULE_KG5_SHAPE") == KG5_SHAPE
print(json.dumps({"ids": _text_ids(tokenizer)[:CHUNKS * CHUNK_TOKENS + 1], "bos": gate_bos(tokenizer),
                  "facts_sha256": fixture_signature(tokenizer, shape)}))
"""
DEFAULT_SETTINGS = {"flash_attn": False, "kv_unified": False, "kv_f32": False}
SETTING_KEYS = ("flash_attn", "kv_unified", "kv_f32", "kv_q8")


def _kg5_files() -> tuple[Path, ...]:
    """Identify the CUDA build and optional interposers. An ambiguous loader path disables cache reuse."""
    folder = Path(os.environ.get("LLAMA_CPP_LIB_PATH", ""))
    if not folder.is_absolute():
        return ()
    files = []
    for stem in ("libllama.so", "libggml-cuda.so"):
        linked = folder / stem
        if linked.is_file():
            files.append(linked.resolve())
        else:
            found = {p.resolve() for p in folder.glob(stem + ".*") if p.is_file()}
            if len(found) != 1:
                return ()
            files.extend(found)
    for entry in os.environ.get("LD_PRELOAD", "").replace(":", " ").split():
        path = Path(entry)
        if not path.is_absolute() or not path.is_file():
            return ()
        files.append(path.resolve())
    return tuple(files)


def gate_key(snapshot: str, gguf: str) -> str:
    """The gate's cache key: the GGUF, the snapshot (or the GGUF itself, GG4), the gate rule, the engine, the machine,
    and the generated kernel library the gate ran with (KG1: IRONMULE_KG_LIB), so that a new library is gated anew."""
    from .factual_gate import VERSION as FACT_VERSION
    from .numeric_choice import GATE_VERSION

    kg5 = None
    if os.environ.get("IRONMULE_KG5") == "1":
        kg5 = {"libraries": [file_sha256(str(p)) for p in _kg5_files()],
               "device": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpu_layers": gpu_layers(),
               "width": SEQS, "context": SEQ_CTX}
    shape_key = [file_sha256(gguf), str(Path(snapshot).resolve()), GATE_VERSION, FACT_VERSION,
                                     ENGINE_VERSION, OPTION_BOUND, machine_key(), SEQS, SEQ_CTX, kg5, os.environ.get("IRONMULE_KG5_SHAPE"),
                                     _kernel_digest()]
    if os.environ.get("IRONMULE_GGML_PREFILL_BATCH") == "1":
        shape_key.append("grouped-split-kv-prefill-v1")
        if os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1":
            shape_key.extend(name for name in ("IRONMULE_MOE_TRIPLE", "IRONMULE_MOE_BURST")
                             if os.environ.get(name) == "1")
            if short := _short_limit():
                shape_key.append(["cold-short-v1", short])
            if lead := _lead_trial():
                shape_key.append(f"mixed-lead-v{lead}")
            if _bin_trial():
                shape_key.append("late-bins-v1")
            if target := _cohort_trial():
                shape_key.append(["mixed-cohort-v1", target])
            if _join_trial():
                shape_key.append("joined-decode-v1")
            if _odd_trial():
                shape_key.append("odd-short-triples-v1")
            if _handoff_trial():
                shape_key.append("cold-regroup-v1")
    if os.environ.get("IRONMULE_GGML_PREFILL_BATCH") == "long-444":
        shape_key.append(["long-prefill.v1", file_sha256(str(Path(__file__).with_name("long_prefill_gate.py"))),
                          file_sha256(str(Path(__file__).with_name("long_prefill_study.py")))])
    return hashlib.sha256(json.dumps(shape_key, sort_keys=True).encode()).hexdigest()[:24]


def gate(snapshot: str, gguf: str, *, cache: Path | None = None, root: Path | None = None,
         progress: Callable[[str, int, int], None] | None = None) -> dict[str, Any]:
    """The owner's bar (2026-11-10, 2026-11-11): answer quality at least llama.cpp's, its own options included. The
    engine's settings (all llama.cpp options) are timed (`autotune`), and the fastest one whose perplexity on the
    numeric gate's chunks, through the multi-position decode, is within `OPTION_BOUND` of llama.cpp's default setting
    on the same GGUF (the ratio's 95 % upper end) serves when it also preserves short-answer accuracy under QG1.
    Reference and candidate see the same questions. Cached by the GGUF, snapshot, gate rule, engine version and machine."""
    import subprocess

    from .factual_gate import KG5_SHAPE, VERSION as FACT_VERSION, _protocol, compare, reference_tallies
    from . import ggml_cache
    from . import ggml_gate_checkpoint as checkpoint
    from . import ggml_gate_diagnostics as diag
    from .numeric_choice import CHUNKS, CHUNK_TOKENS, GATE_VERSION, ratio_interval

    def report(event: str, index: int = 0, count: int = 0) -> None:
        # Observers receive only stage names and counts. Keep user data, gate
        # inputs and the mutable decision outside the callback and its return.
        if progress is not None:
            try:
                progress(event, index, count)
            except Exception:  # noqa: BLE001 - a closed monitor cannot decide a quality check
                pass

    root = root or Path(__file__).resolve().parents[1]
    def model_identity():
        try:
            s = os.stat(gguf)
            return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns
        except OSError:
            return None

    from . import prefill_trial
    trial = prefill_trial.identity()
    original = model_identity()
    key = gate_key(snapshot, gguf)
    cache = cache or Path(os.path.expanduser("~/.cache/ironmule/ggml_gate"))
    cache = ggml_cache.private_root(cache)
    binding = checkpoint.binding(cache, snapshot, gguf)
    stored = cache / f"{key}.json" if binding else None
    # A fresh worker in the opposite benchmark order may reuse its own content-matched gate.
    experimental = os.environ.get("IRONMULE_KG5") == "1"
    reduction_trial = os.environ.get("IRONMULE_GGML_REDUCTION_TRIAL") == "1"
    batch_mode = os.environ.get("IRONMULE_GGML_PREFILL_BATCH")
    prefill_batch = (batch_mode == "1" or (batch_mode == "long-444" and cuda_kernel_device())) and gpu_layers() > 0
    shape = os.environ.get("IRONMULE_KG5_SHAPE") == KG5_SHAPE
    cacheable = stored is not None and _kernel_digest() is not None and (not experimental or bool(_kg5_files()))

    def same_inputs():
        # A failed final check cannot retroactively revoke a saved checkpoint.
        # Check both sides of each subprocess before accepting any of its work.
        try:
            return (model_identity() == original and gate_key(snapshot, gguf) == key
                    and checkpoint.binding(cache, snapshot, gguf) == binding)
        except (OSError, ValueError, RuntimeError):
            return False

    # Recompute trial acceptance from digest-checked per-child checkpoints.
    # A cached aggregate "passes" field alone cannot qualify this experiment.
    if cacheable and not reduction_trial and stored.exists():
        try:
            kept = ggml_cache.load(stored, "gate", binding=binding)
            optional_failed = any("error" in (kept.get(k) or {}) for k in ("streams", "shared"))
            if (original is not None and same_inputs() and not optional_failed
                    and ggml_cache.matches_gate(kept, key=key, machine=machine_key(), gate_version=GATE_VERSION,
                                                factual_version=FACT_VERSION, bound=OPTION_BOUND)
                    and prefill_trial.matches_cache(trial, kept, key, OPTION_BOUND)
                    and not (gpu_layers() > 0 and kept.get("ran") and "streams" not in kept)):
                report("cached")
                return kept
        except (OSError, ValueError, TypeError, AttributeError):
            pass
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")])),
           "HF_HUB_OFFLINE": "1"}
    started = time.perf_counter()

    def failure(diagnostic, *, tried=None, ran=False):
        result = {"ran": ran, "passes": False, "diagnostic": diagnostic,
                  "reason": f"GGUF qualification {diagnostic['stage']} returned {diagnostic['code']}"}
        if tried is not None:
            result["tried"] = tried
        return result

    def child(code: str, argument: str, payload: str | None = None, *, stock: bool = False):
        stage = "tokenize" if code == GATE_IDS else "tuning" if code == TUNE_CHILD else "reference" if stock else "candidate"
        if not same_inputs():
            return None, diag.make("model_changed", "model_changed")
        child_env = ({**env, "IRONMULE_KG_LIB": "", "IRONMULE_KG5": "0", "IRONMULE_GGML_PREFILL_BATCH": "0",
                      "IRONMULE_W4": "0", "IRONMULE_GGML_PACK": "0", "IRONMULE_GGML_UBATCH": "0",
                      "IRONMULE_CUBLAS_MIN_ROWS": "0", "IRONMULE_ROTATE": "0",
                      "IRONMULE_LT_PLAN": "", "IRONMULE_LT_LIB": ""} if stock else env)
        if stock:
            # The reference explicitly disables batching. It cannot inherit
            # a candidate flag that requires the grouped prefill path.
            child_env.pop("IRONMULE_MOE_ODD", None)
            child_env.pop("IRONMULE_MOE_LATE_PAIR", None)
            child_env.pop("IRONMULE_MOE_HANDOFF", None)
        if stock and reduction_trial:
            child_env["IRONMULE_ARGMAX"] = "0"
        # GR3 (2026-11-22): the gate's children run with llama.cpp's one-row CUDA graphs. Multi-row graphs
        # (IRONMULE_CUDA_GRAPHS_ROWS) leave the tokens unchanged (A100, Qwen3-32B: the same greedy tokens with and
        # without) but ran the tuning child, which opens several contexts in one process, out of an A100's 80 GB.
        child_env = {**child_env, "IRONMULE_CUDA_GRAPHS_ROWS": "1"}
        if shape and code == GATE_CANDIDATE:
            # Admit all 32 near-1k prompts on the first step. Width and context are fixed in the measuring child.
            child_env = {**child_env, "IRONMULE_PILOT": "0", "IRONMULE_GGML_PROMPT_BUDGET": str(32 * 1024)}
        try:
            done = subprocess.run([sys.executable, "-c", code, argument], env=child_env, input=payload, capture_output=True,
                                  text=True, timeout=7200, check=False)
        except (subprocess.TimeoutExpired, OSError, UnicodeDecodeError) as exc:
            return None, diag.failed_child(stage, "", exception=exc)
        if not same_inputs():
            return None, diag.make("model_changed", "model_changed")
        if done.returncode != 0:
            return None, diag.failed_child(stage, done.stderr, done.returncode)
        try:
            output = json.loads(done.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError) as exc:
            return None, diag.make(stage, "invalid_result", status=0, exception=type(exc).__name__)
        if not isinstance(output, dict):
            return None, diag.make(stage, "invalid_result", status=0)
        return output, ""

    report("tokenize")
    text, error = child(GATE_IDS, snapshot)
    if text is None:
        return failure(error)
    if (not isinstance(text.get("ids"), list) or not all(type(v) is int and v >= 0 for v in text["ids"])
            or len(text["ids"]) < 4 * CHUNK_TOKENS + 1 or "bos" not in text
            or text["bos"] is not None and type(text["bos"]) is not int
            or not isinstance(text.get("facts_sha256"), str) or len(text["facts_sha256"]) != 64):
        return failure(diag.make("tokenize", "invalid_result", status=0))
    folder = checkpoint.directory(cache, key=key, binding=binding, text=text,
                                  flags=[shape, experimental, SEQS, SEQ_CTX, THREADS, MAX_ROWS]) if cacheable else None
    completed = {"measured": 0, "reused": 0}
    def valid_tune(output):
        return (isinstance(output, dict) and isinstance(output.get("measured"), list)
                and isinstance(output.get("order"), list) and bool(output["order"])
                and all(settings in SETTINGS for settings in output["order"]))

    fact_keys = {case.key for case in _protocol(0, shape)}
    chunks = min(CHUNKS, (len(text["ids"]) - 1) // CHUNK_TOKENS)

    def measure(settings: dict[str, bool], *, reference: bool = False, shared: bool = False):
        check_batch = prefill_batch and not reference and not shared and not settings.get("kv_unified")
        def complete(output):
            if not isinstance(output, dict):
                return False
            nll = output.get("nll")
            batch = output.get("prefill_batch")
            return ((not check_batch or (isinstance(batch, dict) and type(batch.get("matches")) is bool
                                         and type(batch.get("calls")) is int and batch["calls"] >= 0))
                    and isinstance(nll, list) and len(nll) == chunks >= 4
                    and all(type(v) in (int, float) and 0 <= v < math.inf for v in nll)
                    and all(isinstance(output.get(k), dict) and output[k].keys() == fact_keys
                            and all(type(v) is bool for v in output[k].values())
                            for k in (("facts", "repeat") if reference else ("facts",))))

        payload = json.dumps({**text, "snapshot": str(snapshot), "settings": settings, "reference": reference,
                              "shared": shared, "kg5_shape": shape, "check_prefill_batch": check_batch})
        label = {"role": "reference" if reference else "candidate", "settings": settings, "shared": shared}
        reused = completed["reused"]
        output, error = checkpoint.stage(folder, label, lambda: child(GATE_CANDIDATE, gguf, payload, stock=reference),
                                         completed, complete)
        if completed["reused"] > reused:
            report("checkpoint")
        if output is not None and not complete(output):
            return None, diag.make("reference" if reference else "candidate", "invalid_result", status=0)
        return output, error

    report("reference")
    reference, error = measure(DEFAULT_SETTINGS, reference=True)
    if reference is None:
        return failure(error)
    if not same_inputs():
        return failure(diag.make("model_changed", "model_changed"))
    tallies = reference_tallies(reference["facts"], reference["repeat"], kg5=shape)
    skipped = None
    if any(min(row["reference_correct"], row["repeat_correct"]) == 0 for row in tallies.values()):
        # No B score can satisfy QG1 in this category. Only the identical, already executed
        # reference can serve. A generated or explicit experimental kernel still needs its own gate.
        skipped = diag.sanitize({**diag.make("acceptance", "skipped_uninformative_reference"),
                                 "reference_factual": tallies})
        if reduction_trial or experimental or trial or prefill_batch or os.environ.get("IRONMULE_KG_LIB"):
            return failure(skipped, ran=True, tried=[])
        tune = {"order": [DEFAULT_SETTINGS], "measured": []}
    elif reduction_trial:
        # Keep the attention and KV plan fixed across independently qualified
        # controls and generated reductions. Every arm still runs check().
        tune = {"order": [{**DEFAULT_SETTINGS, "flash_attn": True}], "measured": []}
    else:
        report("tuning")
        reused = completed["reused"]
        tune, error = checkpoint.stage(folder, {"role": "tuning"}, lambda: child(TUNE_CHILD, gguf), completed, valid_tune)
        if completed["reused"] > reused:
            report("checkpoint")
        if tune is None:
            return failure(error)
        if not valid_tune(tune):
            return failure(diag.make("tuning", "invalid_result", status=0))

    measured: dict[tuple, dict[str, Any]] = {}

    def check(settings: dict[str, bool], *, shared: bool = False) -> dict[str, Any]:
        identity = (shared, tuple(sorted(settings.items())))
        if identity in measured:
            return measured[identity]
        output, error = measure(settings, shared=shared)
        if output is None:
            return {"settings": settings, "passes": False, "error": error["code"], "diagnostic": error}
        try:
            interval = ratio_interval(reference["nll"], output["nll"])
            factual = compare(reference["facts"], reference["repeat"], output["facts"], kg5=shape)
            if not all(math.isfinite(n) for n in interval["interval"]):
                raise ValueError("invalid interval")
        except (ValueError, ArithmeticError) as exc:
            return {"settings": settings, "passes": False, "error": "invalid_result",
                    "diagnostic": diag.make("candidate", "invalid_result", status=0, exception=type(exc).__name__)}
        launches = output.get("kg5_launches")
        hit = not (experimental and settings.get("flash_attn")) or isinstance(launches, int) and launches > 0
        grouped = output.get("prefill_batch")
        if trial:
            hit = hit and prefill_trial.verify(trial, output.get("prefill_calls"))
        if prefill_batch and not shared and not settings.get("kv_unified"):
            hit = hit and grouped["matches"] and grouped["calls"] > 0
        record = {"settings": settings, **interval, "factual": factual, "kg5_launches": launches,
                  "passes": interval["interval"][1] <= OPTION_BOUND and factual["passes"] and hit}
        if trial:
            record["prefill_calls"] = output.get("prefill_calls")
        if grouped is not None:
            record["prefill_batch"] = grouped
        measured[identity] = record
        return record

    tried = []
    for settings in tune["order"]:  # the fastest option passing likelihood and factual correctness serves
        if settings == DEFAULT_SETTINGS and not os.environ.get("IRONMULE_KG_LIB") and not (prefill_batch or trial):
            report("keep_reference")
            tried.append({"settings": settings, "ratio": 1.0, "interval": [1.0, 1.0], "chunks": len(reference["nll"]),
                          "passes": True, "basis": "identical_reference"})
            break
        report("candidate", len(tried) + 1, len(tune["order"]))
        row = check(settings)
        if "error" in row:
            details = {**row["diagnostic"], "candidates": [diag.candidate(t, OPTION_BOUND, experimental) for t in [*tried, row]]}
            return failure(diag.sanitize(details), tried=tried)
        tried.append(row)
        if row["passes"]:
            break
        report("rejected" if row["factual"]["passes"] else "accuracy_loss")
    chosen = tried[-1]
    if not chosen["passes"]:
        return failure(diag.make("acceptance", "quality_rejected",
                                 candidates=[diag.candidate(t, OPTION_BOUND, experimental) for t in tried]),
                       ran=True, tried=tried)

    def probe(settings, role):
        if skipped:
            return {"settings": settings, "passes": False, "status": skipped["code"]}
        report(role)
        row = check(settings, shared=role == "shared")
        if row["passes"]:
            return row
        diagnostic = row.get("diagnostic") or diag.make("acceptance", "quality_rejected")
        return {**row, "diagnostic": diag.sanitize({**diagnostic, "candidates": [
            diag.candidate(row, OPTION_BOUND, experimental, role)]})}

    shared = None
    recurrent = reference.get("recurrent", False)
    if not recurrent and (fa1_version() >= 3 or gpu_layers() > 0):
        shared = probe({**chosen["settings"], "flash_attn": True, "kv_unified": True}, "shared")
    streams = None
    if gpu_layers() > 0:
        streams = probe({**chosen["settings"], "flash_attn": True, "kv_unified": False}, "streams")
    if not same_inputs():
        return failure(diag.make("model_changed", "model_changed"))
    result = {"ran": True, "shared": shared, "streams": streams, "recurrent": recurrent,
              **{k: chosen[k] for k in ("ratio", "interval", "chunks", "passes")},
              "settings": chosen["settings"], "tried": tried, "tuning": tune["measured"], "machine": machine_key(),
              "reference": "llama.cpp's default setting on the same GGUF", "bound": OPTION_BOUND,
              "seconds": round(time.perf_counter() - started, 1), "gate_version": GATE_VERSION,
              "factual_version": FACT_VERSION, "key": key, "checkpoint_stages": completed}
    if trial:
        if trial != prefill_trial.identity():
            return failure(diag.make("model_changed", "model_changed"))
        result["prefill_trial"] = trial
    if skipped:
        result.update(diagnostic=skipped, reason=skipped["code"])
    if not cacheable or any("error" in (row or {}) for row in (shared, streams)):
        return result
    ggml_cache.save(stored, "gate", result, binding=binding)
    return result


__all__ = ["ENGINE_VERSION", "OPTION_BOUND", "GgmlEngine", "Job", "autotune", "available", "bindings", "choose_sequences",
           "decide_width", "file_sha256", "fitting_widths", "gate", "machine_key", "measure_widths", "memory_bytes"]
