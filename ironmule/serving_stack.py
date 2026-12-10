"""QS1 (2026-12-08): the serving settings measured together on a model and card, applied as one stack.

Each entry below was kept because it removed a cost the measurements located, and the entries were measured
together (docs/LAB.md, Q4 sessions 2-11; docs/OPTIMIZATION_PLAYBOOK.md, "Why the levers worked"). Before QS1 the
engine-side ones were opt-in environment variables that only the benchmark scripts set, so `ironmule serve` without
them ran without packed prefill on Qwen4-35B-A3B. The stack fills in only what the caller has not set: an explicit
variable, including "0", always wins. It is chosen by the GGUF's architecture and a CUDA device; any other model or
machine is left as it was, since no measurement covers it.

Every setting here keeps the answers: packing, gathering and placeholders do not change any request's tokens, and
the MTP drafts are greedy and verified by the target (the same tokens, checked by equal engine digests).
"""

from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import MutableMapping

# qwen4exp (Qwen4-35B-A3B: hybrid recurrent + MoE + hyper-connections), llama.cpp 0c602eb + Q4U1/Q4F2-Q4F8, CUDA.
QWEN4_CUDA = {
    "IRONMULE_KG": "0",                  # IronMule's generated kernels were written for older llama.cpp builds
    "IRONMULE_W4": "0",                  # likewise the tile-order Q4_K kernels; their absence also kept PK1 off
    "IRONMULE_GGML_PACK": "1",           # PK1: a burst's prompts in one native call
    "IRONMULE_GGML_UBATCH": "8192",      # ... in one micro-batch of up to 8,192 rows
    "IRONMULE_GGML_GATHER_ADAPT": "3",   # GA1: a burst's gather window ends after 3x its widest arrival gap
}
# with the model's MTP sidecar (IRONMULE_GGML_MTP): GS2, three drafts at one request, none from two on
QWEN4_CUDA_MTP = {
    "IRONMULE_GGML_MTP_KS": "1:3,2:0",
    "IRONMULE_GGML_MAX_ROWS": "128",
}
STACKS = {"qwen4exp": ("qwen4-cuda", QWEN4_CUDA, QWEN4_CUDA_MTP)}

_GGUF_STRING = 8


def gguf_architecture(path: str | os.PathLike[str]) -> str | None:
    """`general.architecture` from a GGUF header (it is the first key llama.cpp writes); None if unreadable."""
    try:
        with open(path, "rb") as fh:
            if fh.read(4) != b"GGUF":
                return None
            version, = struct.unpack("<I", fh.read(4))
            if version < 2:
                return None
            _, n_kv = struct.unpack("<QQ", fh.read(16))
            for _ in range(min(n_kv, 64)):
                size, = struct.unpack("<Q", fh.read(8))
                if size > 4096:
                    return None
                key = fh.read(size).decode("utf-8", "replace")
                kind, = struct.unpack("<I", fh.read(4))
                if kind != _GGUF_STRING:
                    return None  # the header's leading keys are strings; anything else: stop rather than guess
                length, = struct.unpack("<Q", fh.read(8))
                if length > 4096:
                    return None
                value = fh.read(length).decode("utf-8", "replace")
                if key == "general.architecture":
                    return value
    except (OSError, struct.error, ValueError):
        return None
    return None


def cuda_visible(environ: MutableMapping[str, str] = os.environ) -> bool:
    """A CUDA device this process may use and GPU offload not switched off, without loading any GPU library."""
    if environ.get("IRONMULE_GGML_GPU_LAYERS", "") == "0" or environ.get("CUDA_VISIBLE_DEVICES", None) in ("", "-1"):
        return False
    return Path("/dev/nvidiactl").exists() or Path("/dev/nvidia0").exists()


def apply(gguf: str | os.PathLike[str], *, cuda: bool | None = None,
          environ: MutableMapping[str, str] = os.environ) -> tuple[str | None, dict[str, str]]:
    """Fill in the stack for this GGUF on this machine; returns (stack name or None, the variables it set)."""
    if environ.get("IRONMULE_SERVING_STACK", "1") == "0":
        return None, {}
    stack = STACKS.get(gguf_architecture(gguf) or "")
    if stack is None or not (cuda_visible(environ) if cuda is None else cuda):
        return None, {}
    name, base, with_mtp = stack
    wanted = {**base, **(with_mtp if environ.get("IRONMULE_GGML_MTP") else {})}
    applied = {key: value for key, value in wanted.items() if key not in environ}
    environ.update(applied)
    return name, applied
