"""Q4: the model's own multi-token-prediction (MTP) head as the GGUF engine's drafter (2026-12-06).

Qwen3.5 and Qwen4 ship one MTP layer: from the target's hidden state h_p after position p and the token x_(p+1) it
predicts x_(p+2). llama.cpp (ggml-org/llama.cpp, common/speculative.cpp, `draft-mtp`) runs it in a second context of
type LLAMA_CONTEXT_TYPE_MTP on a sidecar GGUF (mtp-*.gguf) whose KV cache follows the target's. This is that driver,
single-head, behind the interface of `draft_model.Drafter`:

- `process(rows)`, after every target call: the call's tokens go through the MTP context, each paired with the
  target's hidden row of the token before it (the first of a sequence with the row kept from its previous call), so the
  MTP layer's KV holds every position the target holds. The call's own rows are kept for `settle`. Where llama.cpp
  allows it (`llama_set_embeddings_nextn_dev`, as its own driver does), the target's rows stay on the device: the
  catch-up reads them in place and only the one kept row per request crosses to the host; otherwise every row does.
- `draft(wants)`: per request, the last sampled token (not yet in the target's cache) at the next position with the
  kept row, then up to k - 1 more, each with the MTP context's own hidden row; greedy on the device. The draft
  positions are removed from the MTP cache again, since the next target call brings them back with the target's rows.
- `settle(seq, used, accepted)`: the row of the last accepted token becomes the kept row, and the MTP cache drops the
  rejected positions, as the target's does.

Greedy drafts are verified by the target as every other draft (`speculation.accept`): the answer is the target's own.

Whether to draft is measured, not assumed (`DraftChoice`): per load band (running requests) the drafter keeps the
seconds per produced token of steps with and without its drafts, draft calls included, and drafts only where that
is cheaper, trying the other side now and then. On a Kaggle T4 x2 with Qwen3.6-35B-A3B the three draft calls cost
as much as a one-row step and MTP lost 9-20 % from 8 requests on (docs/LAB.md, 2026-12-06).

A band where plain steps were clearly cheaper (by more than OFF_MARGIN) is switched off: no drafts there, and no
catch-up either. A target call whose requests make up such a band skips the MTP layer, and those requests lose
their MTP cache for the rest of their life. On an RTX PRO 6000 the catch-up of every step and prompt cost the MTP
arm 14 % at 8 clients and 34 % at 32 against plain (docs/LAB.md, 2026-12-06, session 2).
"""
from __future__ import annotations

import ctypes
import os
import time
from typing import Any, Sequence


class _Counts:
    """The counters the engine reads from a drafter's `stop` (acceptance for the Pilot and /health)."""

    def __init__(self) -> None:
        self.drafted = self.accepted = self.calls = self.steps = 0
        self.seconds = 0.0

    def summary(self) -> dict[str, Any]:
        return {"drafted": self.drafted, "accepted": self.accepted, "calls": self.calls,
                "acceptance": round(self.accepted / self.drafted, 4) if self.drafted else None,
                "draft_ms_per_step": round(1e3 * self.seconds / self.steps, 3) if self.steps else None}


def parse_ks(text: str) -> dict[int, int]:
    """GS2: "band:drafts,..." as {band: drafts}; bands are DraftChoice.BANDS, drafts 0 or more."""
    table: dict[int, int] = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        band, _, drafts = part.partition(":")
        if int(band) not in DraftChoice.BANDS or int(drafts) < 0:
            raise ValueError(f"IRONMULE_GGML_MTP_KS: {part!r} is not band:drafts with a band of {DraftChoice.BANDS}")
        table[int(band)] = int(drafts)
    return table


class DraftChoice:
    """Per load band, an exponential average of seconds per produced token with MTP drafts and without; each side
    measured MIN_STEPS times first, then the cheaper one, the other every EXPLORE-th step of the band."""

    BANDS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
    MIN_STEPS, EXPLORE, WEIGHT = 6, 16, 0.2
    OFF_MARGIN = 0.9  # plain below this share of the drafts' cost: the band is off for good
    # GS1 (2026-12-07, opt-in IRONMULE_GGML_MTP_ALWAYS=1): drafts on every step, no plain steps to compare. A target
    # call whose row count changes from the last one rebuilds llama.cpp's graph and runs without its CUDA graph (one
    # step of single launches, one of capture); alternating 1-row plain and 4-row verify steps never replay one.
    ALWAYS = os.environ.get("IRONMULE_GGML_MTP_ALWAYS") == "1"
    # with IRONMULE_GGML_MTP_ALWAYS_UPTO=n, the bands above n are off from the start: no drafts and no catch-up there
    # (RTX PRO 6000, s4d: drafts on every step gained at 1 request and lost at 8)
    ALWAYS_UPTO = int(os.environ.get("IRONMULE_GGML_MTP_ALWAYS_UPTO") or 0)
    # GS2 (2026-12-07, opt-in IRONMULE_GGML_MTP_KS, e.g. "1:3,4:1,64:0"): drafts on every step, with a fixed number of
    # drafts per load band: the entry of the largest band at or below the running requests' band (the drafter's k
    # below the first entry); a band with 0 drafts is off from the start, as GS1's limit. With 8 or more requests a
    # verify step of 4 rows a request reads most of the 256 experts (RTX PRO 6000: 32 rows 20.4 ms against 10.8 ms
    # for 8), while 2 rows a request is the step the server already pads to with guesses (pad_to 8 -> 16).
    KS = os.environ.get("IRONMULE_GGML_MTP_KS", "")

    def __init__(self) -> None:
        self.cost: dict[tuple[int, bool], float] = {}
        self.count: dict[tuple[int, bool], int] = {}
        self.steps: dict[int, int] = {}
        self.ks: dict[int, int] = parse_ks(self.KS)
        self.off_bands: set[int] = ({b for b in self.BANDS if b > self.ALWAYS_UPTO}
                                    if self.ALWAYS and self.ALWAYS_UPTO > 0 else set())
        if self.ks:
            self.off_bands = {b for b in self.BANDS if self.k_for(b, 1) == 0}

    def k_for(self, running: int, default: int) -> int:
        """GS2: the drafts a step of this load gets (the drafter's own k without a table)."""
        if not self.ks:
            return default
        band = self.band(running)
        below = [b for b in self.ks if b <= band]
        return self.ks[max(below)] if below else default

    def off(self, running: int) -> bool:
        return self.band(running) in self.off_bands

    def band(self, running: int) -> int:
        return next((b for b in self.BANDS if running <= b), self.BANDS[-1])

    def draft(self, running: int) -> bool:
        band = self.band(running)
        if band in self.off_bands:
            return False
        if self.ALWAYS or self.ks:
            return True
        self.steps[band] = n = self.steps.get(band, 0) + 1
        for side in (True, False):  # drafts first: their acceptance is the unknown
            if self.count.get((band, side), 0) < self.MIN_STEPS:
                return side
        better = self.cost[(band, True)] < self.cost[(band, False)]
        return (not better) if n % self.EXPLORE == 0 else better

    def observe(self, running: int, drafted: bool, seconds: float, tokens: int) -> None:
        if tokens <= 0 or seconds <= 0:
            return
        key = (self.band(running), drafted)
        per = seconds / tokens
        self.cost[key] = per if key not in self.cost else (1 - self.WEIGHT) * self.cost[key] + self.WEIGHT * per
        self.count[key] = self.count.get(key, 0) + 1
        band = key[0]
        if not self.ALWAYS and not self.ks and (all(self.count.get((band, side), 0) >= self.MIN_STEPS for side in (True, False))
                and self.cost[(band, False)] < self.OFF_MARGIN * self.cost[(band, True)]):
            self.off_bands.add(band)

    def summary(self) -> dict[str, Any]:
        return {str(band): {**{("mtp" if side else "plain"): round(1e3 * cost, 3) for (b, side), cost in
                               sorted(self.cost.items()) if b == band}, "off": band in self.off_bands}
                for band in sorted({b for b, _ in self.cost})}


def add_rows_function(L: Any) -> Any:
    """MT6: llama.cpp's `llama_batch_ext_add_rows` (native/ggml_patches/mt6) in the loaded library, or None."""
    if os.environ.get("IRONMULE_GGML_MTP_BULK", "1") == "0":
        return None
    if hasattr(L, "llama_batch_ext_add_rows"):  # bindings that declare it (None: declared absent)
        return L.llama_batch_ext_add_rows
    try:
        from pathlib import Path

        folder = Path(L.llama_cpp._lib._name).parent if hasattr(L, "llama_cpp") else Path(os.environ["LLAMA_CPP_LIB_PATH"])
        fn = ctypes.CDLL(str(next(folder.glob("libllama.so*")))).llama_batch_ext_add_rows
    except Exception:  # noqa: BLE001 - a build without MT6
        return None
    i32 = ctypes.POINTER(ctypes.c_int32)
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int32, i32, i32, i32, i32, ctypes.POINTER(ctypes.c_int8)]
    fn.restype = ctypes.c_int32
    return fn


class MtpDrafter:
    # MF1 (2026-12-07, opt-in IRONMULE_GGML_MTP_MERGE=1, device rows only): the catch-up of a target call waits for the
    # next draft call and goes with it. Its first draft row (the sampled token at the next position, paired with the
    # target's row of the last accepted token) is the row the next catch-up would add, so it stays in the MTP cache and
    # the next catch-up starts one position later; the catch-up adds only the accepted rows (`settle` sets the limit).
    # A step at 1 request ran the verify call, the catch-up call and 3 draft calls of about 1 ms each (docs/LAB.md, Q4
    # session 4); this saves one of them, and the separate catch-up call after a prompt.
    MERGE = os.environ.get("IRONMULE_GGML_MTP_MERGE") == "1"
    # MT5 (2026-12-10, opt-in IRONMULE_GGML_MTP_TAIL=n, device rows): a sequence with more than n rows in a target
    # call (a prompt) goes through the MTP layer with its last n only. s25: at 32 requests the catch-up of 7,632 prompt
    # rows delayed the first token by about 50 ms. The drafts then see a shorter context; the target verifies every
    # draft, so only the acceptance can change, not the output.
    TAIL = int(os.environ.get("IRONMULE_GGML_MTP_TAIL", "0") or 0)

    def __init__(self, engine: Any, gguf: str, k: int = 3, max_running: int | None = None):
        import numpy as np

        from .ggml_engine import has_field, set_flash_attn

        L = self.L = engine.L
        self.e, self.np, self.k = engine, np, max(1, int(k))
        self.max_running = max_running
        # "self": the target GGUF carries the MTP layer and was loaded with it (llama.cpp's MTP context against the
        # target model); otherwise a sidecar GGUF with the NextN block (llama.cpp sets load_mtp for draft-mtp)
        self.own = gguf != "self"
        if self.own:
            mparams = L.llama_model_default_params()
            mparams.n_gpu_layers = engine.gpu_layers if engine.gpu_layers else 0
            if has_field(mparams, "load_mtp"):
                mparams.load_mtp = True
            self.model = L.llama_model_load_from_file(str(gguf).encode(), mparams)
            if not self.model:
                raise ValueError(f"llama.cpp could not load the MTP head {gguf}")
        else:
            self.model = engine.model
        if hasattr(L, "llama_model_n_layer_nextn") and int(L.llama_model_n_layer_nextn(self.model)) < 1:
            self._free_model()
            raise ValueError("the model has no MTP layer")
        self.n_embd = int(L.llama_model_n_embd_out(self.model))
        if self.n_embd != int(L.llama_model_n_embd_out(engine.model)):
            self._free_model()
            raise ValueError("the MTP head's input rows are not the model's hidden rows")
        params = L.llama_context_default_params()
        params.ctx_type = L.LLAMA_CONTEXT_TYPE_MTP
        params.n_ctx = L.llama_n_ctx(engine.ctx)
        params.n_batch, params.n_ubatch = L.llama_n_batch(engine.ctx), L.llama_n_ubatch(engine.ctx)
        self.n_seq = int(L.llama_n_seq_max(engine.ctx))
        params.n_seq_max = self.n_seq
        params.n_threads = params.n_threads_batch = engine.threads
        set_flash_attn(params, engine.settings.get("flash_attn", False))
        params.kv_unified = bool(engine.settings.get("kv_unified", False))
        params.offload_kqv = bool(engine.gpu_layers)
        params.ctx_other = engine.ctx
        if has_field(params, "n_outputs_max_per_seq"):
            params.n_outputs_max_per_seq = 1  # one draft row of a request a call
        self.ctx = L.llama_init_from_model(self.model, params)
        if not self.ctx:
            self._free_model()
            raise ValueError("llama.cpp could not create the MTP context")
        self.memory = L.llama_get_memory(self.ctx)
        L.llama_set_embeddings_nextn(engine.ctx, True, False)  # a hidden row for every token of a target call
        L.llama_set_embeddings_nextn(self.ctx, True, True)  # and for the MTP context's output rows only
        # the target's rows on the device: row i of its last call, row n_batch + s free for sequence s's kept row
        self.n_batch = int(L.llama_n_batch(engine.ctx))
        self.dev = False
        if os.environ.get("IRONMULE_GGML_MTP_DEV", "1") != "0" and hasattr(L, "llama_set_embeddings_nextn_dev"):
            self.dev = bool(L.llama_set_embeddings_nextn_dev(engine.ctx, True)) and bool(
                L.llama_set_ctx_state_src(self.ctx, engine.ctx))
            if not self.dev:
                L.llama_set_ctx_state_src(self.ctx, None)
                L.llama_set_embeddings_nextn_dev(engine.ctx, False)
        self.calls = 0  # target calls seen; a device row is only valid until the next one
        self.greedy = []
        for seq in range(self.n_seq):  # the draft's argmax on the device, no logits row to the host
            chain = L.llama_sampler_chain_init(L.llama_sampler_chain_default_params())
            L.llama_sampler_chain_add(chain, L.llama_sampler_init_greedy())
            self.greedy.append(chain)
            if not L.llama_set_sampler(self.ctx, seq, chain):
                raise ValueError("llama.cpp refused a backend sampler for the MTP context")
        self.batch = L.llama_batch_ext_init(self.ctx)
        self.kept = np.zeros((self.n_seq, self.n_embd), dtype=np.float32)  # h of each sequence's last processed token
        self.last = [-1] * self.n_seq  # that token's position
        self.rows: dict[int, Any] = {}  # sequence -> the hidden rows of its tokens in the last target call
        self.first: dict[int, int] = {}  # sequence -> position of the first of those
        self.pending: dict[int, int] = {}  # sequence -> position of its last sampled token when it was drafted for
        self.held = {seq: () for seq in range(self.n_seq)}  # the engine's slot count (`len(drafter.held)`)
        self.lost: set[int] = set()  # sequences whose MTP cache was dropped in an off band, until they end
        self.skipped = 0  # target calls the MTP layer skipped
        self.stop = _Counts()
        self.choice = DraftChoice()
        self._step: tuple[bool, float] | None = None  # this step's side and its draft seconds, for end_step
        self.merge = self.MERGE and self.dev  # MF1
        self._add_rows = add_rows_function(L) if self.dev else None  # MT6
        self.defer: tuple[list[tuple[int, int, int, bool]], dict[int, list[int]], set[int]] | None = None
        self.limit: dict[int, int] = {}  # MF1: sequence -> the last position its deferred catch-up adds (settle)
        self.extra: dict[int, int] = {}  # MF1: sequence -> the position of the draft row it kept in the MTP cache
        self._pos = (ctypes.c_int32 * 1)()

    # -- one MTP call ------------------------------------------------------------------------------------------------
    def _add(self, token: int, pos: int, seq: int, out: bool, state: Any) -> int:
        L = self.L
        idx = L.llama_batch_ext_add_token(self.batch, seq, token)
        if idx < 0:
            raise RuntimeError(f"the MTP batch refused a token ({idx})")
        self._pos[0] = pos
        L.llama_batch_ext_set_pos(self.batch, idx, self._pos)
        L.llama_batch_ext_set_output_logits(self.batch, idx, out)
        L.llama_batch_ext_set_embd_state(self.batch, idx, L.llama_embd(state, 1, self.n_embd))
        return idx

    def _add_row(self, token: int, pos: int, seq: int, row: int, out: bool = False) -> int:
        L = self.L
        idx = L.llama_batch_ext_add_token(self.batch, seq, token)
        if idx < 0:
            raise RuntimeError(f"the MTP batch refused a token ({idx})")
        self._pos[0] = pos
        L.llama_batch_ext_set_pos(self.batch, idx, self._pos)
        L.llama_batch_ext_set_output_logits(self.batch, idx, out)
        if not L.llama_batch_ext_set_embd_state_row(self.batch, idx, row):
            raise RuntimeError("the MTP batch refused a device state row")
        return idx

    def _catchup_rows(self) -> int:
        """MF1: the deferred catch-up's rows into the (cleared) batch, up to each sequence's limit; how many."""
        rows, spans, skip = self.defer
        self.defer = None
        added = 0
        for i, (token, pos, seq, _) in enumerate(rows):
            span = spans.get(seq)
            if span is None or (seq in skip and i == span[0]) or pos > self.limit.get(seq, rows[span[1]][1]):
                continue
            self._add_row(token, pos, seq, self.n_batch + seq if i == span[0] else i - 1)
            added += 1
        self.limit.clear()
        return added

    def flush(self) -> None:
        """MF1: a deferred catch-up that no draft call took goes on its own, before the target's rows change."""
        if self.defer is None:
            return
        self.L.llama_batch_ext_clear(self.batch)
        if self._catchup_rows():
            self._process()

    def _process(self) -> None:
        self.stop.calls += 1
        if self.L.llama_process(self.ctx, self.L.LLAMA_PROCESS_TYPE_DECODE, self.batch) != 0:
            raise RuntimeError("llama_process failed on the MTP context")

    @staticmethod
    def _ptr(array: Any) -> Any:
        return array.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    # -- the engine's hooks ------------------------------------------------------------------------------------------
    def process(self, rows: Sequence[tuple[int, int, int, bool]]) -> None:
        """After a target call of `rows` (token, position, sequence, logits): the same tokens through the MTP layer."""
        np, L = self.np, self.L
        if not rows:
            return
        n = len(rows)
        self.calls += 1
        seqs = {seq for _, _, seq, _ in rows}
        if self.choice.off(len(seqs)):  # an off band: no catch-up, and these requests leave MTP for good
            self.skipped += 1
            for seq in seqs - self.lost:
                self._drop(seq)
                self.lost.add(seq)
            return
        if self.lost & seqs:
            rows = [r for r in rows if r[2] not in self.lost]
            if not rows:
                return
            n = len(rows)
        if self.dev and n > self.n_batch:
            raise RuntimeError("a target call exceeds the device buffer of hidden rows")
        h = None if self.dev else np.ctypeslib.as_array(L.llama_get_embeddings_nextn(self.e.ctx), shape=(n, self.n_embd))
        spans: dict[int, list[int]] = {}
        for i, (_, pos, seq, _) in enumerate(rows):
            span = spans.get(seq)
            if span is None:
                spans[seq] = [i, i]
            elif span[1] == i - 1 and rows[i - 1][1] == pos - 1:
                span[1] = i
            else:  # llama.cpp's driver needs a sequence's tokens consecutive in a call; the engine builds them so
                raise RuntimeError("a target call held a sequence's tokens apart; MTP cannot pair them")
        L.llama_batch_ext_clear(self.batch)
        skip: set[int] = set()
        for seq, (beg, _) in spans.items():
            if self.merge and self.extra.pop(seq, None) == rows[beg][1] == self.last[seq]:
                skip.add(seq)  # MF1: the draft call already added this position with the same inputs
            elif rows[beg][1] != self.last[seq] + 1:  # a gap: a new or reused sequence starts from an empty kept row
                self.kept[seq] = 0.0
                if self.last[seq] >= 0:
                    L.llama_memory_seq_rm(self.memory, seq, -1, -1)
        if self.merge:  # MF1: the rows wait for the next draft call (or `flush`); the kept rows go up now
            self.flush()
            for seq, (beg, _) in spans.items():
                if seq not in skip:
                    L.llama_set_embeddings_nextn_rows(self.e.ctx, self.n_batch + seq, 1, self._ptr(self.kept[seq]))
            self.defer, self.limit = (list(rows), dict(spans), skip), {}
        elif self.dev:
            # MT4 (2026-12-10): the kept rows of the call's sequences go up in one copy (s25: 32 copies a step at 32
            # requests); the slots between them take their own sequences' kept rows, which only this call reads
            s0, s1 = min(spans), max(spans)
            L.llama_set_embeddings_nextn_rows(self.e.ctx, self.n_batch + s0, s1 - s0 + 1, self._ptr(self.kept[s0:s1 + 1]))
            if self._add_rows is not None:
                self._bulk_rows(rows)
            else:
                self._loop_rows(rows, spans)
        else:
            for i, (token, pos, seq, _) in enumerate(rows):
                state = self.kept[seq] if i == spans[seq][0] else h[i - 1]
                self._add(token, pos, seq, False, self._ptr(state))
        if not self.merge:
            self._process()
        if self.dev:  # MT4: the call's rows come down in one copy, not one a sequence
            if getattr(self, "_down", None) is None or self._down.shape[0] < n:
                self._down = np.empty((max(n, 64), self.n_embd), dtype=np.float32)
            L.llama_get_embeddings_nextn_rows(self.e.ctx, 0, n, self._ptr(self._down))
        for seq, (beg, end) in spans.items():
            # host: the call's rows; device: where they are, and in which call (see settle)
            self.rows[seq] = (beg, end - beg + 1, self.calls) if self.dev else h[beg:end + 1].copy()
            self.first[seq] = rows[beg][1]
            if self.dev:
                self.kept[seq] = self._down[end]
            else:
                self.kept[seq] = h[end]
            self.last[seq] = rows[end][1]

    def _loop_rows(self, rows: Sequence[tuple[int, int, int, bool]], spans: dict[int, list[int]]) -> None:
        """A catch-up's rows one at a time (a library without MT6's llama_batch_ext_add_rows)."""
        for i, (token, pos, seq, _) in enumerate(rows):
            beg, end = spans[seq]
            if self.TAIL and end - beg + 1 > self.TAIL and i <= end - self.TAIL:
                continue  # MT5: before the prompt's tail
            self._add_row(token, pos, seq, self.n_batch + seq if i == beg else i - 1)

    def _bulk_rows(self, rows: Sequence[tuple[int, int, int, bool]]) -> None:
        """MT6 (2026-12-10): the same rows as `_loop_rows` in one native call. s25 counted 31,128 add_token calls, each
        with three more, at about 1 us each: a 7,632-row prompt catch-up spent some 30 ms building its batch."""
        np = self.np
        a = np.array(rows, dtype=np.int64)
        n = len(a)
        i = np.arange(n)
        seq = a[:, 2]
        start = np.ones(n, dtype=bool)
        start[1:] = seq[1:] != seq[:-1]
        stop = np.ones(n, dtype=bool)
        stop[:-1] = start[1:]
        beg = np.maximum.accumulate(np.where(start, i, 0))
        end = np.minimum.accumulate(np.where(stop, i, n)[::-1])[::-1]
        keep = slice(None)
        if self.TAIL:
            keep = ~((end - beg + 1 > self.TAIL) & (i <= end - self.TAIL))  # MT5: before the prompt's tail
        tok = np.ascontiguousarray(a[keep, 0], dtype=np.int32)
        pos = np.ascontiguousarray(a[keep, 1], dtype=np.int32)
        sq = np.ascontiguousarray(seq[keep], dtype=np.int32)
        state = np.ascontiguousarray(np.where(start, self.n_batch + seq, i - 1)[keep], dtype=np.int32)
        out = np.zeros(len(tok), dtype=np.int8)
        c = ctypes
        added = self._add_rows(self.batch, len(tok), tok.ctypes.data_as(c.POINTER(c.c_int32)),
                               pos.ctypes.data_as(c.POINTER(c.c_int32)), sq.ctypes.data_as(c.POINTER(c.c_int32)),
                               state.ctypes.data_as(c.POINTER(c.c_int32)), out.ctypes.data_as(c.POINTER(c.c_int8)))
        if added != len(tok):
            raise RuntimeError(f"the MTP batch refused a token ({added} of {len(tok)} added)")

    def draft(self, wants: dict[int, tuple[Sequence[int], int]], running: int) -> dict[int, list[int]]:
        """Up to `room` greedy drafts for each request (sequence -> (its tokens so far, room)); {} for none."""
        if not wants or (self.max_running is not None and running > self.max_running):
            return {}
        if not self.choice.draft(running):
            self._step = (False, 0.0)
            return {}
        L = self.L
        k = self.choice.k_for(running, self.k)  # GS2: the band's drafts, else the drafter's k
        started = time.perf_counter()
        going: dict[int, tuple[int, int]] = {}  # sequence -> (position of its next draft row, drafts wanted)
        L.llama_batch_ext_clear(self.batch)
        catchup = self._catchup_rows() if self.defer is not None else 0  # MF1: the deferred catch-up goes along
        merged: set[int] = set()
        index: dict[int, int] = {}
        for seq, (context, room) in wants.items():
            pos0 = len(context) - 1  # the last sampled token: the target's next row
            if room < 1 or self.last[seq] != pos0 - 1:  # the MTP cache is not at this request's text
                continue
            rows = self.rows.get(seq)
            if self.merge and rows is not None and rows[2] == self.calls and 0 <= pos0 - 1 - self.first[seq] < rows[1]:
                # MF1: the target's own row of the last accepted token, where the last call left it on the device
                index[seq] = self._add_row(context[-1], pos0, seq, rows[0] + pos0 - 1 - self.first[seq], out=True)
                merged.add(seq)
            elif self.merge:  # MF1: no device row of this call: the kept row through the sequence's slot
                L.llama_set_embeddings_nextn_rows(self.e.ctx, self.n_batch + seq, 1, self._ptr(self.kept[seq]))
                index[seq] = self._add_row(context[-1], pos0, seq, self.n_batch + seq, out=True)
            else:
                index[seq] = self._add(context[-1], pos0, seq, True, self._ptr(self.kept[seq]))
            going[seq] = (pos0, min(room, k))
            self.pending[seq] = pos0
        out: dict[int, list[int]] = {seq: [] for seq in going}
        states: list[Any] = []
        if catchup and not index:
            self._process()
        while index:
            self._process()
            nxt: dict[int, int] = {}
            states = []
            L.llama_batch_ext_clear(self.batch)
            for seq, i in index.items():
                token = int(L.llama_get_sampled_token_ith(self.ctx, i))
                if token < 0:
                    continue
                out[seq].append(token)
                pos0, want = going[seq]
                if len(out[seq]) >= want or self.e.eog(token):
                    continue
                row = self.np.ctypeslib.as_array(L.llama_get_embeddings_nextn_ith(self.ctx, i),
                                                 shape=(self.n_embd,)).copy()
                states.append(row)  # alive until the next call
                nxt[seq] = self._add(token, pos0 + len(out[seq]), seq, True, self._ptr(row))
            index = nxt
        for seq, (pos0, _) in going.items():  # the target's next call brings these positions with its own rows
            if seq in merged:  # MF1: but the first had the target's inputs already: it stays
                L.llama_memory_seq_rm(self.memory, seq, pos0 + 1, -1)
                self.last[seq], self.extra[seq] = pos0, pos0
            else:
                L.llama_memory_seq_rm(self.memory, seq, pos0, -1)
        seconds = time.perf_counter() - started
        self.stop.seconds += seconds
        self.stop.steps += 1
        self._step = (True, seconds)
        return {seq: drafts for seq, drafts in out.items() if drafts}

    pads = True  # PAD5: the engine may fill these drafts with guesses and says how far the request moved

    def settle(self, seq: int, used: int, accepted: int, advanced: int | None = None) -> None:
        """The target verified `used` drafts of `seq` and accepted `accepted`: keep the accepted token's row. With
        PAD5's guesses behind the drafts, `advanced` (accepted drafts and guesses) says which row that is."""
        pos0 = self.pending.pop(seq, None)
        rows = self.rows.get(seq)
        self.stop.drafted += used
        self.stop.accepted += accepted
        if pos0 is None or rows is None or self.first.get(seq) != pos0:
            return
        step = accepted if advanced is None else max(accepted, advanced)
        keep = pos0 + step  # the last accepted position
        if self.dev:
            beg, n, call = rows
            if call != self.calls:  # another target call overwrote the rows: start the request's MTP cache afresh
                self._drop(seq)
                return
            self.L.llama_get_embeddings_nextn_rows(self.e.ctx, beg + min(step, n - 1), 1, self._ptr(self.kept[seq]))
        else:
            self.kept[seq] = rows[min(step, len(rows) - 1)]
        if self.defer is not None and seq in self.defer[1]:  # MF1: not added yet; the catch-up stops at keep
            self.limit[seq] = keep
            self.last[seq] = min(self.last[seq], keep)
        elif self.last[seq] > keep:
            self.L.llama_memory_seq_rm(self.memory, seq, keep + 1, -1)
            self.last[seq] = keep

    def release(self, seq: int) -> None:
        """The request ended: its MTP cache and kept row go (prefix reuse is off under MTP)."""
        self._drop(seq)
        self.lost.discard(seq)  # the slot's next request starts with MTP again

    def _drop(self, seq: int) -> None:
        if self.defer is not None:  # MF1: its deferred rows go too
            self.defer[1].pop(seq, None)
        self.extra.pop(seq, None)
        if 0 <= seq < self.n_seq:
            self.L.llama_memory_seq_rm(self.memory, seq, -1, -1)
            self.kept[seq] = 0.0
            self.last[seq] = -1
            self.rows.pop(seq, None)
            self.pending.pop(seq, None)

    def clear(self) -> None:
        self.defer = None
        self.extra.clear()
        self.L.llama_memory_clear(self.memory, True)
        self.kept[:] = 0.0
        self.last = [-1] * self.n_seq
        self.rows.clear()
        self.pending.clear()
        self.lost.clear()

    def end_step(self, seconds: float, running: int, draft_rows: int, tokens: int) -> None:
        """The target's step took `seconds` (its catch-up call included) and made `tokens` tokens."""
        if self._step is None:
            return
        drafted, draft_seconds = self._step
        self._step = None
        self.choice.observe(running, drafted, seconds + draft_seconds, tokens)

    def summary(self) -> dict[str, Any]:
        return {"kind": "mtp", "k": self.k, "max_running": self.max_running, "device_rows": self.dev,
                "skipped_calls": self.skipped, **self.stop.summary(),
                "ms_per_token": self.choice.summary()}

    def close(self) -> None:
        L = self.L
        if getattr(self, "batch", None):
            L.llama_batch_ext_free(self.batch)
            self.batch = None
        if getattr(self, "ctx", None):
            if getattr(self, "dev", False):
                L.llama_set_ctx_state_src(self.ctx, None)
                if getattr(self.e, "ctx", None):
                    L.llama_set_embeddings_nextn_dev(self.e.ctx, False)
            L.llama_set_embeddings_nextn(self.e.ctx, False, False) if getattr(self.e, "ctx", None) else None
            L.llama_free(self.ctx)
            self.ctx = None
        for chain in self.greedy:
            L.llama_sampler_free(chain)
        self.greedy = []
        self._free_model()

    def _free_model(self) -> None:
        if getattr(self, "model", None) and getattr(self, "own", True):
            self.L.llama_model_free(self.model)
        self.model = None
