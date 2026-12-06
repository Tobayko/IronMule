"""Q4: the model's own multi-token-prediction (MTP) head as the GGUF engine's drafter (2026-12-06).

Qwen3.5 and Qwen4 ship one MTP layer: from the target's hidden state h_p after position p and the token x_(p+1) it
predicts x_(p+2). llama.cpp (ggml-org/llama.cpp, common/speculative.cpp, `draft-mtp`) runs it in a second context of
type LLAMA_CONTEXT_TYPE_MTP on a sidecar GGUF (mtp-*.gguf) whose KV cache follows the target's. This is that driver,
single-head and with the hidden rows on the host, behind the interface of `draft_model.Drafter`:

- `process(rows)`, after every target call: the call's tokens go through the MTP context, each paired with the
  target's hidden row of the token before it (the first of a sequence with the row kept from its previous call), so the
  MTP layer's KV holds every position the target holds. The call's own rows are kept for `settle`.
- `draft(wants)`: per request, the last sampled token (not yet in the target's cache) at the next position with the
  kept row, then up to k - 1 more, each with the MTP context's own hidden row; greedy on the device. The draft
  positions are removed from the MTP cache again, since the next target call brings them back with the target's rows.
- `settle(seq, used, accepted)`: the row of the last accepted token becomes the kept row, and the MTP cache drops the
  rejected positions, as the target's does.

Greedy drafts are verified by the target as every other draft (`speculation.accept`): the answer is the target's own.
"""
from __future__ import annotations

import ctypes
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


class MtpDrafter:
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
        self.stop = _Counts()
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
        h = np.ctypeslib.as_array(L.llama_get_embeddings_nextn(self.e.ctx), shape=(n, self.n_embd))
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
        for seq, (beg, _) in spans.items():
            if rows[beg][1] != self.last[seq] + 1:  # a gap: a new or reused sequence starts from an empty kept row
                self.kept[seq] = 0.0
                if self.last[seq] >= 0:
                    L.llama_memory_seq_rm(self.memory, seq, -1, -1)
        for i, (token, pos, seq, _) in enumerate(rows):
            state = self.kept[seq] if i == spans[seq][0] else h[i - 1]
            self._add(token, pos, seq, False, self._ptr(state))
        self._process()
        for seq, (beg, end) in spans.items():
            self.rows[seq] = h[beg:end + 1].copy()
            self.first[seq] = rows[beg][1]
            self.kept[seq] = h[end]
            self.last[seq] = rows[end][1]

    def draft(self, wants: dict[int, tuple[Sequence[int], int]], running: int) -> dict[int, list[int]]:
        """Up to `room` greedy drafts for each request (sequence -> (its tokens so far, room)); {} for none."""
        if not wants or (self.max_running is not None and running > self.max_running):
            return {}
        L = self.L
        started = time.perf_counter()
        going: dict[int, tuple[int, int]] = {}  # sequence -> (position of its next draft row, drafts wanted)
        L.llama_batch_ext_clear(self.batch)
        index: dict[int, int] = {}
        for seq, (context, room) in wants.items():
            pos0 = len(context) - 1  # the last sampled token: the target's next row
            if room < 1 or self.last[seq] != pos0 - 1:  # the MTP cache is not at this request's text
                continue
            index[seq] = self._add(context[-1], pos0, seq, True, self._ptr(self.kept[seq]))
            going[seq] = (pos0, min(room, self.k))
            self.pending[seq] = pos0
        out: dict[int, list[int]] = {seq: [] for seq in going}
        states: list[Any] = []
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
            L.llama_memory_seq_rm(self.memory, seq, pos0, -1)
        self.stop.seconds += time.perf_counter() - started
        self.stop.steps += 1
        return {seq: drafts for seq, drafts in out.items() if drafts}

    def settle(self, seq: int, used: int, accepted: int) -> None:
        """The target verified `used` drafts of `seq` and accepted `accepted`: keep the accepted token's row."""
        pos0 = self.pending.pop(seq, None)
        rows = self.rows.get(seq)
        self.stop.drafted += used
        self.stop.accepted += accepted
        if pos0 is None or rows is None or self.first.get(seq) != pos0:
            return
        keep = pos0 + accepted  # the last accepted position
        self.kept[seq] = rows[min(accepted, len(rows) - 1)]
        if self.last[seq] > keep:
            self.L.llama_memory_seq_rm(self.memory, seq, keep + 1, -1)
            self.last[seq] = keep

    def release(self, seq: int) -> None:
        """The request ended: its MTP cache and kept row go (prefix reuse is off under MTP)."""
        if 0 <= seq < self.n_seq:
            self.L.llama_memory_seq_rm(self.memory, seq, -1, -1)
            self.kept[seq] = 0.0
            self.last[seq] = -1
            self.rows.pop(seq, None)
            self.pending.pop(seq, None)

    def clear(self) -> None:
        self.L.llama_memory_clear(self.memory, True)
        self.kept[:] = 0.0
        self.last = [-1] * self.n_seq
        self.rows.clear()
        self.pending.clear()

    def end_step(self, seconds: float, running: int, draft_rows: int, tokens: int) -> None:
        pass

    def summary(self) -> dict[str, Any]:
        return {"kind": "mtp", "k": self.k, "max_running": self.max_running, **self.stop.summary()}

    def close(self) -> None:
        L = self.L
        if getattr(self, "batch", None):
            L.llama_batch_ext_free(self.batch)
            self.batch = None
        if getattr(self, "ctx", None):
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
