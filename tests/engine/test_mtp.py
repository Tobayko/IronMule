"""Q4 (ironmule/mtp.py): the MTP drafter's bookkeeping against a scripted llama.cpp: which hidden row each MTP entry
is paired with, which positions its cache keeps, and which row stays for the next draft."""
import ctypes

import numpy as np
import pytest

from ironmule.mtp import MtpDrafter

N_EMBD = 4


class ModelParams(ctypes.Structure):
    _fields_ = [("n_gpu_layers", ctypes.c_int32), ("load_mtp", ctypes.c_bool)]


class ContextParams(ctypes.Structure):
    _fields_ = [("ctx_type", ctypes.c_int), ("n_ctx", ctypes.c_uint32), ("n_batch", ctypes.c_uint32),
                ("n_ubatch", ctypes.c_uint32), ("n_seq_max", ctypes.c_uint32), ("n_threads", ctypes.c_int32),
                ("n_threads_batch", ctypes.c_int32), ("flash_attn_type", ctypes.c_int), ("kv_unified", ctypes.c_bool),
                ("offload_kqv", ctypes.c_bool), ("ctx_other", ctypes.c_void_p),
                ("n_outputs_max_per_seq", ctypes.c_uint32)]


class Embd(ctypes.Structure):
    _fields_ = [("data", ctypes.POINTER(ctypes.c_float)), ("n_rows", ctypes.c_size_t), ("n_embd", ctypes.c_size_t)]


class Fake:
    """llama.cpp as the drafter calls it. The MTP head drafts token + 1 and returns the row [token] * N_EMBD."""
    LLAMA_CONTEXT_TYPE_MTP, LLAMA_PROCESS_TYPE_DECODE = 1, 1
    llama_embd = Embd

    def __init__(self):
        self.target_rows = np.zeros((64, N_EMBD), dtype=np.float32)
        self.calls, self.removed, self.entries, self.out_rows = [], [], [], []
        self.loaded = None

    def llama_model_default_params(self):
        return ModelParams()

    def llama_model_load_from_file(self, path, params):
        self.loaded = params.load_mtp
        return "mtp-model"

    def llama_model_n_embd_out(self, model):
        return N_EMBD

    def llama_context_default_params(self):
        return ContextParams()

    def llama_n_ctx(self, ctx):
        return 1024

    llama_n_batch = llama_n_ubatch = llama_n_ctx

    def llama_n_seq_max(self, ctx):
        return 2

    def llama_init_from_model(self, model, params):
        assert params.ctx_type == 1 and params.ctx_other == 4096  # paired with the target's context
        return "mtp-ctx"

    def llama_get_memory(self, ctx):
        return "mtp-mem"

    def llama_set_embeddings_nextn(self, ctx, value, masked):
        pass

    def llama_sampler_chain_init(self, params):
        return object()

    def llama_sampler_chain_default_params(self):
        return None

    def llama_sampler_chain_add(self, chain, sampler):
        pass

    def llama_sampler_init_greedy(self):
        return None

    def llama_set_sampler(self, ctx, seq, chain):
        return True

    def llama_batch_ext_init(self, ctx):
        return "batch"

    def llama_batch_ext_clear(self, batch):
        self.entries = []

    def llama_batch_ext_add_token(self, batch, seq, token):
        self.entries.append({"token": token, "seq": seq})
        return len(self.entries) - 1

    def llama_batch_ext_set_pos(self, batch, idx, pos):
        self.entries[idx]["pos"] = pos[0]

    def llama_batch_ext_set_output_logits(self, batch, idx, out):
        self.entries[idx]["out"] = out

    def llama_batch_ext_set_embd_state(self, batch, idx, embd):
        self.entries[idx]["state"] = float(embd.data[0])

    def llama_process(self, ctx, kind, batch):
        self.calls.append([dict(e) for e in self.entries])
        self.out_rows = [np.full(N_EMBD, e["token"], dtype=np.float32) for e in self.entries]
        return 0

    def llama_get_sampled_token_ith(self, ctx, i):
        return self.calls[-1][i]["token"] + 1

    def llama_get_embeddings_nextn_ith(self, ctx, i):
        return self.out_rows[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def llama_get_embeddings_nextn(self, ctx):
        return self.target_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def llama_memory_seq_rm(self, mem, seq, p0, p1):
        self.removed.append((seq, p0))
        return True


class Engine:
    gpu_layers, threads, model, ctx = 0, 4, "target-model", ctypes.c_void_p(4096)
    settings = {"flash_attn": True, "kv_unified": False}

    def __init__(self, L):
        self.L = L

    def eog(self, token):
        return False


def target_call(L, mtp, rows):
    for i, (token, _, _, _) in enumerate(rows):  # the target's hidden row of a token: 100 + token
        L.target_rows[i] = 100 + token
    mtp.process(rows)


def test_mtp_pairs_shifted_rows_drafts_and_keeps_the_accepted_row():
    L = Fake()
    mtp = MtpDrafter(Engine(L), "mtp.gguf", k=3)
    assert L.loaded is True
    target_call(L, mtp, [(10, 0, 0, False), (11, 1, 0, False), (12, 2, 0, True)])  # a prompt of three tokens
    catchup = L.calls[-1]
    # each token with the row of the token before it; the first with the empty kept row
    assert [(e["token"], e["pos"], e["state"]) for e in catchup] == [(10, 0, 0.0), (11, 1, 110.0), (12, 2, 111.0)]
    assert mtp.last[0] == 2 and mtp.kept[0][0] == 112.0

    drafts = mtp.draft({0: ([10, 11, 12, 50], 7)}, running=1)  # 50: the token the prompt's last row gave
    assert drafts == {0: [51, 52, 53]}
    first, second = L.calls[-3], L.calls[-2]
    assert (first[0]["token"], first[0]["pos"], first[0]["state"]) == (50, 3, 112.0)
    assert (second[0]["token"], second[0]["pos"], second[0]["state"]) == (51, 4, 50.0)  # the MTP row of 50
    assert L.removed[-1] == (0, 3)  # the draft positions leave the MTP cache again

    target_call(L, mtp, [(50, 3, 0, True), (51, 4, 0, True), (52, 5, 0, True), (53, 6, 0, True)])
    mtp.settle(0, used=3, accepted=1)  # 51 accepted, 52 rejected
    assert mtp.last[0] == 4 and L.removed[-1] == (0, 5) and mtp.kept[0][0] == 151.0
    assert mtp.stop.drafted == 3 and mtp.stop.accepted == 1
    nxt = mtp.draft({0: ([10, 11, 12, 50, 51, 77], 2)}, running=1)  # 77: the target's token after 51
    assert nxt == {0: [78, 79]} and L.calls[-2][0]["pos"] == 5 and L.calls[-2][0]["state"] == 151.0


def test_mtp_drafts_nothing_where_its_cache_is_not_at_the_request_and_resets_released_sequences():
    L = Fake()
    mtp = MtpDrafter(Engine(L), "mtp.gguf", k=2)
    target_call(L, mtp, [(10, 0, 1, True)])
    assert mtp.draft({1: ([10, 11, 12], 4)}, running=1) == {}  # position 2 needs position 1 processed
    mtp.release(1)
    assert mtp.last[1] == -1 and mtp.kept[1][0] == 0.0 and L.removed[-1] == (1, -1)
    with pytest.raises(RuntimeError, match="apart"):
        target_call(L, mtp, [(1, 0, 0, False), (2, 0, 1, False), (3, 1, 0, False)])
