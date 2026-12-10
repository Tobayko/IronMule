"""Q4 (ironmule/mtp.py): the MTP drafter's bookkeeping against a scripted llama.cpp: which hidden row each MTP entry
is paired with, which positions its cache keeps, and which row stays for the next draft."""
import ctypes

import numpy as np
import pytest

from ironmule.mtp import DraftChoice, MtpDrafter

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
        self.target_rows = np.zeros((1024 + 2, N_EMBD), dtype=np.float32)  # n_batch rows, then one per sequence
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

    def llama_batch_ext_set_embd_state_row(self, batch, idx, row):
        self.entries[idx]["row"] = row
        return True

    def llama_process(self, ctx, kind, batch):
        for e in self.entries:  # a device state row is read when the call runs
            if "row" in e:
                e["state"] = float(self.target_rows[e["row"]][0])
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


class FakeDev(Fake):
    """llama.cpp with the target's hidden rows on the device (llama_set_embeddings_nextn_dev)."""
    llama_batch_ext_add_rows = None  # a library without MT6

    def llama_set_embeddings_nextn_dev(self, ctx, value):
        return True

    def llama_set_ctx_state_src(self, ctx, src):
        return True

    def llama_set_embeddings_nextn_rows(self, ctx, row0, n, data):
        self.target_rows[row0:row0 + n] = np.ctypeslib.as_array(data, shape=(n, N_EMBD))
        return True

    def llama_get_embeddings_nextn_rows(self, ctx, row0, n, out):
        np.ctypeslib.as_array(out, shape=(n, N_EMBD))[:] = self.target_rows[row0:row0 + n]
        return True

    def llama_get_embeddings_nextn(self, ctx):
        raise AssertionError("with device rows the target's rows do not come to the host")


class FakeBulk(FakeDev):
    """FakeDev with MT6's llama_batch_ext_add_rows: n entries in one call."""

    def __init__(self):
        super().__init__()
        self.bulk = 0

    def llama_batch_ext_add_rows(self, batch, n, tokens, pos, seqs, rows, outs):
        self.bulk += 1
        get = lambda p: np.ctypeslib.as_array(p, shape=(n,)).tolist() if n else []  # noqa: E731
        for token, p_, seq, row, out in zip(get(tokens), get(pos), get(seqs), get(rows), get(outs)):
            self.entries.append({"token": token, "seq": seq, "pos": p_, "out": bool(out), "row": row})
        return n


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


@pytest.mark.parametrize("fake", [Fake, FakeDev, FakeBulk])
def test_mtp_pairs_shifted_rows_drafts_and_keeps_the_accepted_row(fake):
    L = fake()
    mtp = MtpDrafter(Engine(L), "mtp.gguf", k=3)
    assert L.loaded is True and mtp.dev is (fake is not Fake)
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


@pytest.mark.parametrize("fake", [Fake, FakeDev, FakeBulk])
def test_mtp_drafts_nothing_where_its_cache_is_not_at_the_request_and_resets_released_sequences(fake):
    L = fake()
    mtp = MtpDrafter(Engine(L), "mtp.gguf", k=2)
    target_call(L, mtp, [(10, 0, 1, True)])
    assert mtp.draft({1: ([10, 11, 12], 4)}, running=1) == {}  # position 2 needs position 1 processed
    mtp.release(1)
    assert mtp.last[1] == -1 and mtp.kept[1][0] == 0.0 and L.removed[-1] == (1, -1)
    with pytest.raises(RuntimeError, match="apart"):
        target_call(L, mtp, [(1, 0, 0, False), (2, 0, 1, False), (3, 1, 0, False)])


def test_the_drafter_measures_both_sides_per_load_and_drafts_only_where_cheaper():
    choice = DraftChoice()
    price = {(1, True): 0.010, (1, False): 0.016, (32, True): 0.020, (32, False): 0.012}  # seconds a token
    picks = {1: [], 32: []}
    for _ in range(200):
        for running in (1, 32):
            side = choice.draft(running)
            picks[running].append(side)
            choice.observe(running, side, price[(running, side)] * 10, 10)
    tail = {r: p[-64:] for r, p in picks.items()}
    # the cheaper side, the other every 16th step of the band; where plain was clearly cheaper the band went off
    assert sum(tail[1]) == 60 and sum(tail[32]) == 0 and choice.off(32) and not choice.off(1)
    assert choice.band(3) == 4 and choice.band(1000) == 256
    assert choice.summary()["1"] == {"plain": 16.0, "mtp": 10.0, "off": False}


def test_gs1_always_drafts_on_every_step_and_never_switches_a_band_off(monkeypatch):
    monkeypatch.setattr(DraftChoice, "ALWAYS", True)
    choice = DraftChoice()
    for _ in range(3 * DraftChoice.MIN_STEPS + DraftChoice.EXPLORE):
        for running in (1, 8):
            assert choice.draft(running) is True  # no plain step: the target's row count stays the same
            choice.observe(running, True, 0.020, 1)
            choice.observe(running, False, 0.010, 1)  # plain clearly cheaper, as measured elsewhere
    assert not choice.off(1) and not choice.off(8)


def test_gs1_with_a_limit_drafts_on_every_step_up_to_it_and_is_off_above_from_the_start(monkeypatch):
    monkeypatch.setattr(DraftChoice, "ALWAYS", True)
    monkeypatch.setattr(DraftChoice, "ALWAYS_UPTO", 2)
    choice = DraftChoice()
    assert choice.draft(1) and choice.draft(2)
    assert choice.off(3) and choice.off(32) and not choice.draft(8)  # no drafts and no catch-up from 3 requests on
    assert not choice.off(1) and not choice.off(2)


def test_gs2_drafts_a_fixed_number_per_band_on_every_step_and_a_zero_band_is_off_from_the_start(monkeypatch):
    from ironmule.mtp import parse_ks

    assert parse_ks("1:3, 8:1,64:0") == {1: 3, 8: 1, 64: 0}
    with pytest.raises(ValueError):
        parse_ks("3:1")  # not a band
    monkeypatch.setattr(DraftChoice, "KS", "2:3,8:1,64:0")
    choice = DraftChoice()
    assert [choice.k_for(r, 5) for r in (1, 2, 3, 8, 9, 32, 64, 200)] == [5, 3, 3, 1, 1, 1, 0, 0]
    for _ in range(3 * DraftChoice.MIN_STEPS + DraftChoice.EXPLORE):
        for running in (1, 8, 32):
            assert choice.draft(running) is True
            choice.observe(running, True, 0.030, 1)
            choice.observe(running, False, 0.010, 1)  # plain clearly cheaper: the table still decides
    assert choice.off(64) and choice.off(100) and not choice.draft(64) and not choice.off(32)

    L = Fake()
    mtp = MtpDrafter(Engine(L), "mtp.gguf", k=3)
    mtp.choice = choice
    target_call(L, mtp, [(10, 0, 0, True)])
    assert mtp.draft({0: ([10, 11], 4)}, running=8) == {0: [12]}  # band 8: one draft
    assert mtp.draft({0: ([10, 11], 4)}, running=2) == {0: [12, 13, 14]}  # band 2: three


def test_a_step_the_drafter_did_not_choose_is_not_counted():
    L = Fake()
    mtp = MtpDrafter(Engine(L), "mtp.gguf", k=2)
    mtp.end_step(0.5, 1, 0, 3)  # no draft() this step: nothing to attribute
    assert mtp.choice.count == {}
    target_call(L, mtp, [(10, 0, 0, True)])
    assert mtp.draft({0: ([10, 11], 4)}, running=1) == {0: [12, 13]}  # the first steps of a band draft
    mtp.end_step(0.016, 1, 0, 3)
    assert mtp.choice.count == {(1, True): 1}
    mtp.choice.count[(1, True)] = DraftChoice.MIN_STEPS
    assert mtp.draft({0: ([10, 11, 12, 13], 4)}, running=1) == {}  # then the plain side, without draft calls
    mtp.end_step(0.016, 1, 0, 1)
    assert mtp.choice.count[(1, False)] == 1


def test_device_rows_overwritten_by_another_target_call_restart_the_request():
    L = FakeDev()
    mtp = MtpDrafter(Engine(L), "mtp.gguf", k=2)
    target_call(L, mtp, [(10, 0, 0, True)])
    assert mtp.draft({0: ([10, 11], 4)}, running=1) == {0: [12, 13]}
    target_call(L, mtp, [(11, 1, 0, True), (12, 2, 0, True), (13, 3, 0, True)])
    target_call(L, mtp, [(7, 0, 1, True)])  # another call before settle: sequence 0's rows are gone
    mtp.settle(0, used=2, accepted=1)
    assert mtp.last[0] == -1 and mtp.kept[0][0] == 0.0 and L.removed[-1] == (0, -1)


def test_a_band_where_plain_is_clearly_cheaper_goes_off_and_its_requests_skip_the_mtp_layer():
    choice = DraftChoice()
    for _ in range(DraftChoice.MIN_STEPS):
        choice.observe(8, True, 0.020, 1)  # 20 ms a token with drafts
        choice.observe(8, False, 0.012, 1)  # 12 ms without: plain clearly cheaper
        choice.observe(1, True, 0.010, 1)
        choice.observe(1, False, 0.011, 1)  # close: band 1 stays on
    assert choice.off(8) and choice.off(5) and not choice.off(1)
    assert choice.draft(8) is False and choice.summary()["8"]["off"] is True

    L = FakeDev()
    mtp = MtpDrafter(Engine(L), "mtp.gguf", k=2)
    mtp.choice = choice
    target_call(L, mtp, [(10, 0, 0, True)])  # one request: band 1, processed
    calls = len(L.calls)
    mtp.n_seq = 8
    mtp.last += [-1] * 6
    mtp.kept = mtp.np.zeros((8, 4), dtype=mtp.np.float32)
    many = [(11, 1, 0, True)] + [(20 + s, 0, s, True) for s in range(1, 6)]  # six requests: band 8, off
    target_call(L, mtp, many)
    assert len(L.calls) == calls and mtp.skipped == 1 and mtp.lost == set(range(6))
    assert mtp.last[0] == -1 and L.removed[-1][1] == -1  # request 0 lost its MTP cache
    assert mtp.draft({0: ([10, 11, 12], 4)}, running=1) == {}  # back to one request: the lost one cannot draft
    target_call(L, mtp, [(12, 2, 0, True)])  # and its later calls skip the layer
    assert len(L.calls) == calls
    mtp.release(0)  # the request ended: the slot's next request has MTP again
    target_call(L, mtp, [(30, 0, 0, True)])
    assert len(L.calls) == calls + 1 and mtp.last[0] == 0


@pytest.mark.parametrize("fake", [Fake, FakeDev, FakeBulk])
def test_pad5_guesses_behind_the_drafts_move_the_kept_row_but_not_the_acceptance(fake):
    L = fake()
    mtp = MtpDrafter(Engine(L), "mtp.gguf", k=3)
    assert mtp.pads is True
    target_call(L, mtp, [(10, 0, 0, False), (11, 1, 0, False), (12, 2, 0, True)])
    assert mtp.draft({0: ([10, 11, 12, 50], 1)}, running=1) == {0: [51]}  # room for one draft
    # the engine filled the step with two guesses (50 again); 51 and the first guess were accepted
    target_call(L, mtp, [(50, 3, 0, True), (51, 4, 0, True), (50, 5, 0, True), (50, 6, 0, True)])
    mtp.settle(0, used=1, accepted=1, advanced=2)
    assert mtp.stop.drafted == 1 and mtp.stop.accepted == 1  # the guesses are not the drafts' acceptance
    assert mtp.last[0] == 5 and L.removed[-1] == (0, 6) and mtp.kept[0][0] == 150.0  # the row of position 5
    assert mtp.draft({0: ([10, 11, 12, 50, 51, 50, 77], 2)}, running=1) == {0: [78, 79]}


def test_mf1_the_catch_up_goes_with_the_next_draft_call_and_its_first_draft_row_stays(monkeypatch):
    monkeypatch.setattr(MtpDrafter, "MERGE", True)
    L = FakeDev()
    mtp = MtpDrafter(Engine(L), "mtp.gguf", k=2)
    assert mtp.merge
    target_call(L, mtp, [(10, 0, 0, False), (11, 1, 0, False), (12, 2, 0, True)])  # a prompt of three tokens
    assert L.calls == [] and mtp.last[0] == 2 and mtp.kept[0][0] == 112.0  # deferred, the kept row already read

    drafts = mtp.draft({0: ([10, 11, 12, 50], 7)}, running=1)
    assert drafts == {0: [51, 52]}
    first = L.calls[0]  # the prompt's catch-up and the first draft row in one call
    assert [(e["token"], e["pos"], e["state"], e["out"]) for e in first] == [
        (10, 0, 0.0, False), (11, 1, 110.0, False), (12, 2, 111.0, False), (50, 3, 112.0, True)]
    assert len(L.calls) == 2  # then the second draft alone
    assert L.removed[-1] == (0, 4) and mtp.last[0] == 3  # position 3 had the target's inputs: it stays

    # the verify call: 50 (already in the MTP cache), 51, 52; 51 accepted, 52 rejected
    target_call(L, mtp, [(50, 3, 0, True), (51, 4, 0, True), (52, 5, 0, True)])
    assert len(L.calls) == 2  # deferred again
    mtp.settle(0, used=2, accepted=1)
    assert mtp.last[0] == 4 and mtp.kept[0][0] == 151.0 and mtp.limit == {0: 4}
    nxt = mtp.draft({0: ([10, 11, 12, 50, 51, 77], 1)}, running=1)  # 77: the target's token after 51
    assert nxt == {0: [78]}
    call = L.calls[2]  # 50 skipped (already there), 51 with the row of 50, the rejected 52 left out, then the draft
    assert [(e["token"], e["pos"], e["state"], e["out"]) for e in call] == [(51, 4, 150.0, False), (77, 5, 151.0, True)]
    assert len(L.calls) == 3 and mtp.last[0] == 5 and mtp.extra == {0: 5}

    # a step without drafts: the engine flushes the deferred catch-up before its next target call
    target_call(L, mtp, [(77, 5, 0, True), (78, 6, 0, True)])
    mtp.settle(0, used=1, accepted=1)
    mtp.flush()
    assert [(e["token"], e["pos"], e["state"]) for e in L.calls[-1]] == [(78, 6, 177.0)] and mtp.defer is None


@pytest.mark.parametrize("fake", [FakeDev, FakeBulk])
def test_mt5_a_long_prompt_goes_through_the_mtp_layer_with_its_last_rows_only(monkeypatch, fake):
    monkeypatch.setattr(MtpDrafter, "TAIL", 2)
    L = fake()
    mtp = MtpDrafter(Engine(L), "mtp.gguf", k=1)
    target_call(L, mtp, [(10, 0, 0, False), (11, 1, 0, False), (12, 2, 0, False), (13, 3, 0, True),
                         (20, 0, 1, True)])  # a prompt of four tokens and one of one
    # sequence 0: tokens 12 and 13 only, 12 with the target's row of 11 (row 1), not the kept row; sequence 1 whole
    assert [(e["token"], e["pos"], e["state"]) for e in L.calls[0]] == [(12, 2, 111.0), (13, 3, 112.0), (20, 0, 0.0)]
    assert mtp.last == [3, 0] + [-1] * (len(mtp.last) - 2) and mtp.kept[0][0] == 113.0


def test_mt6_a_catch_up_goes_into_the_batch_in_one_call_with_the_rows_of_the_loop():
    calls = {}
    for fake in (FakeDev, FakeBulk):
        L = fake()
        mtp = MtpDrafter(Engine(L), "mtp.gguf", k=1)
        target_call(L, mtp, [(10, 0, 0, False), (11, 1, 0, True), (20, 0, 1, False), (21, 1, 1, True)])
        target_call(L, mtp, [(12, 2, 0, True), (22, 2, 1, True)])
        calls[fake] = (L.calls, mtp.kept.copy(), list(mtp.last))
    assert calls[FakeDev][0] == calls[FakeBulk][0]
    assert (calls[FakeDev][1] == calls[FakeBulk][1]).all() and calls[FakeDev][2] == calls[FakeBulk][2]
    assert L.bulk == 2  # one native call per catch-up


def test_mt6_a_refused_row_is_an_error(monkeypatch):
    L = FakeBulk()
    monkeypatch.setattr(L, "llama_batch_ext_add_rows", lambda *a: 1)
    mtp = MtpDrafter(Engine(L), "mtp.gguf", k=1)
    with pytest.raises(RuntimeError, match="refused a token"):
        target_call(L, mtp, [(10, 0, 0, False), (11, 1, 0, True)])
