"""A hybrid suffix is reversible once, and only before the next native step."""

from types import SimpleNamespace

import pytest

from ironmule.ggml_engine import GgmlEngine, Job
from ironmule.ggml_memory import qwen35_memory
from ironmule.ggml_recurrent import PromptCursor, RecurrentPlan, RecurrentVerifier
from tests.engine.test_ggml_engine import _streams_engine


def candidate(*, depth=2, physical=32):
    e, calls, removed = _streams_engine()
    e.speculate, e.recurrent, e.shared, e.prefix_reuse = False, True, False, False
    e.prefill_batch = True
    e.max_rows, e.batch_cap, e.pad_to = 16, 256, {}
    e.L.llama_n_rs_seq = lambda ctx: depth
    e.L.llama_n_ubatch = lambda ctx: physical
    params = SimpleNamespace(n_rs_seq=0)
    e._recurrent_plan = RecurrentPlan(depth, e.seqs)
    e._verification = RecurrentVerifier(e._recurrent_plan, e, params, e.seqs, False)
    assert params.n_rs_seq == depth
    e._verification.bind(e)
    return e, calls, removed


def prompt(a=7, b=7):
    # The stub's target argmax is 7. The first suffix appears twice and
    # continues with a,b in the prompt. Changing either forces a real trim.
    return [4, 5, 6, 7, a, b, 11, 4, 5, 6]


def clean(e):
    assert not e._kept and e._free == list(range(e.seqs))
    assert not e._verification._cursors and not e._verification._blocked
    assert all(e.L.llama_memory_seq_pos_max(e.memory, i) == -1 for i in e._free)


def test_continuation_tracks_the_confirmed_span_across_collisions():
    # The latest occurrence of 4 5 6 continues with the wrong token 10.
    cursor = PromptCursor([1, 2, 3, 4, 5, 6, 8, 9, 4, 5, 6, 10, 11], 3)
    assert not cursor.offer([1, 2], 2)
    assert cursor.offer([1, 2, 3], 2) == [4, 5]
    assert cursor.offer([1, 2, 3, 4, 5, 6], 2) == [8, 9]
    # Even a correct guess is not evidence until the target emits it.
    assert cursor.offer([1, 2, 3, 4, 5, 6, 12], 2) == []
    assert cursor.offer([1, 2, 3, 4, 5, 6, 12, 4, 5, 6], 2) == []
    fresh = PromptCursor(cursor.source, 3)
    assert fresh.offer([4, 5, 6], 2) == []
    assert fresh.offer([1, 2, 3, 4, 5, 6], 2) == [8, 9]
    assert fresh.offer([1, 2, 3, 4, 5, 6, 8, 9, 4, 5, 6], 2) == [10, 11]


@pytest.mark.parametrize("stop", [0, 1, 2])
def test_prompt_only_path_keeps_stop_tokens_and_cursor_out_of_the_next_request(stop):
    e, calls, _ = candidate()
    e._verification.plan = RecurrentPlan(2, 4, 3, anchored=True)
    e.L.llama_vocab_is_eog = lambda vocab, token: token == 15
    inputs = [7, 7, 7] + [10, 11][:stop] + [15, 1]
    e.run([Job(inputs, 7)])
    assert len(calls[3]) == 1 + stop and all(t != 15 for row in calls[1:] for t, _, _ in row)
    assert e._verification.proposed == stop and e._verification.rollbacks == int(stop > 0)
    clean(e)
    assert e.run([Job([4, 5, 6], 7)])[0].tokens == [7] * 7
    assert e._verification.proposed == stop
    clean(e)


@pytest.mark.parametrize(("a", "b", "trim", "pause"), [(7, 7, None, 0), (8, 7, 11, 1), (7, 8, 12, 0)])
def test_two_streams_trim_only_the_wrong_prefix_then_reuse_slots(a, b, trim, pause):
    e, calls, removed = candidate()
    seen = [[], []]
    jobs = [Job(prompt(), 8, seen[0].append), Job(prompt(a, b), 7, seen[1].append)]
    assert e.run(jobs) == jobs
    assert seen == [j.tokens for j in jobs] == [[7] * 8, [7] * 7]
    assert [j.reason for j in jobs] == ["length"] * 2
    assert [(s, start, end) for s, start, end in removed if start >= 0] == (
        [] if trim is None else [(1, trim, -1)])
    assert calls[1] == [(7, 10, 0), (7, 11, 0), (7, 12, 0), (7, 10, 1), (a, 11, 1), (b, 12, 1)]
    assert e._verification.paused == pause
    clean(e)
    before = e._verification.steps
    assert e.run([Job(prompt(), 6)])[0].tokens == [7] * 6
    assert e._verification.steps > before
    clean(e)


@pytest.mark.parametrize("failure", ["refused", "lied", "position", "incomplete", "invalid"])
def test_failed_second_stream_stops_the_whole_unpublished_step(failure):
    e, _, _ = candidate()
    rm, pos, decode = e.L.llama_memory_seq_rm, e.L.llama_memory_seq_pos_max, e._decode
    if failure in ("refused", "lied"):
        e.L.llama_memory_seq_rm = lambda m, i, start, end: (
            failure == "lied" if start >= 0 else rm(m, i, start, end))
    if failure == "position":
        e.L.llama_memory_seq_pos_max = lambda m, i: 8 if i == 1 and pos(m, i) >= 0 else pos(m, i)
    if failure in ("incomplete", "invalid"):
        def damaged(rows):
            got = decode(rows)
            if len(rows) == 6:
                return got[:-1] + ([] if failure == "incomplete" else [16])
            return got

        e._decode = damaged
    seen = [[], []]
    with pytest.raises(RuntimeError, match="recurrent verification"):
        e.run([Job(prompt(), 7, seen[0].append), Job(prompt(7, 9), 7, seen[1].append)])
    assert seen == [[7], [7]] and e._verification.failed
    clean(e)
    with pytest.raises(RuntimeError, match="unavailable"):
        e.run([Job([9, 6, 4], 1)])


def test_native_boundary_no_placeholder_or_unqualified_join():
    e, calls, _ = candidate(physical=5)
    jobs = [Job(prompt(), 5), Job(prompt(), 5)]
    e.run(jobs)
    # Three rows per member would cross the last microbatch boundary.
    assert len(calls[1]) == 4 and e._verification.steps
    clean(e)
    more = Job(prompt(9), 3, hardware_probe=True)
    jobs = [Job(prompt(), 5), Job(prompt(), 1), Job(prompt(), 5)]
    before = e._verification.steps
    e.run(jobs)
    assert e._verification.steps == before  # gap in the middle
    assert e.run([more])[0].tokens == [7] * 3 and e._verification.steps == before
    clean(e)


def test_cancellation_inside_a_verified_block_and_late_arrival():
    e, calls, _ = candidate()
    seen = []
    first = Job(prompt(), 7, seen.append, lambda: len(seen) == 2)
    other = Job(prompt(9), 4)
    joined = False

    def admit(free):
        nonlocal joined
        if not joined and first.reason == "cancelled":
            joined = True
            return [other]
        return []

    held = Job(prompt(), 8)
    assert e.run([first, held], admit=admit) == [first, held, other]
    assert len(calls[1]) == 6 and joined
    assert seen == first.tokens == [7, 7] and first.reason == "cancelled"
    assert held.tokens == [7] * 8 and other.tokens == [7] * 4
    clean(e)


@pytest.mark.parametrize("field", ["unified", "shared", "speculate", "pack", "prefix_reuse", "architecture",
                                    "position", "snapshots", "abi", "capacity"])
def test_unsupported_context_cannot_claim_verification(field):
    e, _, _ = candidate()
    params = SimpleNamespace(n_rs_seq=0)
    if field in ("shared", "speculate", "pack", "prefix_reuse"):
        setattr(e, field, True)
    elif field == "architecture":
        e.recurrent = False
    elif field == "position":
        del e.L.llama_memory_seq_pos_max
    elif field == "abi":
        del params.n_rs_seq
    elif field == "snapshots":
        e.L.llama_n_rs_seq = lambda ctx: 1
    elif field == "capacity":
        e.L.llama_n_ubatch = lambda ctx: 1
    with pytest.raises(ValueError):
        RecurrentVerifier(e._recurrent_plan, e, params, e.seqs, field == "unified").bind(e)
    with pytest.raises(RuntimeError, match="fresh context"):
        e.reconfigure(1, {})


def test_plain_engine_stays_snapshot_free_and_memory_charges_only_extra_state_planes():
    assert GgmlEngine._recurrent_plan is GgmlEngine._verification is None
    geometry = {"inner": 4096, "state": 128, "groups": 16, "conv": 4}
    base = qwen35_memory(40, 1024, 513, **geometry)
    bound = qwen35_memory(40, 1024, 513, **geometry, snapshots=2)
    assert bound == base + 2 * (base - 40 * 1024 * 768)
    for snapshots in (True, -1, 0.5):
        with pytest.raises(ValueError):
            qwen35_memory(40, 1024, 513, **geometry, snapshots=snapshots)
    for depth, width, match in [(True, 1, 4), (0, 1, 4), (5, 1, 4), (2, 17, 4), (2, 1, 1)]:
        with pytest.raises(ValueError):
            RecurrentPlan(depth, width, match)
