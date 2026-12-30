"""Static models only. Missing waits, hidden aliasing and unsafe reuse must fail."""

from itertools import permutations

import pytest

from ironmule import tile_pipeline as pipe


def _program(depth=8, n=2):
    return tuple(map(tuple, pipe.propose(depth, n)["steps"]))


def test_both_real_widths_need_a_layout_change_to_expose_a_second_buffer():
    for width, tight, padded in ((8, 37408, 41504), (16, 42048, 46144)):
        result = pipe.plan(width)
        assert not result["activation_allowed"] and result["elapsed_ns"] is None
        assert result["selected_slots"] == len(result["choices"]) == 2
        old, choice = result["choices"]
        assert (
            old["schedule"]["barriers"] == 15
            and not old["schedule"]["potential_overlap"]
        )
        assert choice["schedule"]["lead"] == [1] * 7 + [0]
        assert choice["schedule"]["waits"] == choice["schedule"]["barriers"] == 8
        assert choice["layout"]["shared_bytes"] == tight
        assert choice["linear_control"]["shared_bytes"] == padded
        assert choice["layout"]["pitch"] == 32 and choice["layout"]["mask"] == 7
        assert (
            choice["linear_control"]["pitch"] == 36
            and not choice["linear_control"]["mask"]
        )
        assert choice["layout"]["unused_bytes"] == 0
        assert choice["edges"]["read_to_reuse"] == 6 * (1024 + width * 18)
        assert choice["edges"]["copy_to_read"] == 8 * (1024 + width * 18)
        assert pipe.Layout(width, 32, 0, 2).check()["read_extra"] == 2 * 128 * 7
        with pytest.raises(ValueError):
            pipe.Layout(width, 52, 0, 2).check()


def test_every_missing_instruction_and_invalid_destination_is_rejected():
    code = _program()
    layout = pipe.Layout(8, 32, 7, 2)
    assert pipe.edges(code, 8, layout)["lanes"] == 256
    for i, op in enumerate(code):
        omitted = code[:i] + code[i + 1 :]
        changed = code[:i] + ((op[0], op[1], op[2] ^ 1),) + code[i + 1 :]
        for altered in (omitted, changed):
            with pytest.raises(ValueError):
                pipe.check(altered, 8, 2)
            with pytest.raises(ValueError):
                pipe.edges(altered, 8, layout)


def test_wait_is_local_and_new_copy_is_a_distinct_overwrite_hazard():
    code = _program()
    layout = pipe.Layout(8, 36, 0, 2)
    # A CTA fence ahead of the first wait cannot publish its bytes.
    wrong = code[:2] + (code[3], code[2]) + code[4:]
    with pytest.raises(ValueError):
        pipe.edges(wrong, 8, layout)
    # All instructions present, but group two can race with the last
    # readers of zero. Copy before their collective has completed.
    i = code.index(("issue", 2, 0))
    assert code[i - 1] == ("barrier", 1, -1)
    early = code[: i - 1] + code[i : i + 2] + code[i - 1 : i] + code[i + 2 :]
    with pytest.raises(ValueError, match="overwrite"):
        pipe.edges(early, 8, layout)
    with pytest.raises(ValueError, match="live data"):
        pipe.check(early, 8, 2)
    with pytest.raises(ValueError):
        pipe.check(early, 8, True)


def test_complete_depth_two_grammar_with_one_fence_after_each_copy():
    # Exhaust the six order-preserving interleavings of two ordered copies and reads
    # for the minimal two-fence subgrammar, independently of memoization.
    moves = (("issue", 0, 0), ("issue", 1, 1), ("consume", 0, 0), ("consume", 1, 1))
    seen = set()
    for permutation in permutations(moves):
        if [k for o, k, _ in permutation if o == "issue"] != [0, 1] or [
            k for o, k, _ in permutation if o == "consume"
        ] != [0, 1]:
            continue
        seq = []
        count = 0
        for op, k, v in permutation:
            seq.append((op, k, v))
            if op == "issue":
                seq.extend(
                    (("commit", k, -1), ("wait_all", k + 1, -1), ("barrier", count, -1))
                )
            else:
                count += 1
        try:
            pipe.edges(tuple(seq), 2, pipe.Layout(8, 32, 7, 2))
        except ValueError:
            continue
        seen.add(permutation)
    assert len(seen) == 2
    assert pipe.propose(2, 2)["potential_overlap"] == 1
    assert pipe.propose(1, 2)["potential_overlap"] == 0
