"""Re-run the two short staggered controls on the frozen private handoff image.

These forced releases attest output identity and dispatch only. No timing from
this probe is returned or mixed into the ordinary strategy confirmation.
"""
from __future__ import annotations

import os
from collections import Counter

from ironmule._experience_store import DIGEST, encode, sha

from . import strategy_probe

VERSION = "cold-regroup-v1"
_CASES = ((2, 2), (7, 4))  # (initial jobs, original staggered prompt repeat)
_LENGTHS = (31, 55, 26, 30, 55, 31, 27, 30, 31, 55, 26, 35, 30, 55, 31, 55)
_FIELDS = ("checks", "initial", "early", "arrived", "joint")


def _require(ok):
    if not ok:
        raise ValueError("unverified cold handoff confirmation")


def _counts(engine):
    values = [getattr(engine, "moe_handoff_" + k) for k in _FIELDS]
    _require(all(type(v) is int and 0 <= v < 2**63 for v in values))
    return values


def suspend(engine):
    """Keep normal strategy comparisons on the original schedule."""
    from ironmule.ggml_engine import _handoff_trial

    _require(_handoff_trial() and engine._moe_handoff is True and engine._moe_burst is True
             and os.environ.get("IRONMULE_MOE_TRACE") == "1"
             and os.environ.get("IRONMULE_MOE_STAGGER") == "7"
             and _counts(engine) == [0] * len(_FIELDS) and not engine.moe_handoff_events)
    engine._moe_handoff = False


def _case(split):
    # Independent of the scheduler's slot selection and active sequence order.
    initial = sorted(_LENGTHS[:split])
    arrived = sorted(_LENGTHS[split:])
    early = [31] if split == 2 else [31, 31]
    rest = initial.copy()
    for length in early:
        rest.remove(length)
    rest = sorted(rest + arrived)
    event = {"initial": initial, "early": early, "arrived": arrived, "joint": 16, "slots": early + rest}
    pairs = Counter()
    for group in (early, rest):
        for length, count in Counter(group).items():
            pairs[length] += count // 2
    return event, sum(pairs.values()), sum(n * 2 * p for n, p in pairs.items())


def _verify(proof, confirmation):
    mixed = confirmation["mixed"]
    _require(encode(mixed["split"]) == b"[2,10]" and encode(mixed["stagger"]["split"]) == b"7"
             and mixed["greedy"] is True and len(mixed["split_digests"]) == 2
             and encode(mixed["stagger"]["pairs"]) == b"5")
    for value in (mixed["short_calls"][0], mixed["stagger"]["short_calls"]):
        _require(type(value) is int and 39 * 11 <= value <= 40 * 11)
    _require(type(proof) is dict and set(proof) == {"version", "confirmation_sha256", "panels"}
             and proof["version"] == VERSION and proof["confirmation_sha256"] == sha(encode(confirmation))
             and type(proof["panels"]) is list and len(proof["panels"]) == len(_CASES))
    for (split, _), panel in zip(_CASES, proof["panels"], strict=True):
        event, pairs, rows = _case(split)
        _require(type(panel) is dict and set(panel) == {
            "outputs", "compact", "fallback", "short_calls", "event", "counts", "rows", "pairs", "split"})
        answers = panel["outputs"]
        _require(type(answers) is list and len(answers) == 16)
        for item in answers:
            _require(type(item) is list and len(item) == 2)
            tokens, reason = item
            # A complete joint decode requires every stream to survive prefill.
            _require(type(tokens) is list and 2 <= len(tokens) <= 12
                     and all(type(token) is int and 0 <= token < 248320 for token in tokens)
                     and (reason == "eos" or reason == "length" and len(tokens) == 12))
        digest = mixed["split_digests"][0] if split == 2 else mixed["stagger"]["digest"]
        _require(sha(encode(answers)) == digest)
        launches = panel["short_calls"]
        _require(type(launches) is int and 39 * (16 - pairs) <= launches <= 40 * (16 - pairs))
        compact = sum(len(tokens) for tokens, _ in answers)
        counts = [1, split, len(event["early"]), 16 - split, 16]
        _require(encode([panel[k] for k in ("split", "event", "counts", "pairs", "rows", "compact", "fallback")])
                 == encode([split, event, counts, pairs, rows, compact, 0]))


def verify(proof, confirmation):
    """Recompute both ordered output hashes from archived synthetic token IDs."""
    try:
        _verify(proof, confirmation)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("incomplete cold handoff confirmation") from exc


def run(engine, job_class, tokenizer, short_counter, confirmation):
    """Execute only after the normal frozen image panel, before engine shutdown."""
    from ironmule import ggml_binary

    execution = confirmation["execution"]
    _require(engine._moe_handoff is False and engine._moe_burst is True and callable(short_counter)
             and os.environ.get("IRONMULE_MOE_HANDOFF") == VERSION
             and os.environ.get("IRONMULE_MOE_HEADER") == execution["header"]
             and DIGEST.fullmatch(execution["header"]) and ggml_binary.identity()["sha256"] == execution["native"]
             and _counts(engine) == [0] * len(_FIELDS) and not engine.moe_handoff_events)
    proof = {"version": VERSION, "confirmation_sha256": sha(encode(confirmation)), "panels": []}
    engine._moe_handoff = True
    try:
        for index, (split, repeat) in enumerate(_CASES, 1):
            prompts = strategy_probe._prompts(tokenizer, 16, True, repeat, modern=True)
            prompts = [prompts[i] for i in strategy_probe._INTERLEAVE]
            _require(tuple(map(len, prompts)) == _LENGTHS and len({tuple(p) for p in prompts}) == 16)
            before, start = _counts(engine), short_counter()
            compact, fallback = engine.compact_rows, engine.full_fallback_rows
            calls, rows = engine.prefill_batch_calls, engine.prefill_batch_rows
            _, _, answers, pairs, _, _ = strategy_probe._run(engine, job_class, prompts, modern=True, split=split)
            end = short_counter()
            _require(engine.moe_handoff_events and len(engine.moe_handoff_events) == index
                     and type(start) is int and type(end) is int and 0 <= start < end < 2**63
                     and engine.prefill_batch_calls - calls == pairs)
            proof["panels"].append({
                "split": split, "outputs": [[tokens, reason] for tokens, reason in answers], "pairs": pairs,
                "rows": engine.prefill_batch_rows - rows, "short_calls": end - start,
                "compact": engine.compact_rows - compact, "fallback": engine.full_fallback_rows - fallback,
                "counts": [b - a for a, b in zip(before, _counts(engine), strict=True)],
                "event": engine.moe_handoff_events[-1]})
        _require(ggml_binary.identity()["sha256"] == execution["native"])
        verify(proof, confirmation)
        return proof
    finally:
        engine._moe_handoff = False
