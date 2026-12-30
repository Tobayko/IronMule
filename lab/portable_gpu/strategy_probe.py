"""Held-out direct GGML pair-prefill and compact-decode probe."""
from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

SCHEDULE = ((2, False), (4, False), (8, False), (16, False), (8, True))
_SPLITS = (2, 10)
_INTERLEAVE = (6, 11, 0, 3, 12, 7, 2, 4, 8, 13, 1, 10, 5, 14, 9, 15)


def _specimen(tokenizer, repeat, index):
    # Synthetic archival prose, disjoint from the benchmark's arithmetic and copy tasks.
    text = ' '.join(f'archive specimen {repeat:02d}-{index:02d}-{j:03d} observes mineral patterns '
                    f'and seasonal migration through valley sector {j % 17}.' for j in range(90))
    return tokenizer.encode(text, add_special_tokens=False)


def _prompts(tokenizer, width, mixed, repeat, *, modern=False, specimens=None):
    """Produce distinct deterministic held-out token sequences with matched pair lengths."""
    result = []
    for i in range(width):
        ids = _specimen(tokenizer, repeat, i) if specimens is None else specimens(repeat, i)
        size = ((26, 26, 27, 30, 30, 30, 31, 31, 31, 31, 35, 55, 55, 55, 55, 55)[i]
                if modern and mixed else (47, 91, 32, 32, 142, 142, 32, 32)[i] if mixed else 149)
        if len(ids) < size:
            raise ValueError('tokenizer produced too few held-out tokens')
        result.append(list(ids[:size]))
    return result


def _batches(tokenizer, modern):
    """Only reuse synthetic input IDs within this probe, outside the measurement clock."""
    from functools import lru_cache

    @lru_cache(maxsize=32)
    def specimens(repeat, index):
        # The longest measured prefix is 149 tokens. Keep no mutable job lists.
        return tuple(_specimen(tokenizer, repeat, index)[:149])

    schedule = ((2, False), (4, False), (8, False), (16, False), (16, True)) if modern else SCHEDULE
    for width, mixed in schedule:
        for repeat in range(2):
            yield _prompts(tokenizer, width, mixed, repeat, modern=modern, specimens=specimens)


def _stagger(engine, jobs, split, *, staggered=None, clock=time.monotonic_ns):
    """Release the suffix only on the next admission after real first-token dispatch."""
    from ironmule.wave_policy import PREFIXES

    if len(jobs) != 16 or type(split) is not int or split not in _SPLITS + PREFIXES:
        raise ValueError('invalid staggered probe')
    first, late = jobs[:split], jobs[split:]
    joined = False
    release = None

    def admit(room):
        nonlocal joined, release
        if joined or not any(job.first_ns for job in first):
            return []
        if room < len(late):
            raise RuntimeError('partial admission in staggered probe')
        joined = True
        if staggered is not None:
            release = clock()
        return late

    start = clock() if staggered is not None else None
    served = engine.run(first, admit=admit)
    if (not joined or len(served) != len(jobs) or any(a is not b for a, b in zip(served, jobs, strict=True))
            or min(j.first_ns for j in late) <= min(j.first_ns for j in first)):
        raise RuntimeError('incomplete staggered probe')
    if staggered is not None:
        # Keep request order. The late jobs' clocks start when they become
        # eligible, not at the beginning of the first batch.
        origins = [start] * split + [release] * len(late)
        if (min(j.first_ns for j in first) >= release or
                any(not origin < j.first_ns <= j.finished_ns for j, origin in zip(jobs, origins, strict=True))):
            raise RuntimeError("invalid staggered request clocks")
        staggered.append({
            "split": split, "release_ns": release - start,
            "elapsed_ns": max(j.finished_ns for j in jobs) - start,
            "first_ns": [j.first_ns - t for j, t in zip(jobs, origins, strict=True)],
            "finish_ns": [j.finished_ns - t for j, t in zip(jobs, origins, strict=True)],
        })


def _late_four(engine, jobs):
    """Make the fourth request visible only after both initial first tokens."""
    joined = False

    def admit(room):
        nonlocal joined
        if joined or not all(job.first_ns for job in jobs[:2]):
            return []
        if jobs[2].first_ns or room < 1:
            raise RuntimeError("missed four-way holdout admission")
        joined = True
        return jobs[3:]

    served = engine.run(jobs[:3], admit=admit)
    if (not joined or len(served) != 4 or any(a is not b for a, b in zip(served, jobs, strict=True))
            or min(j.first_ns for j in jobs[2:]) <= max(j.first_ns for j in jobs[:2])):
        raise RuntimeError("incomplete four-way holdout")


def _run(engine, job_class, prompts, *, clock=time.monotonic_ns, modern=False, arrivals=None, split=None):
    engine._clear()
    counts = {'pairs': 0, 'decode_ns': 0, 'steps': 0}
    group, decode = engine._group_prefill, engine._decode

    def counted_group(items):
        if len(items) != 2:
            short = getattr(engine, '_moe_short', 0)
            wide = modern and 3 <= len(items) <= short
            long = modern and len(items) == 3 and getattr(engine, '_moe_triple', False)
            odd = modern and len(items) == 3 and getattr(engine, '_moe_odd', False) is True
            if sum((wide, long, odd)) != 1:
                raise RuntimeError('unexpected grouped prefill')
            size = len(items[0][1].ids)
            if (not (43 <= size <= 64 if odd else 2 <= size <= 64 if wide else 128 <= size <= 170)
                    or any(keep or len(job.ids) != size or seq != items[0][0] + i
                           for i, (seq, job, keep) in enumerate(items))):
                raise RuntimeError('invalid grouped prefill shape')
        counts['pairs'] += int(len(items) == 2)
        return group(items)

    def timed_decode(rows):
        # All probe prompts have more than 16 rows. Decode has at most 16.
        timed = len(rows) <= len(prompts)
        start = clock() if timed else 0
        result = decode(rows)
        if timed:
            counts['decode_ns'] += clock() - start
            counts['steps'] += 1
        return result

    engine._group_prefill, engine._decode = counted_group, timed_decode
    before_compact, before_fallback = engine.compact_rows, engine.full_fallback_rows
    pairs = sum(len(a) == len(b) for a, b in zip(prompts[::2], prompts[1::2], strict=True))
    jobs = [job_class(ids, 12) for ids in prompts]
    try:
        start = clock()
        if split is None:
            engine.run(jobs)
        elif split == 3 and len(jobs) == 4 and getattr(engine, "_moe_late_pair", False):
            _late_four(engine, jobs)
        else:
            _stagger(engine, jobs, split)
        end = clock() if modern else None
    finally:
        engine._group_prefill, engine._decode = group, decode
    if (len(jobs) != len(prompts) or any(not j.tokens or j.reason not in ('eos', 'length')
            or j.reused != 0 or not start < j.first_ns <= j.finished_ns for j in jobs)
            or (not modern and counts['pairs'] != pairs) or counts['steps'] <= 0
            or (split is not None and (engine.compact_rows - before_compact != sum(len(j.tokens) for j in jobs)
                                      or any(j.finished_ns > end for j in jobs)))
            or engine.full_fallback_rows != before_fallback or engine.compact_rows <= before_compact):
        raise RuntimeError('incomplete or unqualified probe execution')
    prefill = statistics.median((j.first_ns - start) / 1e6 for j in jobs)
    decode_ms = counts['decode_ns'] / counts['steps'] / 1e6
    if not all(math.isfinite(x) and x > 0 for x in (prefill, decode_ms)):
        raise RuntimeError('invalid probe timing')
    result = (prefill, decode_ms, [(j.tokens, j.reason) for j in jobs], counts['pairs'])
    if modern:
        firsts = sorted((j.first_ns - start) / 1e6 for j in jobs)
        if arrivals is not None:
            arrivals.append(firsts)
        return (*result, firsts[math.ceil(.95 * len(firsts)) - 1], (end - start) / 1e6)
    return result


def _late_holdout(engine, job_class, tokenizer, counter):
    """A forced catch tests output and native use. It contributes no timing or HTTP votes."""
    from ironmule import ttft_policy

    prompts = _prompts(tokenizer, 4, False, 5, modern=True)
    if len({tuple(ids) for ids in prompts}) != 4 or not counter:
        raise ValueError("invalid four-way control")
    proof = {"pairs": [], "rows": [], "layout_calls": []}
    for label, split in (("full", None), ("delayed", 3)):
        checks, caught = engine.moe_late_pair_checks, engine.moe_late_pairs
        calls, rows, compact = engine.prefill_batch_calls, engine.prefill_batch_rows, engine.compact_rows
        start = counter()
        _, _, answers, pairs, _, _ = _run(engine, job_class, [list(ids) for ids in prompts], modern=True, split=split)
        used = engine.moe_late_pair_checks - checks, engine.moe_late_pairs - caught
        end = counter()
        if (used != ((1, 1) if split else (0, 0)) or len(answers) != 4
                or type(start) is not int or type(end) is not int or not 0 <= start < end < 2**63
                or engine.compact_rows - compact != sum(len(ids) for ids, _ in answers)
                or engine.prefill_batch_calls - calls != pairs):
            raise ValueError("inactive four-way holdout")
        proof[label] = hashlib.sha256(json.dumps(answers, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        proof["pairs"].append(pairs)
        proof["rows"].append(engine.prefill_batch_rows - rows)
        proof["layout_calls"].append(end - start)
    proof.update(checks=used[0], caught=used[1])
    ttft_policy.check_late_pair({"late_pair": proof}, required=True)
    return proof


def _mixed_panel(engine, job_class, tokenizer, greedy, before, *, split_hashes=False, short_counter=None, stagger=None):
    """Keep the original counters independent of these two additional held-out waves."""
    triples = engine.moe_short_triples - before[0]
    quads = engine.moe_short_quads - before[1]
    outputs, firsts, elapsed = [], [], []
    leads, short_calls, moves, deferrals = [], [], [], []
    cohort = getattr(engine, "_moe_cohort", 0)
    join = getattr(engine, "_moe_join", False)
    odd = getattr(engine, "_moe_odd", False)
    joined, odd_triples = [], []
    if odd and (not stagger or not split_hashes or short_counter is None):
        raise ValueError("unbound odd triple panel")
    if cohort and cohort != stagger:
        raise ValueError("cohort differs from bound arrival split")
    for repeat, split in enumerate(_SPLITS, 2):
        before_join = engine.moe_join_steps if join else 0
        before_odd = engine.moe_short_triples if odd else 0
        prompts = _prompts(tokenizer, 16, True, repeat, modern=True)
        before_moves = getattr(engine, 'moe_bin_moves', 0)
        deferred = getattr(engine, "moe_cohort_deferrals", 0)
        before_lead = getattr(engine, 'moe_leads', 0)
        start = short_counter() if short_counter else None
        result = _run(engine, job_class, [prompts[i] for i in _INTERLEAVE],
                      modern=True, arrivals=firsts, split=split)
        if getattr(engine, '_moe_bins', False):
            moves.append(engine.moe_bin_moves - before_moves)
        if cohort:
            deferrals.append(engine.moe_cohort_deferrals - deferred)
        if join:
            joined.append(engine.moe_join_steps - before_join)
        if odd:
            odd_triples.append(engine.moe_short_triples - before_odd)
        if short_counter:
            short_calls.append(short_counter() - start)
        if getattr(engine, '_moe_lead', False):
            leads.append(engine.moe_leads - before_lead)
        outputs.append(result[2])
        elapsed.append(result[5])
    digest = hashlib.sha256(json.dumps(outputs, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    extra = {"short_calls": short_calls} if short_counter else {}
    if moves:
        extra["bin_moves"] = moves
    if stagger is not None:
        # Keep the original digests, timings and dispatch counters byte-compatible.
        # Release only on the next admission after a real first-token dispatch.
        tokens = _prompts(tokenizer, 16, True, 4, modern=True)
        arrivals = []
        start = short_counter() if short_counter else None
        before_moves = getattr(engine, "moe_bin_moves", 0)
        deferred = getattr(engine, "moe_cohort_deferrals", 0)
        before_join = engine.moe_join_steps if join else 0
        before_odd = engine.moe_short_triples if odd else 0
        trial = _run(engine, job_class, [tokens[i] for i in _INTERLEAVE],
                     modern=True, arrivals=arrivals, split=stagger)
        raw = json.dumps(trial[2], separators=(',', ':'), allow_nan=False).encode()
        third = {'split': stagger, 'first_ms': arrivals[0], 'elapsed': trial[5], 'pairs': trial[3],
                 'short_calls': short_counter() - start if short_counter else 0,
                 'digest': hashlib.sha256(raw).hexdigest()}
        if cohort:
            extra["deferrals"] = deferrals
            third["deferred"] = engine.moe_cohort_deferrals - deferred
        if moves:
            third["moves"] = engine.moe_bin_moves - before_moves
        if join:
            extra["join_steps"] = joined
            third["joined"] = engine.moe_join_steps - before_join
        if odd:
            extra["odd_triples"] = odd_triples
            third["odd_triples"] = engine.moe_short_triples - before_odd
        extra["stagger"] = third
    if split_hashes:
        extra['split_digests'] = [hashlib.sha256(json.dumps(out, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
                                  for out in outputs]
    return {**extra, **({'leads': leads} if leads else {}), 'greedy': greedy, 'triples': triples, 'quads': quads, 'digest': digest,
                'first_ms': firsts, 'elapsed': elapsed, 'split': list(_SPLITS)}


def _column_map(env, short_layout):
    """Require the screen flags to describe exactly the nominated per-column kernel."""
    from ironmule import layout_codegen, layout_policy, moe_codegen

    raw = env.get("IRONMULE_MOE_STRIPE_MAP")
    flags = {k: v for k, v in env.items() if k.startswith("IRONMULE_MOE_STRIPE_")
             and k != "IRONMULE_MOE_STRIPE_MAP"}
    if raw is None:
        if flags or env.get("IRONMULE_MOE_STRIPE") == "16":
            raise ValueError("unassigned column dispatch")
        return None
    mapping = json.loads(raw)
    dual = False
    if short_layout is not None:
        bits = layout_policy.short_bits(short_layout)
        dual = all(type(bit) is int for bit in bits) and any(
            short == bits and digest == short_layout["sha256"]
            for (_, short), digest in layout_codegen.DUAL_DIGESTS.items())
    moe_codegen.validate_map(mapping, dual=dual)
    expected = {f"IRONMULE_MOE_STRIPE_{width}": str(n)
                for width, n in zip(moe_codegen.COLUMNS, mapping, strict=True)}
    if (flags != expected or env.get("IRONMULE_MOE_STRIPE") != "0"
            or env.get("IRONMULE_MOE_ROWS") != "2" or env.get("IRONMULE_MOE_TRACE") != "1"):
        raise ValueError("conflicting column dispatch")
    return mapping


def probe(model):
    # Set before importing the engine, whose module-level configuration is fixed at import.
    os.environ['IRONMULE_GGML_REDUCTION_TRIAL'] = '1'
    os.environ['IRONMULE_GGML_PREFILL_BATCH'] = '1'
    os.environ['IRONMULE_ARGMAX'] = '1'
    os.environ['IRONMULE_GGML_PACK'] = '0'
    from ironmule import mixed_policy
    from ironmule.ggml_engine import GgmlEngine, Job
    from ironmule.gguf_tokenizer import GgufTokenizer

    tokenizer = GgufTokenizer(model)
    engine = GgmlEngine(str(model), seqs=16, seq_ctx=1024, threads=6, speculate=False,
                        flash_attn=True, kv_unified=False, kv_f32=False)
    try:
        if (not engine.recurrent or not engine.gpu_layers or engine.prefix_reuse
                or engine._argmax_only is None or not engine.prefill_batch
                or engine.settings.get('kv_unified') or not engine.settings.get('flash_attn')):
            raise RuntimeError('required recurrent GPU compact pair configuration unavailable')
        if "IRONMULE_LIVE_PREFLIGHT" in os.environ:
            # One disposable engine. Never include these prompts in any timing sample.
            from . import profile_live_probe

            return profile_live_probe.isolated(engine, tokenizer)
        handoff = "IRONMULE_MOE_HANDOFF" in os.environ
        if handoff:
            from . import handoff_probe

            handoff_probe.suspend(engine)
        modern = 'IRONMULE_MOE_TRIPLE' in os.environ
        trace = os.environ.get("IRONMULE_MOE_TRACE") == "1"
        panel = os.environ.get('IRONMULE_MOE_MIXED')
        short = os.environ.get('IRONMULE_MOE_SHORT')
        triple = os.environ.get('IRONMULE_MOE_TRIPLE')
        lead = os.environ.get('IRONMULE_MOE_LEAD')
        mode = os.environ.get('IRONMULE_MOE_LEAD_PROTOCOL')
        split_protocol = mode in (mixed_policy.DEEP, mixed_policy.SPLIT)
        if mode is not None and ((mode != mixed_policy.LEAD and not split_protocol) or panel != mixed_policy.VERSION):
            raise ValueError('invalid lead protocol')
        short_counter = None
        short_spec = os.environ.get("IRONMULE_MOE_SHORT_BITS")
        if short_spec is not None and (not split_protocol or not trace or "IRONMULE_MOE_HEADER" not in os.environ):
            raise ValueError("unbound short MMQ probe")
        allowed = {mixed_policy.DEEP: ('1', '2'), mixed_policy.SPLIT: ('1', '2', '3')}.get(mode, ('1',))
        if lead is not None and (lead not in allowed or short is not None or triple != '0'
                                 or panel != mixed_policy.VERSION or 'IRONMULE_MOE_HEADER' not in os.environ
                                 or lead == '3' and short_spec is None):
            raise ValueError('invalid lead probe')
        if getattr(engine, '_moe_lead', 0) != int(lead or 0):
            raise ValueError('lead probe dispatch mismatch')
        header = os.environ.get('IRONMULE_MOE_HEADER')
        short_layout = {'sha256': header, 'short_bits': json.loads(short_spec)} if short_spec is not None else None
        if lead == '3':
            from ironmule import layout_codegen, layout_policy

            bits = layout_policy.short_bits(short_layout)
            if (any(type(bit) is not int for bit in bits) or bits not in layout_codegen.SHORT_GRAMMAR
                    or not any(short_bits == bits and digest == header
                               for pins in (layout_codegen.SHORT_DIGESTS, layout_codegen.DUAL_DIGESTS)
                               for (_, short_bits), digest in pins.items())):
                raise ValueError('unbound shallow lead layout')
        if panel is not None:
            if (panel not in (mixed_policy.LEGACY, mixed_policy.VERSION) or not trace
                    or triple not in ('0', '1') or engine._moe_triple is not (triple == '1')):
                raise ValueError('invalid mixed probe configuration')
            if triple == '1' and (panel != mixed_policy.VERSION or short is not None
                                  or 'IRONMULE_MOE_HEADER' in os.environ
                                  or any(k.startswith('IRONMULE_MOE_STRIPE_') for k in os.environ)):
                raise ValueError('invalid mixed probe long-triple control')
            if short is None and engine._moe_short:
                raise ValueError('unassigned short prefill cap')
        if short is not None and (not panel or short not in ('3', '4') or engine._moe_short != int(short)):
            raise ValueError('invalid short prefill cap')
        if modern and triple not in ('0', '1'):
            raise ValueError('invalid triple flag')
        mapping = _column_map(os.environ, short_layout)
        stagger = os.environ.get("IRONMULE_MOE_STAGGER")
        if stagger is not None:
            from ironmule.wave_policy import PREFIXES

            if (stagger not in {str(n) for n in PREFIXES} or not trace or mode != mixed_policy.SPLIT
                    or panel != mixed_policy.VERSION or short or lead or triple != "0"
                    or bool(header) != bool(mapping)):
                raise ValueError("invalid observed split probe")
            stagger = int(stagger)
        join = os.environ.get("IRONMULE_MOE_JOIN")
        if ((join is not None and (join != "1" or not stagger or not mapping))
                or getattr(engine, "_moe_join", False) is not (join == "1")):
            raise ValueError("first decode probe dispatch mismatch")
        odd = os.environ.get("IRONMULE_MOE_ODD")
        if ((odd is not None and (odd != "1" or not stagger or not mapping or not short_layout or join is not None))
                or getattr(engine, "_moe_odd", False) is not (odd == "1")):
            raise ValueError("odd triple probe dispatch mismatch")
        from ironmule import wave_policy

        late = os.environ.get("IRONMULE_MOE_LATE_PAIR")
        if ((late is not None and (late != wave_policy.LATE_PAIR or stagger != 7 or not mapping
                                   or not short_layout or join is not None or odd is not None))
                or getattr(engine, "_moe_late_pair", False) is not (late is not None)):
            raise ValueError("late pair probe dispatch mismatch")
        if odd or late:
            from ironmule import layout_codegen, layout_policy

            bits = layout_policy.short_bits(short_layout)
            if (any(type(bit) is not int for bit in bits) or not any(
                    short_bits == bits and digest == header
                    for (_, short_bits), digest in layout_codegen.DUAL_DIGESTS.items())):
                raise ValueError("unbound odd triple layout" if odd else "unbound late pair layout")
        if triple == '1':
            from ironmule.numeric_choice import _text_ids
            if not engine.check_prefill_batch(_text_ids(tokenizer))['matches']:
                raise ValueError('triple prefill failed greedy qualification')
        greedy = True
        if short or odd:
            from ironmule.numeric_choice import _text_ids
            # A failed comparison disqualifies this exact strategy in the selector.
            gate = engine.check_prefill_batch(_text_ids(tokenizer), **({"report": True} if odd else {}))
            greedy = gate['matches'] is True
        _run(engine, Job, _prompts(tokenizer, 2, False, -1, modern=modern), modern=modern)
        if trace:
            from ironmule.ggml_binary import identity
            from ironmule_product.ggml_bridge import _layout_counter, _stripe_counter

            counter = _layout_counter(engine, {"layout": {"sha256": header}} if header else None)
            if short_layout is not None:
                from ironmule_product.ggml_bridge import _short_counter

                short_counter = _short_counter(engine, {"layout": short_layout})
                short_previous, short_calls = short_counter(), []
            previous = counter() if counter else None
            calls = [] if counter else None
            stripes = _stripe_counter(engine, mapping)
            stripe_before, stripe_calls = (stripes(), []) if stripes else (None, None)
            native = identity()["sha256"]
        compact, fallback = engine.compact_rows, engine.full_fallback_rows
        triples_before, bursts_before = engine.moe_triples, engine.moe_bursts
        if panel:
            short_before = engine.moe_short_triples, engine.moe_short_quads
        prefill, decode, outputs, pairs, p95, elapsed = [], [], [], 0, [], []
        arrivals = []
        for prompts in _batches(tokenizer, modern):
            result = _run(engine, Job, prompts, modern=modern, arrivals=arrivals)
            if trace and counter:
                # Read back only after _run has stopped its clocks.
                current = counter()
                calls.append(current - previous)
                previous = current
            if short_counter:
                current = short_counter()
                short_calls.append(current - short_previous)
                short_previous = current
            if trace and stripes:
                stripe_after = stripes()
                stripe_calls.append([b - a for a, b in zip(stripe_before, stripe_after, strict=True)])
                stripe_before = stripe_after
            p, d, out, n = result[:4]
            if modern:
                p95.append(result[4])
                elapsed.append(result[5])
            prefill.append(p)
            decode.append(d)
            outputs.append(out)
            pairs += n
        compact = engine.compact_rows - compact
        fallback = engine.full_fallback_rows - fallback
        if (pairs <= 0 or compact <= 0 or fallback != 0
                or (modern and os.environ['IRONMULE_MOE_TRIPLE'] == '1'
                    and engine.moe_triples <= triples_before)):
            raise RuntimeError('missing compact pair dispatch')
        digest = hashlib.sha256(json.dumps(outputs, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        result = {'digest': digest, 'prefill': prefill, 'decode': decode, 'pairs': pairs,
                  'fallback': fallback, 'compact': compact}
        if modern:
            result.update(p95=p95, elapsed=elapsed, first_ms=arrivals, triples=engine.moe_triples - triples_before,
                          bursts=engine.moe_bursts - bursts_before)
        if panel:
            result['mixed'] = _mixed_panel(engine, Job, tokenizer, greedy, short_before, split_hashes=split_protocol,
                                           short_counter=short_counter, stagger=stagger)
            if odd:
                result["mixed"]["diagnosis"] = gate["diagnosis"]
            if lead == '3' and result['mixed'].get('leads') != [1, 0]:
                raise ValueError('missing shallow lead dispatch in staggered probe')
            if late:
                result["late_pair"] = _late_holdout(engine, Job, tokenizer, counter)
        if "IRONMULE_J8_PROBE" in os.environ:
            from . import profile_trial

            if "IRONMULE_PROFILE_PAIR" in os.environ:
                result["staggered"] = []
                timing = {}
                if "IRONMULE_PROFILE_SHORT" in os.environ:
                    result["short_wave"] = []
                    timing["short_wave"] = result["short_wave"]
                if ("IRONMULE_PROFILE_PREFIX" in os.environ
                        and os.environ["IRONMULE_J8_PROBE"].startswith("candidate/")):
                    result["prefix_dispatch"] = {}
                    timing["prefix_dispatch"] = result["prefix_dispatch"]
                result["digest"] = profile_trial.challenge(engine, tokenizer, digest,
                                                           staggered=result["staggered"], **timing)
            else:
                result["digest"] = profile_trial.challenge(engine, tokenizer, digest)
        if trace:
            if identity()["sha256"] != native:
                raise ValueError("probe native libraries changed")
            result["execution"] = {"native": native, "header": header, "calls": calls}
            if short_counter:
                result["execution"]["short_calls"] = short_calls
            if stripes:
                result["execution"]["stripe_calls"] = stripe_calls
        if panel:
            mixed_policy.check(result, "odd" if odd else int(short) if short else 2, version=panel)
        if handoff:
            receipt = handoff_probe.run(engine, Job, tokenizer, short_counter, result)
            if identity()["sha256"] != native:
                raise ValueError("changed handoff libraries")
            return {"sample": result, "handoff": receipt}
        return result
    finally:
        engine.close()
        tokenizer.close()


def main():
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_absolute():
        raise ValueError('expected one absolute GGUF model path')
    print(json.dumps(probe(Path(sys.argv[1])), allow_nan=False, separators=(',', ':')))


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        print(f'strategy probe failed: {type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
