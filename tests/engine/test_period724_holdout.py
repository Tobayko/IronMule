"""Change one input plane, rank, extent or byte of the held-out prediction."""

import json
from dataclasses import replace

import pytest

from lab.portable_gpu import dream_period724_holdout as forecast

study = forecast.panel
engine = forecast.audit.host
group = forecast.audit.group


def test_prediction_binds_worker_order_activations_and_whole_site_masks():
    raw = study.DATA.read_bytes()
    tables = forecast.catalogue(raw)
    assert (
        forecast.commitment(tables["reader"])
        == "907b37d457206e73bfd7f8c692778f57d89c5075725ed8bb05637f65f255be2d"
    )
    name, source = next(study.fixtures())
    assert name == "fold"
    original, truth = study.oracle.operand(source[0])
    cases = (replace(source[0], graph=0, layer=0),)
    answers = (truth,)
    before = group.batch([original])
    pos = len(cases[0].header())
    packed = engine.packing.independent(engine.FORM, original[pos : pos + engine.PAIR])
    after = (
        engine.MAGIC + before[4 : 8 + pos] + packed + before[8 + pos + engine.PAIR :]
    )
    prior = forecast.baseline.predict(
        tables["control"], 0, 0, name, cases, answers, before
    )
    assert forecast.bind_inputs(cases, prior, before, after) == study.sha(after)
    for offset in (0, 4, 8, 7 + pos, 8 + pos, 7 + pos + engine.PAIR, len(after) - 1):
        changed = bytearray(after)
        changed[offset] ^= 1
        with pytest.raises(ValueError):
            forecast.bind_inputs(cases, prior, before, bytes(changed))
    for payload in (after[:-1], after + b"0"):
        with pytest.raises(ValueError):
            forecast.bind_inputs(cases, prior, before, payload)
    inputs = tables["reader"], cases, answers, prior, after
    plan = forecast.forecast(*inputs)
    assert not plan["eligible"] and not plan["device"] and not plan["grant"]
    batch = json.loads(raw)["batches"][0]
    size = 8 * (
        forecast.audit.HEADER.size + forecast.audit.SITE.size * engine.reader.VIEW[name]
    )
    data = (
        study._counters(batch["reader"]["counters"], size * len(source))[:size] + truth
    )
    assert forecast.verify(*inputs, plan, data) == study.sha(data)
    for offset in (
        0,
        forecast.codes.START,
        forecast.audit.HEADER.size,
        size - 1,
        size,
        len(data) - 1,
    ):
        bad = bytearray(data)
        bad[offset] ^= 1
        with pytest.raises(ValueError):
            forecast.verify(*inputs, plan, bytes(bad))
        with pytest.raises(ValueError, match="prediction changed"):
            forecast.verify(
                *inputs, dict(plan, stdout=study.sha(bytes(bad))), bytes(bad)
            )
