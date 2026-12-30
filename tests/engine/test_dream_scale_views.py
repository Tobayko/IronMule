"""Prove dispatch coverage and reject compiler operand and slot substitution."""

import json

import pytest

from ironmule._experience_store import sha


def test_decode_both_views_and_disallow_unbound_register_selection():
    from lab.portable_gpu import dream_scale_feedback as before
    from lab.portable_gpu import dream_scale_host as host
    from lab.portable_gpu import dream_scale_phase_report as after
    from lab.portable_gpu import dream_scale_views as views

    def panel(source, key):
        data = source.DATA.read_bytes()
        assert sha(data) == source.PIN
        return [tuple(r) for r in json.loads(data)["panels"][key]["words"]]

    old, new = panel(before, "0"), panel(after, "2")
    paths = views.routes(old, new)
    assert sorted({i for page in paths.values() for i in page if i >= 0}) == list(
        range(2752)
    )
    pages = {k: views._decode(new, k, v) for k, v in paths.items()}
    for k, page in pages.items():
        assert sha(page.program.code) == host.PAGES[k]
        assert min(views.WAIT[k]) == min(views.ir.TIMING[k])
        for site, _, _, byte in views.SITES[k]:
            index = page.physical[site]
            g, op, args = new[index]
            assert int(args[2], 16) == 0x4440 + byte
            for field, value in enumerate(("R0", "R1", hex(0x4443 - byte), "R2")):
                terms = list(args)
                terms[field] = value
                damaged = new.copy()
                damaged[index] = (g, op, terms)
                with pytest.raises(ValueError, match="unverified byte selector"):
                    views._decode(damaged, k, paths[k])
    with pytest.raises(ValueError):
        views.routes(old, new[:-1])
    with pytest.raises(ValueError):
        host.sources({}, pages)
