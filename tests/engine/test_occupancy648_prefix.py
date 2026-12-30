"""An abort in a later case must neither hide wrong earlier data nor count as success."""

import pytest

from lab.portable_gpu import dream_occupancy648_prefix as check


def test_rejection_boundary_is_exact_and_no_numeric_control_can_use_it():
    for name, key, case, end, total in (
        ("foldbound2", "fold", 2, 228288, 472960),
        ("foldbound3", "fold", 3, 348576, 472960),
        ("singlebound6", "single", 2, 340672, 498720),
    ):
        control = bytes(i % 251 for i in range(total))
        prefix = control[:end]
        terminal = f"rejected wrong-width-route sample={case} cta=0 pc=53 t=-1 line=54\n".encode()
        raw = prefix + terminal

        def verify(data, issue="wrong-width-route", ref=control, label=name, path=key):
            return check.verify(label, path, issue, data, ref, check.WIDTHS[path])

        out = verify(raw)
        assert (
            out["before"] == case
            and out["length"] == end
            and out["observed"] == "wrong-width-route"
        )
        for other in (
            control,
            terminal,
            prefix,
            raw[:-1],
            raw + b"\n",
            prefix[:-1] + terminal,
            prefix + b"\x00" + terminal,
            b"\x01" + raw[1:],
            raw[:end] + terminal.replace(b"pc=53", b"pc=54"),
            raw[:end] + terminal.replace(b"cta=0", b"cta=1"),
        ):
            with pytest.raises(ValueError):
                verify(other)
        for kwargs in (
            {"issue": "identical"},
            {"issue": "different"},
            {"label": "clean" + key},
            {"ref": control[:-1]},
            {"path": "fold" if key == "single" else "single"},
        ):
            with pytest.raises(ValueError):
                verify(raw, **kwargs)
