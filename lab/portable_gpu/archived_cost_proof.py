"""Verify old source hashes after moving private balance checks into receipts.

Only four pinned journal pairs and the earlier EPYC transition are eligible. Splices are in memory
and are hashed as bytes. No reconstructed text is written, run or returned.
The originals remain necessary for any other edit. No launch or admission
path is defined here.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal

# Before and after hashes. The offsets below refer only to these exact bytes.
PAIRS = {
    "lab/portable_gpu/dream_trial321.py": (
        "d750dcffd4a1b9516e774733b5b99f45d7f19eaabb7240aba9c33ce89457dd96",
        "52f9c4e25cd714cddb8995ace19e7f813d9e85d43cbd1bce8d59c4ef8294ded7",
    ),
    "lab/portable_gpu/dream_packets570_evidence.py": (
        "44cf9722d32ceef79751b8af4f520f399ff713a64fede3c5d5fe32a809d429e2",
        "3c3db2999e458d0252035abc50b756b1847af680811b2d43778c64d82f14580b",
    ),
    "lab/portable_gpu/dream_frontier590_evidence.py": (
        "b894c678189970211829478f8b95b080f72670160d7d1997e904bead7a0f5c9f",
        "d1bd3eb5a620dec547e34402f6d7cf47d1c292a9952b8336d780307505cd2eff",
    ),
    "lab/portable_gpu/dream_offline_record.py": (
        "6b5dbefa7c0f4100b1fb15c9e998c12fba0d72843d4546b604f0bf6547ee9088",
        "add6166b53c73ab8cbf7f6a7a43c2a291e42fcc1e79128501c725bc555a12f75",
    ),
}
RECEIPTS = {
    "account_early.json": "0d3fac05d839ef2233b1cb6c5b76643ea4ad74e1a8dad7f14be361724626c8c5",
    "account327.json": "8ef61fa94ebbd8c4a36a96703aaf12e24d0e571f49b32715305350ac2c90d906",
    "account562.json": "0570483aadba90e09271231448fd545d96569e58168cbb32e993fe7eaf01fd5d",
}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def source_matches(root, name, expected, raw):
    """Require the original digest even for a known public successor."""
    path = root / name
    if path.resolve() != path:
        return False
    current = path.read_bytes()
    actual = _digest(current)
    if actual == expected:
        return True
    if name == "ironmule/ggml_engine.py":
        from . import epyc_parent

        if root != epyc_parent.ROOT or epyc_parent.REVISIONS[name][:2] != (
            actual,
            expected,
        ):
            return False
        return epyc_parent.scope({name: actual})[name] == expected
    if PAIRS.get(name) != (expected, actual):
        return False

    lines = current.splitlines(keepends=True)
    if name.endswith("/dream_offline_record.py"):
        lines[28] = (
            b"            sha((Path(__file__).parents[2] / name).read_bytes()) == digest\n"
        )
        del lines[10]
    else:
        trial = name.endswith("/dream_trial321.py")
        key = "account562.json"
        if trial:
            key = (
                "account_early.json"
                if "account_early.json" in raw
                else "account327.json"
            )
        receipt = raw.get(key)
        if type(receipt) is not bytes or _digest(receipt) != RECEIPTS[key]:
            return False
        data = json.loads(receipt)
        row = data if key == "account_early.json" else data["sweeps"][0]["account"]
        amount = row["balance_usd"]
        if trial:
            opening = Decimal(amount) + Decimal(row["balance_delta_usd"])
            lines[350:358] = [
                f'        and bill["balance_usd"] == "{amount}"\n'.encode("ascii"),
                b'        and Decimal(bill["balance_delta_usd"]) + Decimal(bill["balance_usd"])\n',
                f'        == Decimal("{opening}")\n'.encode("ascii"),
            ]
            del lines[342]
            del lines[340]
        else:
            start = 69 if name.endswith("/dream_packets570_evidence.py") else 67
            lines[start : start + 2] = [
                f'            and cost["balance_usd"] == "{amount}",\n'.encode("ascii")
            ]
    return _digest(b"".join(lines)) == expected
