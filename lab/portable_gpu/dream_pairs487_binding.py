"""Bind a textual nvdisasm listing to the isolated process and the actual bytes.

A digest reconstructed from the printed instruction words cannot authenticate
the adjacent operand text. Require the externally pinned stdout receipt too.
"""

from . import dream_pairs487_image as audit
from .dream_match import need

sha, encode = audit.sha, audit.encode


def inspect(stream, meta, body, receipt, pin):
    """Use a separate trust anchor, never a self-asserted hash in the listing."""
    need(
        type(stream) is bytes
        and type(body) is bytes
        and type(meta) is dict
        and type(receipt) is dict
        and type(pin) is str
        and len(pin) == 64
        and sha(encode(receipt)) == pin,
        "untrusted disassembly receipt",
    )
    need(
        set(receipt)
        == {
            "argv",
            "elapsed_ns",
            "tag",
            "status",
            "children",
            "stdout",
            "stderr",
            "monitor",
        }
        and type(receipt["status"]) is int
        and receipt["status"] == 0
        and type(receipt["elapsed_ns"]) is int
        and receipt["elapsed_ns"] > 0
        and receipt["children"] == []
        and receipt["stderr"] == sha(b"")
        and receipt["tag"] == "sass482c487" + meta["unit"]
        and sha(stream) == receipt["stdout"],
        "different diagnostic output",
    )
    need(len(body) == meta["bytes"] and sha(body) == meta["code"], "changed executable")
    return audit.instructions(stream, meta)


def duplicate(stream, meta, body, source, prior):
    """A duplicate needs an already fully inspected, byte-identical source."""
    need(
        type(source) is dict
        and source["unit"] != meta["unit"]
        and source["bytes"] == meta["bytes"] == len(body)
        and source["code"] == meta["code"] == sha(body),
        "different code",
    )
    decoded = audit.instructions(stream, meta)
    need(type(prior) is list and prior == decoded, "different instruction decode")
    return decoded
