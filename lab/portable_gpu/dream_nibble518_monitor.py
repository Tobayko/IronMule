"""Injective monitor labels. Preserve original evidence names and raw receipts."""

from . import dream_nibble517_image as image
from .dream_match import need


def name(key):
    need(
        type(key) is str
        and len(key) == 5
        and key[0] in "xy"
        and key[1] == "_"
        and key[2] in "sp"
        and key[3] in "wg"
        and key[4] in "0123456789abcdef",
        "foreign key",
    )
    return "sass517" + key[0] + key[2:]


def instructions(a, stream, meta, worker, pin, source):
    tag = name(source["unit"])
    need(worker["tag"] == tag and tag.isalnum(), "different process")
    return image.instructions(
        a, stream, meta, worker, pin, source | {"unit": tag.removeprefix("sass517")}
    )
