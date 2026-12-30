"""Independent check of both joint CPU streams against V88 and their bound Gate/Up operands."""

import json
from hashlib import sha256

from ironmule._experience_store import encode, sha

from . import dream_bank276_capture as capture
from . import dream_support201 as routes
from .dream_match import need

FRAME_SIZE = 8 * (110 + 52) * 3 * 8192


def read_archive(path):
    files = routes.originals(path)
    data, proof = routes.extract(files)
    return (
        data,
        proof,
        {
            key: {
                tuple(row["key"]): row["streams"]
                for row in json.loads(files[key + ".json"])
            }
            for key in ("reader", "stock")
        },
    )


def check(report, archives, frames=None):
    need(
        type(report) is dict
        and set(report) == {"records", "frames", "image"}
        and report["image"] == capture.t.data.EXCERPT,
        "wrong model",
    )
    need(
        type(report["frames"]) is str
        and len(report["frames"]) == 64
        and bytes.fromhex(report["frames"]).hex() == report["frames"],
        "invalid input digest",
    )
    if frames is not None:
        need(
            type(frames) is bytes
            and len(frames) == FRAME_SIZE
            and sha(frames) == report["frames"],
            "unbound activation file",
        )
    data, proof, index = archives
    need(
        len(index["reader"]) == 192 and len(index["stock"]) == 84,
        "missing primary evidence",
    )
    inputs = routes.unpack(data, proof)
    positions = []
    total = 0
    schedule = list(capture.jobs())
    need(
        len(report["records"]) == len(schedule) == len(set(schedule)) == 16,
        "wrong input panel",
    )
    for record, key in zip(report["records"], schedule, strict=True):
        mode, a, b, _, rep = key
        count = routes.SHAPES[mode][0]
        streams = sorted(
            (s["calls"][0] for s in index["reader"][key]), key=lambda item: item["slot"]
        )
        control = sorted(
            (s["calls"][0] for s in index["stock"][key]), key=lambda item: item["slot"]
        )
        need(
            [s["slot"] for s in control] == [0, 1] == [s["slot"] for s in streams],
            "wrong slot order",
        )
        need(
            [s["output"] for s in control] == [s["output"] for s in streams],
            "archive disagreement",
        )
        expected = {
            "case": list(key),
            "outputs": [s["output"] for s in control],
            "stages": [],
        }
        for layer in range(3):
            pair = [s["trace"]["layers"][layer] for s in streams]
            need(
                b"".join(bytes.fromhex(x["ids"]) for x in pair)
                == inputs[mode, a, b, rep][layer],
                "wrong experts",
            )
            expected["stages"].append(
                [{s: l["stage"][s] for s in capture.STAGES} for l in pair]
            )
            positions.append((mode, a, b, rep, layer, count, total))
            for row in pair:
                length = 8192 * (count // 2)
                if frames is not None:
                    need(
                        sha256(frames[total : total + length]).hexdigest()
                        == row["stage"]["attn_post_norm"],
                        "different CPU input",
                    )
                total += length
        need(encode(expected) == encode(record), "different tensors or outputs")
    need(total == FRAME_SIZE, "unconsumed bytes")
    return positions
