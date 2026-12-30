"""Private cross-check of real Q5_K weights, Q8 blocks and rank ownership."""

import numpy as np

from ironmule._experience_store import sha

from . import dream_bridge_inputs as reference
from . import dream_route_collect as collect
from .dream_match import need


def unpack(block):
    # Decode along each 32-value group independently of vecdotq.cuh.
    need(block.dtype == np.uint8 and block.shape == (2048, 2, 176), "down structure")
    a, b, c = np.split(block[..., 4:16], 3, axis=-1)
    scales = np.concatenate([a & 63, (c & 15) | ((a >> 6) << 4)], axis=-1)
    mins = np.concatenate([b & 63, (c >> 4) | ((b >> 6) << 4)], axis=-1)
    low = block[..., 48:].reshape(2048, 2, 4, 32)
    nibbles = np.stack([low & 15, low >> 4], axis=-2).reshape(2048, 2, 8, 32)
    upper = np.unpackbits(block[..., None, 16:48], axis=-2, bitorder="little")
    codes = (nibbles | (upper << 4)).astype(np.int32)
    # Broadcast the two independent half scales of EACH quantized block.
    dm = block[..., :4].view("<f2").astype(np.float32)
    return (
        codes[None],
        scales[None].astype(np.int32),
        mins[None].astype(np.int32),
        (dm[..., 0, None, None], dm[..., 1, None, None]),
    )


def stages(output):
    need(len(output) == 198656, "output length")
    return (
        output[:4608],
        np.frombuffer(output, dtype="<f4", count=8192, offset=4608),
        output[37376:46592],
        np.frombuffer(output, dtype="<f4", count=32768, offset=46592).reshape(
            2, 8, 2048
        ),
        np.frombuffer(output, dtype="<f4", count=4096, offset=177664).reshape(2, 2048),
        output[194048:],
    )


def validate(frame, output, layer, table):
    need(len(frame) == 16512, "hand-off length")
    ids = np.frombuffer(frame, dtype="<i4", count=16).reshape(2, 8)
    weights = np.frombuffer(frame, dtype="<f4", count=16, offset=64).reshape(2, 8)
    values = np.frombuffer(frame, dtype="<f4", offset=128).reshape(2, 2048)
    need(ids.tolist() == layer["ids"], "physical ID reassignment")
    for key, u in (("attn_post_norm", values), ("weights_norm", weights)):
        need([sha(r.tobytes()) for r in u] == layer["stages"][key], "detached " + key)
    q0, fused, q1, down, merged, visits = stages(output)
    need(
        visits == b"".join(reference.visits(m, ids).tobytes() for m in range(4)),
        "visits",
    )
    need(reference.quantize(values)[0].tobytes() == q0, "input Q8")
    packed, codes, d = reference.quantize(fused)
    need(packed.tobytes() == q1, "output Q8")
    for t, i in np.ndindex(2, 8):
        start = 16 * (8 * t + i)
        w = unpack(table[ids[t, i]])
        y = reference.project(w, 0, codes[start : start + 16], d[start : start + 16])
        need(y.tobytes() == down[t, i].tobytes(), "Q5 reference mismatch")
    total = down[:, 0] * weights[:, 0, None]
    for i in range(1, 8):
        total += down[:, i] * weights[:, i, None]
    need(total.tobytes() == merged.tobytes(), "host merge")
    return {
        "input": sha(frame),
        "output": sha(output),
        "visits": sha(visits),
        "merged": sha(merged.tobytes()),
        "down": sha(down.tobytes()),
    }


def verify(folder, model, records):
    collect.data.validate(model)
    output = (folder / "outputs.bin").read_bytes()
    receipt = collect.json.loads((folder / "receipt.json").read_bytes())
    need(
        len(output) == 40 * 198656 and sha(output) == receipt["output"],
        "unbound transcription",
    )
    tables = [
        np.memmap(
            model, mode="r", dtype=np.uint8, offset=x[2], shape=(256, 2048, 2, 176)
        )
        for x in collect.host.OFFSETS
    ]
    observations = []
    inputs = []
    for (s, k, i), sample in zip(collect.keys("observe"), records, strict=True):
        raw = (folder / "observe" / f"{s}-{k}-{i}.bin").read_bytes()
        need(
            len(raw) == 4 * 16512 and sha(raw) == sample["frame"], "unbound host input"
        )
        inputs.append(raw)
        for il, row in enumerate(sample["layers"]):
            at = len(observations) * 198656
            observations.append(
                validate(
                    raw[il * 16512 : (il + 1) * 16512],
                    output[at : at + 198656],
                    row,
                    tables[il],
                )
            )
    need(
        len(observations) == 40 and sha(b"".join(inputs)) == receipt["input"],
        "lost route",
    )
    return observations
