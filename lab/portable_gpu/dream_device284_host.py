"""Private host preparation and independent numeric challenge. Never export frames."""

import hashlib
import os

import numpy as np

from . import dream_bank278 as probe
from . import dream_chain246 as weights
from . import dream_chain248 as oracle
from . import dream_device284 as d
from . import dream_device284_vectors as vectors
from . import dream_mma234 as reference

need = d.need


def histograms(archives, report, frames):
    out = []
    for tag, layer, ids, _, x in probe.maps(report, archives, frames):
        if tag[0] == "synthetic" or tag[-1] or layer:
            continue
        i = len(out)
        need(
            tag == ["mixed" if i < 4 else "equal", i % 4 // 2, i % 2, 0]
            and x.shape == (d.LENGTHS[i], 2048),
            "missing paired input",
        )
        counts, (tokens, _, _, _) = reference.mapping(ids)
        need(
            counts == [ids.count(e) for e in range(256)]
            and tokens == [list(ids[j : j + 8]) for j in range(0, len(ids), 8)]
            and vectors.ranks(i, counts) != ids,
            "actual ranks leaked",
        )
        out.append(counts)
    need(len(out) == 8, "incomplete CPU history")
    return out


def _check_weights(f, directory):
    spec = weights.layout(directory)
    a = weights.weights
    need(
        os.fstat(f.fileno()).st_size == a.SIZE
        and hashlib.file_digest(f, "sha256").hexdigest() == a.EXCERPT
        and os.pread(f.fileno(), len(spec), 10943439) == spec,
        "wrong excerpt",
    )
    up, gate, _ = weights.host.OFFSETS[0]
    info = {}
    for role, base in (("up", up), ("gate", gate)):
        need(base + a.OFFSET - a.BASE == d.OFFSETS[role], "unbound tensor")
        h = hashlib.sha256()
        pieces = []
        for j in range(0, d.BANK, d.SLAB):
            part = os.pread(f.fileno(), d.SLAB, base + j)
            need(len(part) == d.SLAB, "short weight")
            h.update(part)
            pieces.append(d.digest(part))
        info[role] = {"sha": h.hexdigest(), "pieces": pieces}
    return info


def _panel(i, hist, f):
    data, summary, ids, table, dst = vectors.panel(i, hist)
    counts, (_, canonical, scatter, _) = reference.mapping(ids)
    need(
        (table, dst) == (canonical, scatter) and (i >= 8 or counts == hist),
        "different routing",
    )
    raw = list(vectors.signed(i))
    words = np.frombuffer(b"".join(v for _, v in raw), "i1").reshape(-1, 32)
    scales = np.array([v for v, _ in raw], "<f4")
    x = (words.astype("<f4") * scales[:, None]).reshape(-1, 2048)
    q = oracle.quantize(x)
    need(
        q[2].transpose(1, 0, 2)[:, np.array(dst) // 8, :].tobytes() + bytes(8 * 144)
        == data[0],
        "different DS4 arithmetic",
    )
    answers = []
    slots = []
    different = 0
    up, gate, _ = weights.host.OFFSETS[0]
    for e, chosen in vectors.challenge(i, table, dst):
        direct = [j for j, v in enumerate(ids) if v == e]
        start = direct.index(chosen[0])
        need(
            start % 8 == 0 and direct[start : start + 8] == chosen,
            "wrong challenge destinations",
        )
        tokens = [slot // 8 for slot in chosen]
        y = oracle.quantize(x[tokens])
        projections = []
        for base in (gate, up):
            source = os.pread(f.fileno(), probe.BYTES, base + e * probe.BYTES)
            z = oracle.project(oracle.decode(source, 4), y)
            different += oracle.changes(z[..., 0], z[..., 1])
            projections.append(z[..., 1])
        answers.append(np.stack(projections, axis=-1).tobytes())
        slots.extend(chosen)
    result = b"".join(answers)
    need(
        len(result) == len(slots) * 512 * 8
        and different > 0
        and len(set(slots)) == len(slots),
        "insufficient numeric challenge",
    )
    return dict(
        **summary, slots=slots, challenge=d.digest(result), split_changes=different
    ), result


def prepare(model, directory, history):
    need(type(history) is list and len(history) == 8, "wrong panel")
    need(model.is_file() and not model.is_symlink(), "missing weights")
    fd = os.open(model, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        start = os.fstat(fd)
        weights_on_disk = _check_weights(f, directory)
        summaries = []
        answers = []
        for i in range(len(d.LENGTHS)):
            panel, raw = _panel(i, history[i] if i < 8 else None, f)
            summaries.append(panel)
            answers.append(raw)
        end = os.fstat(fd)
        need(
            start.st_mtime_ns == end.st_mtime_ns
            and start.st_ctime_ns == end.st_ctime_ns,
            "model changed",
        )
    need(
        len({p["challenge"] for p in summaries}) == len(summaries)
        and all(sum(p["widths"][j] for p in summaries) for j in range(8)),
        "repeated challenge or missing tails",
    )
    return {
        "weights": weights_on_disk,
        "panels": summaries,
        "histograms": history,
        "source": weights.weights.FULL,
        "policy": d.POLICY,
    }, answers
