"""Independent counterexamples to prefix, copy and overlap interpretation."""

from . import dream_pipeline448_study as study
from .dream_match import need

proof = study.proof
ops = proof.checks
storage = study.storage
si = study.si


def shift(target):
    origin, sep, off = target[:-1].partition("+")
    delta = (int(off, 16) if sep else 0) + 16
    return f"{origin}+{hex(delta)}]"


def attack(raw):
    inputs = proof.integrity(raw)
    result = {}
    verified = study.get(raw, "attest448")["images"]
    for k in proof.ARMS:
        p, body, _, _, info = proof.bundle(raw, *inputs, k)
        path = si.ir.gen.path(k)
        view = study.data.View(body, p, path)
        reads = [view.obligations(i, k)[3] for i in range(8)]
        good = storage.pressure(path, p, body, reads)
        need(good == verified[k]["bank_model"], "unverified bank map")
        table = {}
        for i in good["prefix_controls"]:
            value = body[i][2][3]
            need(value in ("0x90", "0x8f"), "unexpected mask boundary")
            q, src = ops.alter(
                p, body, info["registers"], i, 3, hex(int(value, 16) - 1)
            )
            ops.reject(
                table,
                f"one_short_{i}",
                lambda path=path, q=q, src=src, reads=reads: storage.pressure(
                    path, q, src, reads
                ),
            )
        for kind in ("Copy", "Fill"):
            i = p.entries.index(kind, p.begin)
            q, src = ops.alter(p, body, info["registers"], i, 0, shift(body[i][2][0]))
            ops.reject(
                table,
                kind,
                lambda path=path, q=q, src=src, reads=reads: storage.pressure(
                    path, q, src, reads
                ),
            )
        result[k] = table
    return {
        "operand_rejections": sum(len(t) for t in result.values()),
        "witnesses": result,
        "gpu": False,
    }
