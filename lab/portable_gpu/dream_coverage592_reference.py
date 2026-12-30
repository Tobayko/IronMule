"""Token-order reference for Q4_K gate/up on complete captured graphs.

Keep this independent of paired scheduling, route-table ordering and
physical address simulation. Reuse the rounding contract of V484. The
split calculation is diagnostic. Only fused output can qualify a column.
"""

from collections import Counter

import numpy as np

from ironmule import expert_tiles
from ironmule._experience_store import encode, sha

from . import dream_pairs484_oracle as direct
from .dream_match import need

oracle = direct.old.oracle


def project(batch, read, *, progress=None):
    """Produce private float32 values ordered by graph, token, rank, bank, row."""
    need(type(batch) in (tuple, list) and 0 < len(batch) <= 64, "invalid graph count")
    source = []
    widths = []
    for ids, x in batch:
        n = expert_tiles.size(expert_tiles.from_ranks(ids))
        need(
            2 <= n <= 256
            and type(x) is np.ndarray
            and x.dtype == np.dtype("<f4")
            and x.shape == (n, 2048)
            and np.isfinite(x).all(),
            "input precision or shape",
        )
        source.append({"n": n, "ids": sha(ids), "activation": sha(x.tobytes())})
        widths.append(n)
    n = sum(widths)
    need(n <= 4096, "unbounded reference")
    experts = np.frombuffer(b"".join(ids for ids, _ in batch), dtype="u1")
    activation = np.concatenate([x for _, x in batch])
    quantized = oracle.quantize(activation)
    result = np.empty((8 * n, 1024), dtype="<f4")
    filled = np.zeros(8 * n, dtype="u1")
    seen = {}
    differences = Counter()
    for expert in range(256):
        slots = np.flatnonzero(experts == expert)
        if len(slots):
            planes = read(expert)
            need(
                len(planes) == 2
                and all(type(p) is bytes and len(p) == direct.SLAB for p in planes),
                "short expert",
            )
            seen[str(expert)] = [sha(p) for p in planes]
            weights = [oracle.decode(p, 4) for p in planes]
            for at in range(0, len(slots), 96):
                ids = slots[at : at + 96]
                need(not filled[ids].any(), "column collision")
                q = [v[ids // 8] for v in quantized]
                for bank, weight in enumerate(weights):
                    block = oracle.project(weight, q)
                    need(
                        block.shape == (len(ids), 512, 2)
                        and block.dtype == result.dtype
                        and np.isfinite(block).all(),
                        "wrong numerical answer",
                    )
                    differences[("gate", "up")[bank]] += oracle.changes(
                        block[..., 0], block[..., 1]
                    )
                    result[ids, bank * 512 : (bank + 1) * 512] = block[..., 1]
                filled[ids] = 1
        if progress and (expert + 1) % 16 == 0:
            progress(expert + 1, int(filled.sum()))
    need((filled == 1).all() and np.isfinite(result).all(), "missing result")
    columns = 0
    for i, record in enumerate(source):
        stop = columns + widths[i]
        record["packed"] = sha(quantized[2][columns:stop].tobytes())
        record["output"] = sha(result[8 * columns : 8 * stop].tobytes())
        columns = stop
    need(
        columns == n and len(experts) == n * 8 and result.size == n * 8 * 1024,
        "coverage mismatch",
    )
    return result, {
        "inputs": source,
        "operators": sha(encode(seen)),
        "banks": seen,
        "direct": sha(result.tobytes()),
        "experts": len(seen),
        "assignments": len(experts),
        "fused_words": result.size,
        "split_fused_different": dict(differences),
    }
