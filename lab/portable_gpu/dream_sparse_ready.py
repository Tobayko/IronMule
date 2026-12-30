"""V352. Initialize ggml's CPU tables before any Q5_K reference operation."""

import ctypes as C
import sys
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_sparse_worker as worker
from .dream_match import need

TABLE = "b636c5716ff84d972782faf02d0194cb8951526bea4cc487082feb47b1860ddf"
FIRST = "df3f92b22a3c30e541998b7bd61065f0dfd7f0f9d512f052fc3e1f2b6d081452"


def ready(lib):
    """Preserve the previous guard. Then enforce an independent known answer."""
    lib.ggml_cpu_init.argtypes = []
    lib.ggml_cpu_init.restype = None
    lib.ggml_cpu_init()
    table = (C.c_float * 65536).in_dll(lib, "ggml_table_f32_f16")
    need(sha(table) == TABLE and lib.im_sparse_synthetic(1) == 1, "cold reference")
    witness = worker.snapshot(lib, 0, 1, synthetic=True)
    x, y, out, ids = (C.c_void_p() for _ in range(4))
    # Synthetic position 0: both scales d are signed zero, dmin = -1,
    # first y.d = -1, all minima 63, all activations -128, second y.d = 0.
    need(
        lib.im_sparse_view(0, *[C.byref(p) for p in (x, y, out, ids)]) == 1
        and out.value
        and C.c_float.from_address(out.value).value == 256 * 128 * 63
        and witness["output"] == FIRST,
        "Q5_K known answer",
    )


def run(binary, stage, index):
    original = worker.guard

    def before_probes(lib):
        original(lib)
        ready(lib)

    with patch.object(worker, "guard", before_probes):
        return worker.run(binary, stage, index)


if __name__ == "__main__":
    print(encode(run(sys.argv[1], sys.argv[2], int(sys.argv[3]))).decode())
