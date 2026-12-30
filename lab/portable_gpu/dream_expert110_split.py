"""Profile the first six full-width and final two pruned expert operations."""

import sys

from ironmule._experience_store import encode

from . import dream_expert110_profile as build
from . import dream_expert110_worker as worker

CASES = ((11037, 2, 55), (11041, 2, 49), (11043, 2, 61))


def guard():
    # The last block consumes only the two output positions, per the original
    # GGML operator census. Reject any other extent or ordering.
    return build.native.inject(
        build.GUARD,
        "ne12==im110_rows",
        "ne12==(im110_workers[ith].count<6 ? im110_rows : 2)",
    )


def inject(raw):
    return build.native.inject(
        build.inject(raw).decode(), build.GUARD, guard()
    ).encode()


if __name__ == "__main__":
    stage = sys.argv[2]
    print(
        encode(
            worker.run(sys.argv[1], stage, CASES, {"stock": (0,), "trace": (1,)}[stage])
        ).decode()
    )
