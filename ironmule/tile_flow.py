"""Lower a verified uniform Q4_K timeline to ordered copy and operand requests.

All addresses are in words. Only descriptors of one nonempty CTA are
represented. The oracle reconstructs required values from lane demand
and the tensor ABI, without a CUDA runtime or counters. The SM86 machine
code still needs an independent verification after compilation.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import tile_pipeline as plan
from ._experience_store import encode, sha

STATES = ("direct", "reserve", "rotate", "ahead", "merged")
DEPTH = plan.DEPTH


def _check(test, msg):
    if not test:
        raise ValueError(msg)


@dataclass(frozen=True)
class Path:
    local: plan.Layout
    state: str

    def __post_init__(self):
        _check(
            type(self.state) is str
            and self.state in STATES
            and type(self.local) is plan.Layout,
            "unsupported path",
        )
        _check(
            self.local.slots == (1 if self.state in STATES[:2] else 2),
            "unexpected slots",
        )
        _check(
            (self.local.pitch, self.local.mask) in ((32, 7), (36, 0)),
            "unverified address reduction",
        )
        _check(self.allocation <= plan.DEFAULT_BYTES, "unavailable shared memory")

    @property
    def allocation(self):
        layout = self.local
        return layout.dynamic + int(self.state == "reserve") * 4 * layout.span

    @property
    def prefetched(self):
        return self.state in ("ahead", "merged")

    @property
    def final_fence(self):
        return self.state != "merged"

    def schedule(self):
        steps = []

        def issue(k):
            steps.extend([("issue", k, k % self.local.slots), ("commit", k, -1)])

        if self.prefetched:
            issue(0)
        for k in range(DEPTH):
            if not self.prefetched:
                issue(k)
            steps.extend([("wait_all", k + 1, -1), ("barrier", k, -1)])
            if self.prefetched and k + 1 < DEPTH:
                issue(k + 1)
            steps.append(("consume", k, k % self.local.slots))
            if self.final_fence:
                steps.append(("barrier", k + 1, -1))
        return tuple(steps)

    def verify(self):
        code = self.schedule()
        a = plan.check(code, DEPTH, self.local.slots)
        b = plan.edges(code, DEPTH, self.local)
        if self.state == "merged":
            _check(
                a["steps"] == plan.propose(DEPTH, 2)["steps"],
                "missing synthesized schedule",
            )
        _check(
            a["potential_overlap"] == int(self.prefetched) * (DEPTH - 1)
            and a["barriers"] == DEPTH * (1 + int(self.final_fence))
            and a["waits"] == DEPTH
            and b["operations"]["commit"] == DEPTH,
            "unexpected action",
        )
        return {
            "allocation_bytes": self.allocation,
            "used_bytes": self.local.dynamic,
            "state": self.state,
            "timeline": a,
            "witness": b,
            "actual_overlap_ns": None,
            "device_execution": False,
        }


def paths(width):
    controls = plan.plan(width)
    for case in ("linear_control", "layout"):
        for state in STATES:
            slots = 1 if state in STATES[:2] else 2
            choice = controls["choices"][slots - 1][case]
            yield Path(
                plan.Layout(width, choice["pitch"], choice["mask"], slots), state
            )


def _width(width, live):
    _check(
        type(width) is type(live) is int and width in (8, 16) and 1 <= live <= width,
        "invalid live columns",
    )


def right_copies(width, live):
    """Emit (stripe, lane, offset, plane, source within the plane, valid).

    Per-stripe threads 144..255 have no right transfer but still enter
    every commit, wait and barrier. An ignored source always points at
    the first live column, even in a fully inactive stripe.
    """
    _width(width, live)
    for stripe in range(width // 8):
        for lane in range(144):
            part, chunk = divmod(lane, 72)
            vec = chunk + 72 * stripe
            active = vec < 9 * live
            yield (
                stripe,
                lane,
                part * 36 * width + 4 * vec,
                part,
                4 * vec if active else 0,
                active,
            )


def right_operands(width):
    _width(width, 1)
    for stripe in range(width // 8):
        for pair in range(4):
            for lane in range(32):
                element = ((lane & 24) >> 3) | ((lane & 7) << 2)
                offset = 36 * (width * (pair // 2) + 8 * stripe + element // 4)
                yield (
                    "B",
                    stripe,
                    pair,
                    lane,
                    offset + 4 + 16 * (pair % 2) + 4 * (element % 4),
                )
        for group in range(8):
            for lane in range(32):
                for odd in range(2):
                    col = 8 * stripe + (lane % 4) * 2 + odd
                    offset = 36 * ((group // 4) * width + col) + group % 4
                    yield "scale" + str(odd), stripe, group, lane, offset


def bind_right(width, live, copies, loads):
    """Independent value and issuing-lane oracle, per warp for loads."""
    _width(width, live)
    table = {}
    issuers = set()
    for stripe, lane, dest, plane, src, ok in copies:
        _check(
            all(type(z) is int for z in (stripe, lane, dest, plane, src))
            and type(ok) is bool
            and 0 <= stripe < width // 8
            and 0 <= lane < 144
            and (stripe, lane) not in issuers,
            "unexpected issuer",
        )
        issuers.add((stripe, lane))
        side, index = divmod(lane, 72)
        column = 8 * stripe + index // 9
        local = column * 36 + (index % 9) * 4
        _check(
            plane == side
            and ok == (column < live)
            and src == (local if ok else 0)
            and 0 <= src <= 36 * live - 4
            and src % 4 == 0,
            "incorrect source or fill",
        )
        _check(
            dest == side * width * 36 + local
            and dest % 4 == 0
            and 0 <= dest <= 72 * width - 4,
            "wrong panel",
        )
        for z in range(4):
            _check(dest + z not in table, "overwriting activation")
            table[dest + z] = (side, column, 4 * (index % 9) + z, ok)
    _check(len(issuers) == 18 * width and len(table) == 72 * width, "missing copy")
    visited = set()
    covered = set()
    providers = uses = 0
    for role, stripe, step, lane, ptr in loads:
        _check(
            all(type(z) is int for z in (stripe, step, lane, ptr))
            and 0 <= stripe < width // 8
            and 0 <= lane < 32
            and type(role) is str
            and (role, stripe, step, lane) not in visited,
            "wrong operand",
        )
        visited.add((role, stripe, step, lane))
        if role == "B":
            _check(0 <= step < 4 and ptr % 4 == 0, "bad matrix word")
            side = step // 2
            column = 8 * stripe + lane % 8
            offset = 4 + 16 * (step % 2) + 4 * (lane // 8)
            size = 4
            providers += 1
        else:
            _check(role in ("scale0", "scale1") and 0 <= step < 8, "unknown activation")
            side = step // 4
            column = 8 * stripe + ((lane & 3) << 1) + int(role[-1])
            offset = step % 4
            size = 1
            uses += 1
        for z in range(size):
            _check(
                table.get(ptr + z) == (side, column, offset + z, column < live),
                "wrong activation",
            )
            covered.add(ptr + z)
    _check(
        providers == 16 * width and uses == 64 * width and covered == set(table),
        "incomplete consumer",
    )
    return {
        "live": live,
        "copies": len(issuers),
        "from_global": 18 * live,
        "filled": 18 * (width - live),
        "words_per_warp": len(covered),
        "providers_per_warp": providers,
        "scale_uses_per_warp": uses,
        "layout": sha(encode(list(table.items()))),
    }


def verify_width(width):
    _width(width, 1)
    loads = tuple(right_operands(width))
    cases = [
        bind_right(width, k, right_copies(width, k), loads) for k in range(1, width + 1)
    ]
    variants = []
    for path in paths(width):
        model = path.local.check()
        report = path.verify()
        _check(
            model["write_extra"] == model["read_extra"] == 0, "left operand conflicts"
        )
        variants.append({"physical": model, "plan": report})
    return {
        "width": width,
        "nonempty": cases,
        "empty": "return_before_copy",
        "controlled_states": variants,
        "max_cta_threads": 256,
        "right_lanes_without_copy": 112,
        "assumption": "all_threads_reach_commits_and_CTA_barriers",
        "device_execution": False,
        "elapsed_ns": None,
        "launch_authorized": False,
        "adopt": False,
    }
