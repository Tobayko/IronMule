"""Synthesize and check producer / consumer schedules for a Q4_K CTA.

A schedule counts possible overlap. It cannot say whether the machine
actually overlaps any copies or whether a particular kernel runs faster.
A consumer is an entire K step, including every last use by every warp.
A single abstract fence represents a full CTA barrier reached by all lanes.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from . import matrix_layout

ROWS = 128
VECTORS = 8
WORDS = 4
WORD_BYTES = 4
DEPTH = 8  # 2048 / QK_K
DEFAULT_BYTES = 48 * 1024


def _check(test, reason):
    if not test:
        raise ValueError(reason)


@dataclass(frozen=True)
class Layout:
    """The ID vector precedes all ping-pong buffers. Offsets are 32-bit words."""

    width: int
    pitch: int
    mask: int
    slots: int

    def __post_init__(self):
        _check(
            all(type(v) is int for v in (self.width, self.pitch, self.mask, self.slots))
            and self.width in (8, 16)
            and self.pitch in range(32, 53, 4)
            and self.mask in range(8)
            and 1 <= self.slots <= 3,
            "unsupported scope",
        )

    @property
    def right(self):
        # Two halves of K, each with a header and 32 words per column.
        return 2 * 36 * self.width

    @property
    def span(self):
        return self.pitch * ROWS + self.right

    @property
    def dynamic(self):
        return WORD_BYTES * (self.width + self.slots * self.span)

    def start(self, slot):
        _check(type(slot) is int and 0 <= slot < self.slots, "buffer overflow")
        return self.width + slot * self.span

    def address(self, slot, row, vector):
        _check(
            type(row) is type(vector) is int
            and 0 <= row < ROWS
            and 0 <= vector < VECTORS,
            "out of range operand",
        )
        which = vector ^ (row & self.mask)
        return self.start(slot) + self.right + self.pitch * row + WORDS * which

    def check(self):
        # One cp.async.cg lane writes 16 bytes. One ldmatrix provider
        # addresses 16 bytes. A bank group services eight such vectors.
        _check(self.dynamic <= DEFAULT_BYTES, "needs extended allocation")
        read_extra = write_extra = 0
        used = set(range(self.width // WORDS))
        for slot in range(self.slots):
            offset = self.start(slot)
            right = set(range(offset // WORDS, (offset + self.right) // WORDS))
            _check(
                len(right) * WORDS == self.right and not used & right,
                "overlapping right panel",
            )
            used.update(right)
            weights = {}
            for r in range(ROWS):
                send = []
                for v in range(VECTORS):
                    position = self.address(slot, r, v)
                    location = position // WORDS
                    _check(
                        position % WORDS == 0
                        and position + WORDS <= offset + self.span
                        and location not in used,
                        "overlapping left panel",
                    )
                    weights[location] = (r, v)
                    used.add(location)
                    send.append(location)
                write_extra += _rounds(send) - 1
            _check(len(weights) == ROWS * VECTORS, "missing producer")
            for warp in range(8):
                for pair in range(4):
                    for low in range(0, 32, 8):
                        receive = []
                        for lane in range(low, low + 8):
                            row = 16 * warp + lane % 16
                            vec = 2 * pair + lane // 16
                            position = self.address(slot, row, vec) // WORDS
                            _check(
                                weights.pop(position, None) == (row, vec),
                                "wrong matrix provider",
                            )
                            receive.append(position)
                        read_extra += _rounds(receive) - 1
            _check(not weights, "unused vector")
        return {
            "width": self.width,
            "pitch": self.pitch,
            "mask": self.mask,
            "slots": self.slots,
            "shared_bytes": self.dynamic,
            "write_extra": write_extra,
            "read_extra": read_extra,
            "payload_vectors": len(used) - self.width // WORDS,
            "unused_bytes": self.dynamic - 16 * len(used),
        }


def _rounds(addresses):
    _check(len(addresses) == len(set(addresses)) == 8, "unexpected alias")
    banks = [0] * 8
    for v in addresses:
        banks[v % 8] += 1
    return max(banks)


def layouts(width, slots):
    """Retain the cheapest affine control and a tightly packed XOR layout."""
    options = []
    overflow = 0
    for pitch in range(32, 53, 4):
        for mask in range(8):
            layout = Layout(width, pitch, mask, slots)
            if layout.dynamic > DEFAULT_BYTES:
                overflow += 1
                continue
            options.append(layout.check())
    valid = [v for v in options if not v["write_extra"] and not v["read_extra"]]
    best = min(valid, key=lambda v: (v["shared_bytes"], v["mask"]), default=None)
    linear = min(
        (v for v in valid if not v["mask"]),
        key=lambda v: v["shared_bytes"],
        default=None,
    )
    if linear is not None:
        _check(
            linear["pitch"] == matrix_layout.pitch(32, 0, limit=52), "affine control"
        )
    return {
        "minimum": best,
        "linear": linear,
        "scope": len(options) + overflow,
        "overflow": overflow,
        "no_extra_rounds": len(valid),
        "examined": options,
    }


# A pair of counters advances at a barrier. Ready is the first K not yet
# visible to every lane. Retired is the first K that may still have readers.
_ZERO = (0, 0, 0, 0, 0, 0)


def _step(state, instruction, depth, slots):
    issued, committed, waited, ready, read, retired = state
    _check(type(instruction) is tuple and len(instruction) == 3, "invalid instruction")
    op, k, slot = instruction
    _check(type(op) is str and type(k) is type(slot) is int, "malformed instruction")
    if op == "issue":
        _check(
            issued == committed == k < depth
            and k % slots == slot
            and k - retired < slots,
            "copy over live data or wrong slot",
        )
        issued += 1
    elif op == "commit":
        _check(k == committed == issued - 1 and slot == -1, "unmatched group")
        committed += 1
    elif op == "wait_all":
        _check(
            issued == committed == k and waited < committed and slot == -1, "wrong wait"
        )
        waited = committed
    elif op == "barrier":
        _check(
            slot == -1
            and k == read
            and issued == committed
            and (ready < waited or retired < read),
            "nonuniform or redundant barrier",
        )
        ready = waited
        retired = read
    elif op == "consume":
        _check(
            k == read < ready <= depth and slot == k % slots and issued == committed,
            "read before visibility or bad reduction order",
        )
        read += 1
    else:
        raise ValueError("unrecognized pipeline instruction")
    return issued, committed, waited, ready, read, retired


def _inputs(depth, slots):
    _check(
        type(depth) is type(slots) is int and 1 <= depth <= DEPTH and 1 <= slots <= 3,
        "unbounded pipeline",
    )


def check(program, depth, slots):
    """Check all program actions, including waits that have no arithmetic effect."""
    _inputs(depth, slots)
    _check(type(program) is tuple and 0 < len(program) <= 6 * depth, "invalid trace")
    state = _ZERO
    barriers = waits = 0
    overlaps = []
    for ins in program:
        state = _step(state, ins, depth, slots)
        op, k, _ = ins
        waits += op == "wait_all"
        barriers += op == "barrier"
        if op == "consume":
            overlaps.append(state[1] - state[2])
            _check(
                0 <= overlaps[-1] <= min(slots - 1, depth - 1 - k),
                "missing boundary wait",
            )
    _check(state[:5] == (depth,) * 5 and len(overlaps) == depth, "incomplete depth")
    return {
        "potential_overlap": sum(v > 0 for v in overlaps),
        "lead": overlaps,
        "barriers": barriers,
        "waits": waits,
        "steps": [list(v) for v in program],
        "actual_overlap_ns": None,
    }


def propose(depth, slots):
    """Finite dynamic program. Maximize count with a pending future group.

    Fewer collective barriers, then fewer waits, break ties. Disallow
    issuing a group with outstanding uncommitted writes. This is a
    deliberately small grammar, not a proof of hardware optimality.
    """
    _inputs(depth, slots)

    @cache
    def search(state):
        issued, submitted, waited, ready, read, retired = state
        if read == depth:
            return (0, 0, 0), (), 1
        moves = []
        if issued > submitted:
            moves.append(("commit", submitted, -1))
        else:
            if issued < depth and issued - retired < slots:
                moves.append(("issue", issued, issued % slots))
            if submitted > waited:
                moves.append(("wait_all", submitted, -1))
            if waited > ready or read > retired:
                moves.append(("barrier", read, -1))
            if read < ready:
                moves.append(("consume", read, read % slots))
        paths = 0
        solutions = []
        for step in moves:
            op = step[0]
            target = _step(state, step, depth, slots)
            (work, barriers, waits), tail, n = search(target)
            rank = (
                work - int(op == "consume" and submitted > waited),
                barriers + int(op == "barrier"),
                waits + int(op == "wait_all"),
            )
            solutions.append((rank, (step, *tail)))
            paths += n
        _check(bool(solutions), "dead end")
        score, program = min(solutions)
        return score, program, paths

    rank, program, count = search(_ZERO)
    proof = check(program, depth, slots)
    _check(
        rank == (-proof["potential_overlap"], proof["barriers"], proof["waits"]),
        "rank mismatch",
    )
    return {
        **proof,
        "states": search.cache_info().currsize,
        "programs": count,
        "depth": depth,
        "slots": slots,
        "activation_allowed": False,
    }


def edges(program, depth, layout):
    """Independent happens-before witness for all 256 threads.

    No inter-warp communication is assumed inside a barrier interval.
    Completing a wait is not equivalent to making its results visible.
    The method intentionally rejects schedules relying on same-thread
    aliases or unnamed producer-only synchronization.
    """
    _check(type(layout) is Layout, "untrusted layout")
    layout.check()
    _inputs(depth, layout.slots)
    _check(type(program) is tuple and 0 < len(program) <= 6 * depth, "invalid trace")
    live = None
    writes = {}
    reads = {}
    pending = []
    complete = {}
    epoch = 0
    counters = dict.fromkeys(("issue", "commit", "wait_all", "barrier", "consume"), 0)
    for ins in program:
        _check(type(ins) is tuple and len(ins) == 3, "invalid order")
        op, k, slot = ins
        _check(
            type(op) is str and op in counters and type(k) is type(slot) is int,
            "unexpected statement",
        )
        if op in ("issue", "consume"):
            _check(
                0 <= k < depth and slot == k % layout.slots and live is None,
                "wrong group",
            )
            events = writes if op == "issue" else reads
            _check(k == len(events), "unordered reduction")
            events[k] = epoch
            if op == "issue":
                live = k
        elif op == "barrier":
            _check(live is None and slot == -1 and k == len(reads), "invalid barrier")
            epoch += 1
        elif op == "commit":
            _check(live == k and slot == -1, "unmatched async group")
            pending.append(k)
            live = None
        else:
            _check(
                pending and live is None and slot == -1 and k == len(writes),
                "wrong wait depth",
            )
            for g in pending:
                complete[g] = epoch
            pending = []
        counters[op] += 1
    _check(
        len(writes) == len(reads) == len(complete) == depth
        and live is None
        and not pending,
        "open groups",
    )
    pairs = []
    for k in range(depth):
        _check(writes[k] <= complete[k] < reads[k], "missing visibility edge")
        before = k - layout.slots
        if before >= 0:
            _check(reads[before] < writes[k], "premature overwrite")
        pairs.append([writes[k], complete[k], reads[k]])
    # A full-CTA fence orders every copy provider against every consumer.
    # X addresses are a disjoint permutation. Y is zero-filled past live.
    _check(ROWS * VECTORS == 4 * 256 and layout.right % WORDS == 0, "missing vector")
    protected = ROWS * VECTORS + layout.right // WORDS
    return {
        "epochs": pairs,
        "operations": counters,
        "copy_to_read": protected * depth,
        "read_to_reuse": protected * max(0, depth - layout.slots),
        "lanes": 256,
        "conditional_on_uniform_control": True,
        "proves_cuda_execution": False,
    }


def plan(width):
    """Rank pending copies and barrier counts under the ordinary allocation limit."""
    choices = []
    for count in range(1, 4):
        result = layouts(width, count)
        best = result["minimum"]
        if best is None:
            continue
        schedule = propose(DEPTH, count)
        program = tuple(map(tuple, schedule["steps"]))
        proof = edges(program, DEPTH, Layout(width, best["pitch"], best["mask"], count))
        choices.append(
            {
                "schedule": schedule,
                "edges": proof,
                "layout": best,
                "linear_control": result["linear"],
            }
        )
    _check(choices, "unsupported width")
    chosen = min(
        choices,
        key=lambda p: (
            -p["schedule"]["potential_overlap"],
            p["schedule"]["barriers"],
            p["schedule"]["waits"],
            p["layout"]["shared_bytes"],
        ),
    )
    return {
        "selected_slots": chosen["layout"]["slots"],
        "choices": choices,
        "elapsed_ns": None,
        "scope": "abstract_uniform_schedule",
        "activation_allowed": False,
    }
