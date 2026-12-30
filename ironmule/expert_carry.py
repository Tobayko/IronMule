"""Low-word address carries for the bounded SM86 gate/up diagnostic.

The CPU diagnostic deliberately places six independent base pointers
near the end of their 32-bit low word. Use byte distances to those ends
and the tensor geometry, without any decoded instruction or counters.
"""

from dataclasses import dataclass

from .expert_binding import Group


@dataclass(frozen=True, slots=True)
class Carries:
    weights: int
    activation: int
    rank: int
    descriptor: int
    output: int

    def values(self):
        return (self.weights, self.activation, self.rank, self.descriptor, self.output)


def predict(n, group, cta):
    """Count all five carry classes of one CTA, including masked reads."""
    if type(n) is not int or not 2 <= n <= 256 or type(group) is not Group:
        raise ValueError("invalid carry geometry")
    width = group.width
    paired = width > 8
    if not (
        type(cta) is int
        and 0 <= cta < 8 * (1 + paired)
        and 0 <= group.expert < 256
        and width <= min(16, n)
        and 0 <= group.low <= 8 * n - width
        and (group.second is not None) == paired
        and all(type(i) is int and 0 <= i < n + 256 for i in group.slots)
        and group.first != group.second
    ):
        raise ValueError("invalid descriptor bounds")
    side, block = divmod(cta, 8)
    # 32 bytes to wrap, 16 per slot, the fields are 4, 8 and 12 bytes in.
    descriptors = 256 * (2 + int(width != 0)) * int(group.slots[side] >= 2)
    if not width:
        return Carries(0, 0, 0, descriptors, 0)

    # X plane 0 has 16 bytes left and plane 1 has 256. Only row zero
    # of expert zero can be below either threshold. Its headers at
    # offsets 0 (both planes) and 144 (second plane) miss the carry.
    # Of the second plane's payloads, eight in k=0 and six in k=1 miss.
    weight = 2048 + (4096 if paired else 8192)
    if group.expert == 0 and cta == 0:
        weight -= 3 * (4 if paired else 2) + 8 + 6

    # Y has 272 bytes left. Each of sixteen slabs reads nine vectors
    # per slot. A masked vector uses the slab base. At least sixteen
    # packed columns separate slabs, so only slab zero can miss.
    padded = 16 if paired else 8
    activation = 144 * padded
    if group.low < 2:
        required = 17 - 9 * group.low
        activation -= 9 * padded - max(0, 9 * width - required)
    rank = width - min(width, max(0, 4 - group.low))
    # After validating the physical label, the observer normalizes the
    # final rank to column zero. Only its first 256 floats miss the carry.
    height = 32 if paired else 64
    output = height * (width - int(group.low + width == 8 * n and block < 4))
    return Carries(weight, activation, rank, descriptors, output)
