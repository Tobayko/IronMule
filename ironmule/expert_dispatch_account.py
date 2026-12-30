"""Address accounting for an expert reader with a bounded compact activation tile."""

from dataclasses import replace

from . import expert_compact_carry as common
from .expert_binding import Group
from .expert_tile_capacity import Bound


def activation(policy, low, live):
    """Count low-word wraps for the fixed 32-bit boundary probe.

    Each slab loads nine packets per column. A zero-fill still computes
    the address of the first packet of its slab. In the first slab only,
    seventeen consecutive packets fit below the low-word boundary. The
    other fifteen slabs start beyond it.
    """
    if (
        type(policy) is not Bound
        or type(low) is not int
        or type(live) is not int
        or not 1 <= live <= policy.retained
        or low < 0
        or low + live > 2048
    ):
        raise ValueError("invalid compact position")
    per_slab = 9 * policy.columns
    remaining = 17 - 9 * low
    first = per_slab if remaining <= 0 else max(0, 9 * live - remaining)
    return 15 * per_slab + first


def predict(policy, n, group, cta, legacy=False):
    """Apply the compact geometry exactly on the policy's selected path."""
    if type(policy) is not Bound or type(group) is not Group:
        raise ValueError("unverified dispatch")
    mode = policy.mode(group.width, legacy)
    control = common.predict(n, group, cta, legacy, incumbent=True)
    if mode != "fold":
        return control
    return replace(control, activation=activation(policy, group.low, group.width))
