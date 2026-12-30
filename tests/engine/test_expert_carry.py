"""Exercise each address boundary against literal byte offsets."""

from functools import lru_cache

from ironmule.expert_binding import Group
from ironmule.expert_carry import predict


@lru_cache(maxsize=64)
def weight(e, paired, cta):
    rows = 64 if paired else 128
    start = 64 * (cta % 8) + (cta // 8) * 32
    total = 0
    for row in range(rows):
        offset = 8 * (row // 16) + row % 8 + start
        remaining = (16, 256)[(row // 8) % 2]
        for k in range(8):
            base = 144 * (8 * (512 * e + offset) + k)
            total += (256 // rows) * int(base >= remaining)
            for packet in range(1, 9):
                total += int(base + 16 * packet >= remaining)
    return total


@lru_cache(maxsize=512)
def activation(n, low, width):
    if not width:
        return 0
    total = 0
    for k in range(16):
        for slot in range(16 if width > 8 else 8):
            for vector in range(9):
                address = 144 * (8 * n * k + low)
                if slot < width:
                    address += 144 * slot + 16 * vector
                total += address >= 272
    return total


def test_predict_all_wrap_classes_without_looking_at_observed_counters():
    for width in range(17):
        for n in {max(2, width), 256}:
            for low in {0, 1, 2, 3, 4, 8 * n - width}:
                for expert in (0, 255):
                    a, b = (1, 2) if expert == 0 else (3, 0)
                    paired = width > 8
                    label = tuple(i * 8 for i in range(width))
                    group = Group(expert, low, a, b if paired else None, label)
                    for cta in (0, 3, 4, 7, 8, 11, 12, 15) if paired else (0, 3, 4, 7):
                        counts = predict(n, group, cta)
                        assert counts.weights == (
                            weight(expert, paired, cta) if width else 0
                        )
                        assert counts.activation == activation(n, low, width)
                        assert counts.rank == sum(
                            4 * (low + i) >= 16 for i in range(width)
                        )
                        slot = group.slots[cta // 8]
                        offsets = (4, 8, 12) if width else (4, 8)
                        assert counts.descriptor == 256 * sum(
                            16 * slot + off >= 32 for off in offsets
                        )
                        start = 64 * (cta % 8) + 32 * (cta // 8)
                        assert counts.output == sum(
                            2048 * (8 * n - 1 - low - col) + 4 * (start + row) >= 1024
                            for row in range(32 if paired else 64)
                            for col in range(width)
                        )
