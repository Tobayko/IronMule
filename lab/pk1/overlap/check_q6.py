"""Check CUDA Q6_K conversion bit for bit and time the three modes."""

import ctypes
import statistics
import sys
from pathlib import Path

import torch


def main():
    lib = ctypes.CDLL(str(Path(sys.argv[1]).resolve()))
    launch = lib.ironmule_q6_test
    ptr = ctypes.c_void_p
    launch.argtypes = [ptr, ptr, ctypes.c_int64, ctypes.c_int, ptr]
    launch.restype = ctypes.c_int
    torch.manual_seed(9351)
    stream = torch.cuda.current_stream().cuda_stream
    for blocks in (1, 7, 8, 9, 101, 20480, 512000):
        n = blocks * 256
        raw = torch.randint(0, 256, (blocks, 210), device="cuda", dtype=torch.uint8)
        d = raw[:, 208:].view(torch.float16).flatten()
        d.normal_()
        if blocks >= 7:
            d[:6] = torch.tensor(
                [0.0, -0.0, 2**-24, -(2**-24), 65504, -65504], device="cuda"
            )
        ref = torch.full((n + 16,), 77, dtype=torch.float16, device="cuda")
        out = torch.full_like(ref, 77)
        args = [
            (raw.data_ptr(), (out if m else ref).data_ptr(), n, m, stream)
            for m in range(3)
        ]
        for mode, call in enumerate(args):
            out[:n].fill_(float("nan"))
            if launch(*call):
                raise RuntimeError(f"launch failed {mode=}")
            if torch.any(ref[n:] != 77) or torch.any(out[n:] != 77):
                raise RuntimeError(f"overwrite {mode=} {blocks=}")
            if mode and not torch.equal(ref.view(torch.int16), out.view(torch.int16)):
                bad = torch.where(ref.view(torch.int16) != out.view(torch.int16))[0]
                raise RuntimeError(
                    f"{mode=} {blocks=} mismatches={len(bad)} first={bad[0].item()}"
                )
        print(f"PASS {blocks=} {n=} exact fp16 bits", flush=True)
        if blocks < 20480:
            continue
        times = [[], [], []]
        for trial in range(6):
            for j in range(3):
                mode = (j + trial) % 3
                call = args[mode]
                start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                start.record()
                for _ in range(20):
                    if launch(*call):
                        raise RuntimeError(f"launch failed {mode=}")
                end.record()
                end.synchronize()
                if trial:
                    times[mode].append(start.elapsed_time(end) * 1000 / 20)
        print(
            f"{blocks=} median us modes 0/1/2",
            [round(statistics.median(t), 2) for t in times],
        )


if __name__ == "__main__":
    main()
