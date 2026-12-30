"""Reproduce the two widths with the upstream scalar assignment loop on CPU."""

import struct
import tempfile
from pathlib import Path

from ironmule._experience_store import sha

from . import dream_inner105_sandbox as box
from . import dream_reap115 as reap
from . import dream_tilings158 as t
from .dream_consumer150 import FLAGS
from .dream_match import need

MAPPER = "11021543682099fdc7e4dfc1b22c00bb6192ddf386f5613ef30af0a9db796f3b"
SCHEDULE = "56b0232db0aa981a6fc7d8a7a3ca2ee26558d46a85f6d294a2eb651a8e4e24c9"
PROGRAM = "d9cd34dacb7e2f7a7b5b7b2b681458b6250a68239f8cb0f16f92a9cf6f3269fa"


def extract(src):
    need(
        __debug__ and type(src) is bytes and sha(src) == MAPPER,
        "wrong assignment source",
    )
    a = src.index(b"    int col_low  = nex_prev;")
    b = src.index(b"\n}", a)
    wrapper = Path(__file__).with_suffix(".cpp").read_bytes()
    need(
        sha(wrapper)
        == "dc0d37a301837dc428cc9a215068f7c7e3b18cce1417cf913a29952c5e1f5487",
        "modified harness",
    )
    program = wrapper.replace(b"    // PINNED_MAPPER", src[a:b])
    need(sha(program) == PROGRAM, "modified program")
    return program


def expected(data, raw):
    need(type(data) is bytes and sha(data) == SCHEDULE, "wrong witnesses")
    it = t.PACK.iter_unpack(data)
    stream = bytearray()
    for _, _, columns in t.layers(raw):
        for _ in t.ROLES:
            counts = next(it)
            t.check(counts, columns)
            for j in (16, 8):
                table = columns if j == 16 else t.map_counts(counts, 8)
                work = t.loads(j, len(table) - table.count(None))
                stream.extend(
                    struct.pack(
                        f"<{len(table)}h3I",
                        *(-1 if e is None else e for e in table),
                        work["columns"],
                        work["x_stages"],
                        work["y_words"],
                    )
                )
    need(next(it, None) is None, "trailing witnesses")
    return bytes(stream)


def record(binary, output):
    need(
        type(binary) is str
        and len(binary) == 64
        and bytes.fromhex(binary).hex() == binary,
        "invalid executable hash",
    )
    return {
        "schedule": SCHEDULE,
        "program": PROGRAM,
        "mapper": MAPPER,
        "labels": t.LABELS,
        "compiled": binary,
        "stdout": sha(output),
        "bytes": len(output),
        "histograms": 702,
        "tables": 1404,
        "slots": 1404 * 2384,
        "columns": 702 * (405 + 554),
        "widths": [16, 8],
        "sanitizers": ["undefined", "bounds"],
        "device": False,
        "timing": None,
        "transfer": False,
        "counterfactual_only": True,
    }


def exercise(src, data_in, raw):
    program_bytes = extract(src)
    stream = expected(data_in, raw)
    output, compiled = _isolated(program_bytes, data_in)
    need(output == stream, "assignment mismatch")
    return record(compiled, stream)


HOOK = "56588a4bc1de75453d71ac411c1f6700f5749ce3a3b609f83a62005f7f8fb068"


def calibrate():
    header = Path(__file__).with_name("dream_worker160.hpp").read_bytes()
    wrapper = Path(__file__).with_name("dream_worker160.cpp").read_bytes()
    src = wrapper.replace(b"// PINNED_HOOK", header.replace(b"#pragma once\n", b""))
    return _isolated(src, b"")


def _isolated(program_bytes, data_in):
    need(
        __debug__
        and type(program_bytes) is bytes
        and type(data_in) is bytes
        and (
            (sha(program_bytes) == PROGRAM and sha(data_in) == SCHEDULE)
            or (sha(program_bytes) == HOOK and not data_in)
        ),
        "unaudited native input",
    )
    with tempfile.TemporaryDirectory(dir="/dev/shm") as temp:
        base = Path(temp)
        program = base / "main.cpp"
        program.write_bytes(program_bytes)
        schedule = base / "schedule"
        schedule.write_bytes(data_in)
        out = base / "out"
        out.mkdir(mode=0o700)
        with reap.collector() as children:
            p = box.run(
                ["/usr/bin/g++", *FLAGS, "/main.cpp", "-c", "-o", "/out/batch.o"],
                {"/main.cpp": program},
                out,
                timeout=60,
            )
        assert children == [0] and not p.stderr and not p.stdout
        obj = out / "batch.o"
        assert list(out.iterdir()) == [obj] and obj.is_file() and not obj.is_symlink()
        out = base / "linked"
        out.mkdir(mode=0o700)
        gcc = "/usr/lib/gcc/x86_64-linux-gnu/14"
        arch = "/usr/lib/x86_64-linux-gnu"
        with reap.collector() as children:
            p = box.run(
                [
                    "/usr/bin/ld",
                    "--build-id",
                    "--eh-frame-hdr",
                    "-m",
                    "elf_x86_64",
                    "--hash-style=gnu",
                    "-dynamic-linker",
                    "/lib64/ld-linux-x86-64.so.2",
                    "-pie",
                    "-o",
                    "/out/batch",
                    arch + "/Scrt1.o",
                    arch + "/crti.o",
                    gcc + "/crtbeginS.o",
                    "-L" + gcc,
                    "-L" + arch,
                    "/batch.o",
                    "-lstdc++",
                    "-lm",
                    "-lubsan",
                    "-lgcc_s",
                    "-lgcc",
                    "-lc",
                    "-lgcc_s",
                    "-lgcc",
                    gcc + "/crtendS.o",
                    arch + "/crtn.o",
                ],
                {"/batch.o": obj},
                out,
                timeout=60,
            )
        assert children == [0] and not p.stderr and not p.stdout
        exe = out / "batch"
        assert list(out.iterdir()) == [exe] and exe.is_file() and not exe.is_symlink()
        compiled = sha(exe.read_bytes())
        with reap.collector() as children:
            p = box.run(
                ["/batch"],
                {"/batch": exe, "/schedule": schedule},
                timeout=120,
            )
        assert children == [0] and not p.stderr and sha(exe.read_bytes()) == compiled
        return p.stdout, compiled
