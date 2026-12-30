"""Lossless CUDA packaging for the isolated link. Strictly one SM86 image per object.

Run the packer only under the controlled build sandbox. The verifier runs
independently on the original and new bytes. No image is loaded here.
"""

import ctypes
import hashlib
import struct
import subprocess
import tempfile
from pathlib import Path

SECTION = struct.Struct("<IIQQQQIIQQ")
SIZE = 1 << 20
FAT = ".nv_fatbin"


def require(ok):
    if not ok:
        raise ValueError("unverified SM86 package")


def sections(data):
    require(
        type(data) is bytes
        and 64 <= len(data) <= 24 * SIZE
        and data[:7] == b"\x7fELF\x02\x01\x01"
    )
    header = struct.unpack_from("<16sHHIQQQIHHHHHH", data)
    start = header[6]
    length, count, index = header[-3:]
    require(
        header[1:4] == (1, 62, 1)
        and not header[5]
        and not header[-4]
        and length == SECTION.size
        and 0 < index < count
        and start + length * count == len(data)
    )
    table = list(SECTION.iter_unpack(data[start:]))
    offset, size = table[index][4:6]
    require(offset + size <= start)
    names = data[offset : offset + size]
    result = {}
    for i, entry in enumerate(table):
        name = names[entry[0] :].split(b"\0", 1)[0].decode("ascii")
        pos, n = entry[4:6]
        if name != FAT:
            name = (i, name)
        require(
            name not in result and pos <= start and (entry[1] == 8 or pos + n <= start)
        )
        content = b"" if entry[1] == 8 else data[pos : pos + n]
        # File offsets may move. Section numbers, alignment, flags and
        # relocation targets must stay identical, including the symbol table.
        result[name] = (i, entry[:4], entry[6:], n, content)
    require(FAT in result and result[FAT][1][1:] == (1, 2, 0))
    return header[:6] + header[7:], result


def payload(blob, compressed):
    require(len(blob) > 80)
    h = struct.unpack_from("<10Q", blob)
    n = len(blob) - 80
    require(
        h[:4] == (0x100001BA55ED50, n + 64, 0x4001010002, n)
        and h[5:7] == (0x5600010007, 0)
        and h[8] == 0
        and n % 8 == 0
    )
    if not compressed:
        require(h[4] == h[9] == 0 and h[7] == 0x11 and blob[80:84] == b"\x7fELF")
        return blob[80:]
    size = h[4]
    require(
        h[7] == 0x8011
        and 0 < size <= n
        and n - size < 8
        and not any(blob[80 + size :])
        and n < h[9] <= 24 * SIZE
        and blob[80:84] == b"\x28\xb5\x2f\xfd"
    )
    lib = ctypes.CDLL("libzstd.so.1")
    lib.ZSTD_decompress.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.ZSTD_decompress.restype = ctypes.c_size_t
    out = ctypes.create_string_buffer(h[9])
    require(lib.ZSTD_decompress(out, h[9], blob[80 : 80 + size], size) == h[9])
    return out.raw


def verify(before, after):
    a, old = sections(before)
    b, new = sections(after)
    original = old.pop(FAT)
    packed = new.pop(FAT)
    require(a == b and old == new and original[:3] == packed[:3])
    raw = payload(original[4], False)
    require(raw == payload(packed[4], True))
    return hashlib.sha256(raw).hexdigest()


def restore_section_names(before, after):
    """GNU objcopy moves .group in .shstrtab. Restore the exact input name table.

    Require each section number and decoded name to match before restoring
    metadata. The independent final check still compares the complete table.
    """
    header, x = sections(before)
    other, y = sections(after)
    require(header == other and x.keys() == y.keys())
    key = (header[-1], ".shstrtab")
    names = x[key][4]
    require(len(names) == y[key][3] and x[key][1][1:] == y[key][1][1:] == (3, 0, 0))
    start = struct.unpack_from("<Q", after, 40)[0]
    offset = SECTION.unpack_from(after, start + header[-1] * SECTION.size)[4]
    require(offset >= 64 and offset + len(names) <= start)
    result = bytearray(after)
    result[offset : offset + len(names)] = names
    for i, entry, *_ in x.values():
        struct.pack_into("<I", result, start + i * SECTION.size, entry[0])
    return bytes(result)


def pack(directory, kit, out, indices):
    """Apply upstream size compression only to the large single-image objects."""
    for i in indices:
        src = directory / f"{i}.o"
        dst = out / src.name
        require(not dst.exists() and not src.is_symlink())
        before = src.read_bytes()
        if len(before) < SIZE:
            dst.write_bytes(before)
            continue
        data = payload(sections(before)[1][FAT][4], False)
        with tempfile.TemporaryDirectory(dir=out) as folder:
            root = Path(folder)
            cubin = root / "original.cubin"
            packed = root / "packed.fatbin"
            cubin.write_bytes(data)
            subprocess.run(
                [
                    str(kit / "bin/fatbinary"),
                    "--compress-mode=size",
                    "--create=" + str(packed),
                    "-64",
                    "--cicc-cmdline=-ftz=1 -prec_div=0 -prec_sqrt=0 -fmad=1 ",
                    "--image3=kind=elf,sm=86,file=" + str(cubin),
                ],
                check=True,
            )
            require(payload(packed.read_bytes(), True) == data)
            subprocess.run(
                [
                    "/usr/bin/objcopy",
                    "--update-section",
                    FAT + "=" + str(packed),
                    str(src),
                    str(dst),
                ],
                check=True,
            )
            normalized = restore_section_names(before, dst.read_bytes())
            verify(before, normalized)
            dst.write_bytes(normalized)
