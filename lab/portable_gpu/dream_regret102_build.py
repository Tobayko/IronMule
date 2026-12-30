"""Attest two private SM86 executables. Run their CPU oracle only."""

import os
import shutil
import struct
from pathlib import Path

from ironmule._experience_store import DIGEST, encode, sha

from . import cuda_check, profile_y_copy
from . import dream_down101_cuda as gen
from .dream_match import need

lab = gen.lab
WORKER = Path(__file__).with_name("dream_regret102_oracle.cu")
PACKET_SIZE = 31140
STDOUT_SIZE = 24 * struct.calcsize("<4iQ")
PACKETS = "01830447a939080aea776dab485fbc87753ed13bd00a41e7b2f0ece5e230da5d"
# Independently summed 2048 consecutive integer values per routed output.
STDOUT = "244ceeb029a576362feffd9eb1854a452ca9ccf9aa3821c09656ae446378bbd8"
PRIOR = "97cdc5591a837d4df0c9a6285d3d77ff9bf6715e732ed56a12f37e28191f180a"
HEADERS = {
    "stock": gen.PIN,
    "both": "ade41126bd1395e743f85aa5d3f6ae32d62108ccb943122a54506373968e4140",
}
# The reference is V101 stock.device.functions, not a local recompile.
FUNCTIONS = {
    "j8-stream": [
        "baae729adbe2a87c883c178e062eb6059fd7677bb860b9926e27bc8ffea44132",
        25344,
        104,
    ],
    "j8-direct": [
        "1c4f2a2c18d84b8437be61ce87cacff353321362a73abc382b56ff5012cb4996",
        11776,
        96,
    ],
    "j16-stream": [
        "9ad2168ab6245b6a947b7ac72f116709240887c95485163ae6a07c0d489e91dd",
        32128,
        128,
    ],
    "j16-direct": [
        "63f3177407aafab194cc4866a971cd7c3c738b19a523572e77e322fb5e30b58e",
        15616,
        118,
    ],
}


def _functions(image):
    """Read the actual CUDA ELF sections, including size and register count."""
    cuda_check._check_cubin(image, 86)
    (table,) = struct.unpack_from("<Q", image, 40)
    stride, count, names = struct.unpack_from("<HHH", image, 58)
    need(
        stride == 64 and 0 < names < count and table + stride * count <= len(image),
        "invalid CUDA section table",
    )

    def section(i):
        start, size = struct.unpack_from("<QQ", image, table + i * stride + 24)
        need(size > 0 and start + size <= len(image), "truncated CUDA section")
        return image[start : start + size]

    strings = section(names)
    targets = {
        f".text._Z9mul_mat_qIL9ggml_type13ELi{j}ELb0EL9ggml_prec30ELb0ELb{direct}EE".encode(): f"j{j}-"
        + ("direct" if direct else "stream")
        for j in (8, 16)
        for direct in (0, 1)
    }
    found = {}
    for i in range(count):
        pos = table + stride * i
        (start,) = struct.unpack_from("<I", image, pos)
        name = strings[start : strings.index(b"\0", start)]
        for prefix, label in targets.items():
            if name.startswith(prefix):
                need(label not in found, "duplicate Q5 kernel")
                data = section(i)
                found[label] = [sha(data), len(data), image[pos + 47]]
    need(found == FUNCTIONS, "missing or changed V101 device specialization")
    return found


def _metadata(worker):
    need(
        sha(worker)
        == "8f6e3c3b293a2690deb82e19e293ad09e6700c45084910d9683139725f3a7252",
        "altered Q5 worker",
    )
    return {
        "worker": sha(worker),
        "compiler": gen.COMPILER,
        "headers": lab.HEADERS,
        "flags": list(lab.SERVICE_FLAGS),
        "profile": gen.PROFILE,
        "prior_build": PRIOR,
        "packet_size": PACKET_SIZE,
        "device": False,
    }


def verify(doc):
    """Verify a sealed receipt offline. The caller also checks packets and host rows."""
    fixed = _metadata(WORKER.read_bytes())
    need(
        type(doc) is dict
        and set(doc) == {*fixed, "packets", "arms"}
        and encode({k: doc[k] for k in fixed}) == encode(fixed)
        and doc["packets"] == PACKETS,
        "foreign Q5 build",
    )
    arms = doc["arms"]
    need(type(arms) is dict and set(arms) == set(HEADERS), "missing Q5 control")
    fields = {"binary", "cubin", "embedded", "stdout", "repeat"}
    for arm, header in HEADERS.items():
        item = arms[arm]
        need(
            type(item) is dict
            and set(item) == fields | {"functions", "header", "stdout_size"}
            and all(type(item[k]) is str and DIGEST.fullmatch(item[k]) for k in fields)
            and item["header"] == header
            and item["embedded"] == item["cubin"]
            and encode(item["functions"]) == encode(FUNCTIONS)
            and type(item["stdout_size"]) is int
            and item["stdout_size"] == STDOUT_SIZE
            and item["stdout"] == item["repeat"] == STDOUT,
            "invalid Q5 arm",
        )
    need(
        arms["stock"]["binary"] != arms["both"]["binary"]
        and arms["stock"]["stdout"] == arms["both"]["stdout"],
        "unmatched Q5 controls",
    )
    return True


def build(folder: Path, source: Path, profile: dict, packets: bytes):
    """Compile both arms from verified headers in an empty private directory."""
    folder = folder.absolute()
    need(
        folder.resolve(strict=True) == folder
        and folder.is_dir()
        and folder.stat().st_uid == os.getuid()
        and not folder.stat().st_mode & 0o077
        and not folder.is_relative_to(source.resolve())
        and not any(folder.iterdir()),
        "unsafe Q5 build directory",
    )
    need(
        type(packets) is bytes
        and len(packets) == PACKET_SIZE
        and sha(packets) == PACKETS,
        "unrecognized fixture",
    )
    compiler, objcopy = shutil.which("nvcc"), shutil.which("objcopy")
    need(compiler and objcopy, "missing CUDA build tools")
    nvcc = Path(compiler).resolve()
    need(sha(nvcc.read_bytes()) == gen.COMPILER, "unverified nvcc")
    gen.design(profile)
    files = lab._headers(source)
    worker = WORKER.read_bytes()
    doc = {**_metadata(worker), "packets": sha(packets), "arms": {}}
    for key, data in {**files, WORKER.name: worker}.items():
        dest = folder / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(data)

    for direct, arm in enumerate(("stock", "both")):
        header = gen.generate(files[lab.TARGET], profile, arm)
        need(sha(header) == HEADERS[arm], "unexpected Q5 dispatch code")
        (folder / lab.TARGET).write_bytes(header)
        flags = [nvcc, *lab.SERVICE_FLAGS, f"-DIM_DIRECT={direct}", WORKER.name]
        binary, cubin = arm + ".bin", arm + ".cubin"
        lab._run([*flags, "--cubin", "-o", cubin], folder, timeout=240)
        image = (folder / cubin).read_bytes()
        functions = _functions(image)
        lab._run([*flags, "-o", binary], folder, timeout=240)
        fat = lab._run(
            [
                objcopy,
                "-O",
                "binary",
                "--only-section=.nv_fatbin",
                binary,
                "/dev/stdout",
            ],
            folder,
        )
        embedded = profile_y_copy._embedded(fat, image)
        digest = sha((folder / binary).read_bytes())

        def host(exe=binary):
            output = lab._run(
                ["./" + exe, "--host"], folder, payload=packets, timeout=120
            )
            need(
                len(output) == STDOUT_SIZE and sha(output) == STDOUT,
                "incomplete or incorrect host result",
            )
            return output

        output = host()
        repeat = host()
        need(
            output == repeat and sha((folder / binary).read_bytes()) == digest,
            "unstable host result or binary",
        )
        with (folder / (arm + ".stdout")).open("xb") as f:
            f.write(output)
        doc["arms"][arm] = {
            "header": sha(header),
            "binary": digest,
            "cubin": sha(image),
            "embedded": embedded,
            "functions": functions,
            "stdout_size": len(output),
            "stdout": sha(output),
            "repeat": sha(repeat),
        }
    verify(doc)
    return doc
