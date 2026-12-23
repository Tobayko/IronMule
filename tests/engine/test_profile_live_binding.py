"""Private SM86 build, crash recovery and CPU-only shape accounting."""

from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path

import pytest
import test_layout_codegen as fixtures
from ironmule import layout_codegen as layout
from ironmule._experience_store import sha
from lab.portable_gpu import profile_live_binding as b

original, tree = fixtures.original, fixtures.tree


def test_separate_overlay_and_original_ten_shapes_are_ineligible(original):
    overlay = b.sources()
    unit = overlay.pop(b.EDITOR)
    assert overlay == b.legacy.sources()
    assert b.PIN.encode() in unit and b.HEADER.encode() in unit
    assert b.HEADER.encode() not in overlay[b.legacy.EDITOR]
    with pytest.raises(ValueError, match="prefix build"):
        b.combined(original[0][b.layout_lab.TARGET])


_SCRIPT = '''
import sys,os
from pathlib import Path
from ironmule import layout_codegen as layout
from lab.portable_gpu import profile_live_binding as b,profile_live_native as editor
from lab.portable_gpu import profile_y_native as older
from lab.portable_gpu import profile_binding as prefix
if not __debug__: raise RuntimeError("Enable assertions")
tree,mode=Path(sys.argv[1]),sys.argv[2]
unit=tree/layout.TARGET
assert b.checked(editor) is editor
if mode in ('prefix','bounded','live'):
    selected={'live':editor,'bounded':older,'prefix':prefix}[mode]
    with selected.specialize(tree) as pin:
        header=(unit.parent/selected._FOLDER/'mmq.cuh').read_bytes()
        assert b.sha(header)==pin==selected.HEADER
        assert unit.read_bytes()==selected._UNIT
        assert header.count(b"im_live_mmq<8><<<")==int(mode=='live')
        assert header.count(b"im_fixed_mmq<16><<<")==1
        assert header.count(b"args.ncols_dst == 232")==1
        try:
            editor.recover(tree)
        except BlockingIOError:
            os._exit(29)
        raise AssertionError("parallel switch")
elif mode=='worker':
    assert b.check_worker(tree/'worker')==b.PIN
elif mode=='host':
    import ctypes
    from lab.portable_gpu import profile_fixed,profile_y_copy
    from ironmule.ggml_batch import paired_prefix_batches
    import subprocess
    stock=Path(os.environ['IRONMULE_TEST_MODERN_LLAMA_SOURCE'])
    header=(stock/"ggml/src/ggml-cuda/mmq.cuh").read_bytes()
    j8=b.routes.specialize(b.live.specialize(profile_y_copy.specialize(profile_fixed.generate(header))))
    assert b.sha(j8)==b.J8_HEADER
    instrumentation=b.routes._instrument(b.routes._sources(stock),j8)
    source=instrumentation.split(b"static void check_guard(")[0]
    # The unmodified upstream arguments, predicate and counter hooks run on
    # CPU. The launch result is synthetic. No CUDA runtime or timings here.
    dispatch=b.routes.dispatch().encode()
    on_success=dispatch[dispatch.index(b"#ifdef IRONMULE_FIXED_SUBMITTED"):dispatch.index(b"#endif")+6]
    stub=b"""
#define DECL_MMQ_CASE(...)
static int result = 0;
constexpr int cudaSuccess = 0;
int cudaPeekAtLastError() { return result; }
extern "C" void submit(int n, int experts, int status) {
    auto args = make_args(n,experts,1);
    result = status;
    if (accepts(args,false)) {
""" + on_success + b"""
    }
}
extern "C" void pair() { IRONMULE_FIXED_PAIR_SUBMITTED(); }
"""
    source+=editor._UNIT.replace(b'#include "ironmule-profile/mmq.cuh"',stub)
    (tree/"host.cpp").write_bytes(source)
    subprocess.run(["g++","-std=c++17","-fPIC","-shared","-fsanitize=undefined","-fno-sanitize-recover=all","host.cpp","-o","host.so"],cwd=tree,check=True)
    lib=ctypes.CDLL(str(tree/"host.so"))
    lib.submit.argtypes=[ctypes.c_int]*3
    lib.submit.restype=None
    lib.pair.argtypes=[]
    lib.pair.restype=None
    def read():
        return b.snapshot(lib,candidate=True)
    assert read()["j8"]==0
    for invalid in (-1,0,28,111,2147483647):
        assert lib.ironmule_profile_mmq_rows(invalid)==2**64-1
    for n in b.panel.ROWS:
        lib.submit(n,8,1)
        lib.submit(n*2,4,0)
    lib.submit(28,8,0)
    assert read()["j8"]==0
    lib.pair()
    for i,n in enumerate(b.panel.ROWS,1):
        for _ in range(i):
            lib.submit(n,8,0)
    baseline=read()
    assert baseline["j16"]==1 and baseline["j8"]==66
    assert baseline["rows"]=={str(n):i for i,n in enumerate(b.panel.ROWS,1)}
    calls=paired_prefix_batches([list(range(26)),list(range(55))],52)
    samples=[baseline]
    for part in calls:
        for i in range(39):lib.submit(len(part),8,0)
        samples.append(read())
    assert b.check_prefix(*samples)==dict(j8=78,j16=0,rows=[52,29],g2=False,serving_authorized=False)
    try:
        b.snapshot(lib,candidate=False)
    except ValueError:
        pass
    else:
        raise AssertionError("candidate used as control")
    assert b.snapshot(object(),candidate=False) is None
else:
    editor.recover(tree)
    editor.recover(tree)
assert unit.read_bytes()==layout._STOCK and list(unit.parent.iterdir())==[unit]
'''


@pytest.fixture()
def launch(tree):
    root = tree / "overlay"
    directory = root / "lab/portable_gpu"
    directory.mkdir(parents=True)
    for name, data in b.sources().items():
        (directory / name).write_bytes(data)

    def run(mode, expected=0, reason=""):
        env = {
            "PATH": os.defpath,
            "PYTHONPATH": os.pathsep.join(
                (str(root), str(Path(b.__file__).resolve().parents[2]))
            ),
            "CUDA_VISIBLE_DEVICES": "-1",
            "IRONMULE_TEST_MODERN_LLAMA_SOURCE": os.environ[
                "IRONMULE_TEST_MODERN_LLAMA_SOURCE"
            ],
            "TMPDIR": str(tree),
        }
        child = subprocess.run(
            [sys.executable, "-B", "-c", _SCRIPT, str(tree), mode],
            env=env,
            cwd=root,
            check=False,
            text=True,
            capture_output=True,
            timeout=40,
        )
        assert child.returncode == expected and reason in child.stderr, child.stderr

    return run


def test_host_dispatch_with_actual_upstream_initializer(launch):
    launch("host")


@pytest.mark.parametrize("kind", ["prefix", "bounded", "live"])
def test_crash_and_restart_for_three_generations(launch, tree, kind, original):
    launch(kind, 29)
    unit = tree / layout.TARGET
    assert (
        sha(unit.read_bytes())
        == {"prefix": b.legacy.OLD_UNIT, "bounded": b.legacy.UNIT, "live": b.UNIT}[kind]
    )
    launch("resume")
    assert b.layout_lab._headers(tree) == original[0]
    assert unit.read_bytes() == original[1]
    assert unit.stat().st_mode & 0o777 == 0o644


@pytest.mark.parametrize("damage", ["marker", "header", "unit", "backup", "legacy"])
def test_no_cross_generation_erasure(launch, tree, damage):
    launch("live", 29)
    unit = tree / layout.TARGET
    folder = unit.parent / "ironmule-profile"
    path = {
        "unit": unit,
        "header": folder / "mmq.cuh",
        "marker": unit.parent / ".ironmule-profile.binding",
        "backup": folder / ".rollback",
        "legacy": tree / "overlay/lab/portable_gpu" / b.legacy.EDITOR,
    }[damage]
    data = path.read_bytes()
    bad = b.legacy.HEADER.encode() if damage == "marker" else data + b"\n"
    path.write_bytes(bad)
    launch("resume", 1, "ValueError")
    assert path.read_bytes() == bad and unit.read_bytes() != layout._STOCK
    path.write_bytes(data)
    launch("resume")


def _samples(counts):
    samples = [
        {
            "header": b.HEADER,
            "panel": b.PIN,
            "j8": 0,
            "j16": 39,
            "rows": dict.fromkeys(map(str, b.panel.ROWS), 0),
        }
    ]
    for n, count in counts:
        frame = copy.deepcopy(samples[-1])
        frame["rows"][str(n)] += count
        frame["j8"] += count
        samples.append(frame)
    return samples


@pytest.mark.parametrize(
    "bad",
    [
        [(26, 39), (55, 39)],
        [(29, 39), (52, 39)],
        [(52, 78), (29, 0)],
        [(52, 38), (29, 40)],
        [(52, 0), (29, 0)],
    ],
)
def test_aggregate_alone_cannot_confirm_prefix(bad):
    with pytest.raises(ValueError):
        b.check_prefix(*_samples(bad))


@pytest.mark.parametrize(
    "damage",
    [
        "marker",
        "stale",
        "boolean",
        "j16",
        "missing",
        "replaced",
        "overflow",
        "unbalanced",
    ],
)
def test_replay_rejects_bad_snapshot(damage):
    samples = _samples([(52, 39), (29, 39)])
    end = samples[-1]
    if damage == "marker":
        end["header"] = b.legacy.HEADER
    elif damage == "stale":
        end["panel"] = b.panel.BUILD
    elif damage == "boolean":
        end["rows"]["31"] = False
    elif damage == "j16":
        end["j16"] = 0
    elif damage == "missing":
        del end["rows"]["55"]
    elif damage == "replaced":
        end["rows"]["29"] += 1
        end["rows"]["52"] -= 1
    elif damage == "overflow":
        for frame in samples:
            frame["j16"] = 2**63
    else:
        end["j8"] -= 1
    with pytest.raises(ValueError):
        b.check_prefix(*samples)


def test_pinned_worker_is_rechecked_before_use(tree, launch):
    import shutil

    src = os.environ.get("IRONMULE_TEST_LIVE_PANEL")
    if not src:
        pytest.skip("isolated live panel required")
    root = tree / "worker"
    shutil.copytree(src, root)
    launch("worker")
    for name in ("panel.json", "compile-only.json", "live-y", "stock", "29.bin"):
        path = root / name
        path.chmod(0o600)
        data = path.read_bytes()
        path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        launch("worker", 1, "ValueError: changed input")
        path.write_bytes(data)
    launch("worker")


def test_native_image_and_host_are_the_same_build():
    src = os.environ.get("IRONMULE_TEST_LIVE_UNIT")
    if not src:
        pytest.skip("native SM86 unit required")
    root = Path(src)
    library = (root / "bin/libggml-cuda.so").read_bytes()
    stock, native, fatbin = (
        (root / "ggml" / name).read_bytes()
        for name in ("stock.cubin", "combined.cubin", "linked.fatbin")
    )
    assert b.verify(stock, native, fatbin)["unchanged"] == 128
    assert sha(library) == b.LIBRARY and library.count(fatbin) == 1
    assert (
        library.count(b.PIN.encode() + b"\x00")
        == library.count(b.HEADER.encode() + b"\x00")
        == 1
    )
    assert b.legacy.HEADER.encode() not in library
    with pytest.raises(ValueError):
        b.legacy.verify(stock, native, fatbin)
    for wrong in [
        (native, native, fatbin),
        (stock, stock, fatbin),
        (stock, native, fatbin + native),
        (stock, native, fatbin[:-1]),
    ]:
        with pytest.raises(ValueError):
            b.verify(*wrong)
