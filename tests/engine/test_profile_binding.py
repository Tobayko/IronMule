"""Private J8/J16 header selection, host submission accounting and rollback."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import test_layout_codegen as layout_tests

from ironmule import layout_codegen as layout
from ironmule._experience_store import sha
from lab.portable_gpu import layout_lab, profile_fixed, profile_mmq, profile_pair
from lab.portable_gpu import profile_binding as binding

original, tree = layout_tests.original, layout_tests.tree


def _stock(tree, original):
    target = tree / layout.TARGET
    assert target.read_bytes() == original[1]
    assert target.stat().st_mode & 0o777 == 0o644
    assert list(target.parent.iterdir()) == [target]
    assert layout_lab._headers(tree) == original[0]


def test_no_profile_recovery_for_absent_tree_or_unrelated_layout(tmp_path):
    binding.recover(tmp_path / "absent")
    parent = (tmp_path / layout.TARGET).parent
    parent.mkdir(parents=True)
    layout_file = parent / layout._MARKER
    layout_file.write_bytes(b"belongs to layout code")
    binding.recover(tmp_path)
    assert layout_file.read_bytes() == b"belongs to layout code"


def test_unit_pins_uninstrumented_header_and_excludes_other_editors(tree, original):
    unit = tree / layout.TARGET
    with pytest.raises(KeyboardInterrupt), binding.specialize(tree) as digest:
        header = (unit.parent / binding._FOLDER / "mmq.cuh").read_bytes()
        assert sha(header) == digest == binding.HEADER
        assert header == profile_pair.combined(original[0][layout_lab.TARGET])
        assert header.count(b"im_fixed_mmq<16><<<") == 1
        assert header.count(b"im_fixed_mmq<8><<<") == 1
        assert unit.read_bytes() == binding._UNIT
        assert layout_lab._headers(tree) == original[0]
        with pytest.raises(BlockingIOError):
            layout.recover(tree)
        with pytest.raises(BlockingIOError):
            binding.recover(tree)
        raise KeyboardInterrupt
    _stock(tree, original)


def _interrupt(tree):
    script = """
import os, sys
from lab.portable_gpu import profile_binding
with profile_binding.specialize(sys.argv[1]):
    os._exit(29)
"""
    p = subprocess.run(
        [sys.executable, "-B", "-c", script, str(tree)], check=False, timeout=30
    )
    assert p.returncode == 29


def test_interrupted_compiler_recovery_and_next_layout(tree, original):
    _interrupt(tree)
    binding.recover(tree)
    binding.recover(tree)
    _stock(tree, original)
    with layout.specialize(tree, original[0], (0, 1, 2)):
        binding.recover(tree)
        with pytest.raises(BlockingIOError), binding.specialize(tree):
            pytest.fail("overlapping edits")
    _stock(tree, original)


def test_suffix_build_rejects_stale_panel_and_recovers_both_versions(tree, original, monkeypatch):
    """New pins apply only in the build directory. Reopen after two hard exits."""
    from lab.portable_gpu import profile_overlap as prefix

    parent = tree / "overlay"
    monkeypatch.setattr(prefix, "probe", lambda _: {"rows": [52, 29], "outside_isolated_panel": [29]})
    with pytest.raises(ValueError):
        prefix.prepare(None, with_binding=True)
    with pytest.raises(ValueError):
        prefix.panel_sources(with_binding=1)
    proof = prefix.prepare(None, parent, with_binding=True)
    assert set(proof["isolated_sources"]) == {
        "profile_panel.py", "profile_repeat.py", "profile_binding.py", "profile_pair.py",
    }
    assert prefix.panel_sources().items() <= prefix.panel_sources(with_binding=True).items()
    before = profile_pair.combined(original[0][layout_lab.TARGET])
    assert sha(before) == binding.HEADER and b" || args.ncols_dst == 232" not in before
    expected = before.replace(b"args.ncols_dst == 416", b"args.ncols_dst == 416 || args.ncols_dst == 232")
    assert expected != before
    new = sha(expected)
    assert new == "aa54ef8e9fcfb202e04931825b7b6fc6d277d6179be6a5ca5ed14427981597b3"
    # This interpreter must import the original panel and pins throughout.
    _interrupt(tree)
    script = """
import os, sys
from pathlib import Path
from ironmule import layout_codegen as layout
from ironmule._experience_store import sha
from lab.portable_gpu import profile_binding as binding, profile_pair, profile_panel, profile_repeat
tree, previous, current, previous_unit, mode = sys.argv[1:]
if not __debug__:
    raise RuntimeError("Enable assertions")
assert binding.HEADER == current and binding._RETIRED[previous.encode()] == previous_unit
assert profile_repeat.CELLS == 198
assert profile_panel.LENGTHS == (62, 110, 31, 26, 55, 60, 35, 30, 27, 52, 29)
target = Path(tree) / layout.TARGET
binding.recover(tree)
assert target.read_bytes() == layout._STOCK
if mode == "interrupt":
    with binding.specialize(tree) as digest:
        assert sha((target.parent / binding._FOLDER / "mmq.cuh").read_bytes()) == digest == current
        assert sha(target.read_bytes()) == "63470b4838167a2753740c6da1112455c88d684444b6dee0ab951c31f73db0b4"
        os._exit(29)
profile_panel.LENGTHS = profile_panel.LENGTHS[:-1]
try:
    with binding.specialize(tree):
        raise AssertionError("accepted stale J8 dispatch")
except ValueError as exc:
    assert "pinned J8 header" in str(exc)
"""
    def run(mode):
        return subprocess.run(
            [sys.executable, "-B", "-c", script, str(tree), binding.HEADER, new, sha(binding._UNIT), mode],
            cwd=parent, timeout=30, check=False,
            env={"PATH": os.defpath, "PYTHONPATH": str(Path(__file__).resolve().parents[2])},
        ).returncode

    assert run("interrupt") == 29
    with pytest.raises(ValueError, match="unrecognized profile binding"):
        binding.recover(tree)
    assert run("recover") == 0
    _stock(tree, original)
    assert sha(profile_pair.combined(original[0][layout_lab.TARGET])) == binding.HEADER


@pytest.mark.parametrize("old_mode", ["share-first-k", "direct-writeback"])
def test_retired_units_cannot_be_substituted_during_rollback(tree, original, old_mode):
    _interrupt(tree)
    target = tree / layout.TARGET
    header = target.parent / binding._FOLDER / "mmq.cuh"
    marker = target.parent / binding._MARKER
    retired = profile_mmq.generate(original[0][layout_lab.TARGET], 8, old_mode)
    previous = sha(retired).encode()
    assert previous in binding._RETIRED and previous != binding.HEADER.encode()

    marker.write_bytes(previous)
    with pytest.raises(ValueError, match="unrecognized profile binding"):
        binding.recover(tree)
    assert target.read_bytes() == binding._UNIT

    # Interruption immediately after stock restoration, before cleanup.
    target.write_bytes(layout._STOCK)
    with pytest.raises(ValueError, match="unrecognized private profile header"):
        binding.recover(tree)
    assert target.read_bytes() == layout._STOCK and marker.read_bytes() == previous

    header.write_bytes(retired)
    binding.recover(tree)
    _stock(tree, original)
    with binding.specialize(tree) as digest:
        assert digest == binding.HEADER == sha(header.read_bytes())
        assert previous not in target.read_bytes()
    _stock(tree, original)


def test_interrupted_j8_binding_is_recovered_only_with_its_original_header(tree, original):
    previous = profile_fixed.generate(original[0][layout_lab.TARGET])
    old = sha(previous).encode()
    prior_unit = b"""#include <atomic>
#include <cstdint>
static std::atomic<uint64_t> im_profile_count{0};
#define IRONMULE_FIXED_SUBMITTED() im_profile_count.fetch_add(1, std::memory_order_relaxed)
#include "ironmule-profile/mmq.cuh"
#undef IRONMULE_FIXED_SUBMITTED
DECL_MMQ_CASE(GGML_TYPE_Q4_K);

extern "C" __attribute__((visibility("default"))) uint64_t ironmule_profile_mmq_calls() {
    return im_profile_count.load(std::memory_order_relaxed);
}
extern "C" __attribute__((visibility("default"))) const char *ironmule_profile_mmq_sha256() {
    return "%s";
}
""" % old
    assert binding._RETIRED[old] == sha(prior_unit)
    _interrupt(tree)
    target = tree / layout.TARGET
    target.write_bytes(prior_unit)
    (target.parent / binding._MARKER).write_bytes(old)
    with pytest.raises(ValueError, match="unrecognized private profile header"):
        binding.recover(tree)
    assert target.read_bytes() == prior_unit
    (target.parent / binding._FOLDER / "mmq.cuh").write_bytes(previous)
    binding.recover(tree)
    _stock(tree, original)
    with binding.specialize(tree) as digest:
        assert digest == binding.HEADER and old not in target.read_bytes()
    _stock(tree, original)


def test_tampered_backup_or_header_never_clobbered(tree, original):
    _interrupt(tree)
    target = tree / layout.TARGET
    folder = target.parent / binding._FOLDER
    for p in (
        target,
        folder / ".rollback",
        folder / "mmq.cuh",
        target.parent / binding._MARKER,
    ):
        saved = p.read_bytes()
        p.write_bytes(saved + b"\n")
        with pytest.raises(ValueError):
            binding.recover(tree)
        assert p.read_bytes() == saved + b"\n"
        p.write_bytes(saved)
    binding.recover(tree)
    _stock(tree, original)


def test_refuse_competing_marker_or_changed_unit(tree, original):
    target = tree / layout.TARGET
    marker = target.parent / layout._MARKER
    marker.write_bytes(b"unrelated")
    binding.recover(tree)
    with pytest.raises(ValueError, match="conflicting"), binding.specialize(tree):
        pytest.fail("unexpected specialization")
    assert marker.read_bytes() == b"unrelated"
    marker.unlink()
    for path in (target, tree / "ggml" / layout_lab.TARGET):
        saved = path.read_bytes()
        path.write_bytes(saved + b" ")
        with pytest.raises(ValueError), binding.specialize(tree):
            pytest.fail("unverified source")
        assert path.read_bytes() == saved + b" "
        path.write_bytes(saved)
    _stock(tree, original)


def test_foreign_file_preserved_and_no_new_disk_space_needed_to_rollback(
    tree, original, monkeypatch
):
    def full(*unused):
        raise OSError("no space")

    target = tree / layout.TARGET
    foreign = target.parent / binding._FOLDER / "foreign"
    with (
        pytest.raises(ValueError, match="unrecognized private"),
        binding.specialize(tree),
    ):
        foreign.write_bytes(b"preserve")
        monkeypatch.setattr(layout, "_copy", full)
    assert target.read_bytes() == original[1] and foreign.read_bytes() == b"preserve"
    foreign.unlink()
    binding.recover(tree)
    _stock(tree, original)


def _compiler():
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("host compiler required")
    return compiler


def test_counter_only_on_accepted_fixed_launch(tmp_path):
    # Compile the real host guard, replacing just the launch syntax with
    # a function call and the device callback with a submission counter.
    launch = (profile_fixed._launch() + profile_pair._launch()).replace(
        "<<<block_nums_xy_tiling, block_dims, nbytes_shared, stream>>>", ""
    )
    dispatch = """
#include <cassert>
#include <cstring>
#include <thread>
#include <algorithm>
constexpr int GGML_TYPE_Q4_K=12, GGML_PREC_Q8=30, cudaSuccess=0, GGML_GLU_OP_SWIGLU=4;
struct dim { int x,y,z; };
struct Args {
    int J_best=8, ids_dst=1, tile_spec=1, nrows_x=512, ncols_dst=26*8;
    int type_x=12, ncols_x=2048, nrows_dst=512, stride_row_x=8, stride_channel_x=4096;
    int nchannels_x=256, nchannels_y=1, nsamples_x=1, nsamples_y=1;
    int ncols_y=26*8, ntj=282, x=1, y=1, dst=1, y_scale=0;
    struct { const char *gate=""; int glu_op=4, glu_limit=0, x_scale=0, gate_scale=0; } fusion;
};
int arch=860, cc=860, error=0, nti=8, nbytes_shared=40992, I_dst=64;
dim block_dims={32,8,1};
int ggml_cuda_highest_compiled_arch(int) { return arch; }
int cudaPeekAtLastError() { return error; }
std::atomic<int> fixed{0}, paired{0}, standard{0};
template<int J, class... T>
void im_fixed_mmq(T...) {
    static_assert(J==8 || J==16);
    if constexpr(J==8) ++fixed;
    else ++paired;
}
template<int J=8, int type=12, bool has_fusion=true, int prec_src1=30, bool fallback=false>
void invoke(Args args={}, int z=1) {
    dim block_nums_xy_tiling={args.ntj,nti,z};
""" + launch + """
    ++standard;
}
#define DECL_MMQ_CASE(type)
"""
    source = binding._UNIT.decode().replace('#include "ironmule-profile/mmq.cuh"', dispatch)
    source += """
int main() {
    assert(!std::strcmp(ironmule_profile_mmq_sha256(), "PINNED_HEADER"));
    assert(ironmule_profile_mmq_calls()==0);
    int expected=0;
    const int eligible[]={26,27,30,31,35,52,55,60,62,110};
    for(int n=1;n<=298;n++){
        Args a;
        a.ncols_dst=a.ncols_y=n*8;
        a.ntj=n+256;
        invoke(a);
        expected+=std::count(eligible,eligible+10,n);
        assert(ironmule_profile_mmq_calls()==expected && fixed==expected && standard==n-expected);
    }
    const int previous=standard;
    invoke<16>(); invoke<8,13>(); invoke<8,12,false>(); invoke<8,12,true,31>();
    invoke<8,12,true,30,true>(); invoke({},2);
    cc=890; invoke(); cc=860;
    arch=800; invoke(); arch=860;
    nti=4; invoke(); nti=8;
    I_dst=128; invoke(); I_dst=64;
    nbytes_shared-=32; invoke(); nbytes_shared+=32;
    block_dims={64,4,1}; invoke(); block_dims={32,8,2}; invoke(); block_dims={32,8,1};
    assert(standard==previous+13);
    int checked=0;
#define MISS(field, value) { Args a; a.field=value; invoke(a); ++checked; }
    MISS(ids_dst,0); MISS(tile_spec,0); MISS(fusion.gate,nullptr); MISS(fusion.glu_op,0);
    MISS(nrows_x,511); MISS(ncols_x,1024); MISS(nrows_dst,513); MISS(ncols_y,207);
    MISS(stride_row_x,16); MISS(stride_channel_x,8192); MISS(ntj,281);
    MISS(nchannels_x,128); MISS(nchannels_y,2); MISS(nsamples_x,2); MISS(nsamples_y,2);
    MISS(type_x,13); MISS(J_best,16); MISS(y_scale,1); MISS(fusion.x_scale,1); MISS(fusion.gate_scale,1);
    assert(standard==previous+13+checked && fixed==10);
    error=1; invoke(); error=0;
    assert(ironmule_profile_mmq_calls()==10 && fixed==11);
    auto repeat=[](){ for(int i=0;i<1000;++i) invoke(); };
    std::thread a1(repeat), a2(repeat), a3(repeat);
    a1.join(); a2.join(); a3.join();
    assert(ironmule_profile_mmq_calls()==3010 && fixed==3011);
    assert(ironmule_profile_pair_calls()==0 && paired==0);
    nbytes_shared=42048;
    const int earlier=standard;
    for(int n=1;n<=1024;n++){
        Args a;
        a.J_best=16;
        a.ncols_dst=a.ncols_y=n*8;
        a.ntj=(n*8+15)/16+256;
        invoke<16>(a);
        const int matched=n>=298;
        assert(ironmule_profile_pair_calls()==matched && paired==matched && standard==earlier+n-matched);
        assert(ironmule_profile_mmq_calls()==3010);
    }
    Args b;
    b.J_best=16; b.ntj=405; b.ncols_dst=b.ncols_y=2384;
    invoke(b); invoke<16,13>(b); invoke<16,12,false>(b); invoke<16,12,true,31>(b);
    invoke<16,12,true,30,true>(b); invoke<16>(b,2);
    cc=890; invoke<16>(b); cc=860;
    arch=800; invoke<16>(b); arch=860;
    nti=4; invoke<16>(b); nti=8;
    I_dst=128; invoke<16>(b); I_dst=64;
    nbytes_shared=40992; invoke<16>(b); nbytes_shared=42048;
    block_dims={64,4,1}; invoke<16>(b); block_dims={32,8,2}; invoke<16>(b); block_dims={32,8,1};
#undef MISS
    checked=0;
#define MISS(field, value) { Args a=b; a.field=value; invoke<16>(a); ++checked; }
    MISS(ids_dst,0); MISS(tile_spec,0); MISS(fusion.gate,nullptr); MISS(fusion.glu_op,0);
    MISS(nrows_x,511); MISS(ncols_x,1024); MISS(nrows_dst,513); MISS(ncols_y,2383);
    MISS(stride_row_x,16); MISS(stride_channel_x,8192); MISS(ntj,404);
    MISS(nchannels_x,128); MISS(nchannels_y,2); MISS(nsamples_x,2); MISS(nsamples_y,2);
    MISS(type_x,13); MISS(J_best,8); MISS(y_scale,1); MISS(fusion.x_scale,1); MISS(fusion.gate_scale,1);
    assert(standard==earlier+1023+13+checked && paired==1);
    error=1; invoke<16>(b); error=0;
    assert(ironmule_profile_pair_calls()==1 && paired==2);
    auto repeat_pair=[b](){ for(int i=0;i<1000;++i) invoke<16>(b); };
    std::thread p1(repeat_pair), p2(repeat_pair), p3(repeat_pair);
    p1.join(); p2.join(); p3.join();
    assert(ironmule_profile_pair_calls()==3001 && paired==3002);
    assert(ironmule_profile_mmq_calls()==3010 && fixed==3011);
}
"""
    src = tmp_path / "wrapper.cpp"
    src.write_text(source.replace("PINNED_HEADER", binding.HEADER))
    exe = tmp_path / "check"
    subprocess.run(
        [_compiler(), "-std=c++17", "-pthread", str(src), "-o", str(exe)],
        check=True,
        timeout=30,
    )
    subprocess.run([str(exe)], check=True, timeout=10)


@pytest.mark.skipif(
    not shutil.which("readelf") or not sys.platform.startswith("linux"),
    reason="Linux ELF only",
)
def test_linked_markers_enforce_plan_and_reject_wrong_symbols(tmp_path):
    folder = tmp_path / "bin"
    folder.mkdir()
    path = folder / "libggml-cuda.so"
    src = tmp_path / "exports.cpp"

    def link(body):
        src.write_text('extern "C" {\n' + body + "\n}")
        subprocess.run(
            [_compiler(), "-shared", "-fPIC", str(src), "-o", str(path)],
            check=True,
            timeout=20,
        )

    mixed = "unsigned long long ironmule_profile_mmq_calls() { return 0; }"
    pair = "unsigned long long ironmule_profile_pair_calls() { return 0; }"
    counter = mixed + pair
    marker = (
        'const char *ironmule_profile_mmq_sha256() { return "' + binding.HEADER + '"; }'
    )
    link("int unrelated;")
    assert binding.verify_exports(tmp_path, False) == []
    with pytest.raises(ValueError):
        binding.verify_exports(tmp_path, True)
    link(counter + marker)
    assert binding.verify_exports(tmp_path, True) == list(binding._EXPORTS)
    with pytest.raises(ValueError):
        binding.verify_exports(tmp_path, False)
    for wrong in (
        counter,
        marker,
        mixed + marker,
        pair + marker,
        counter + marker + "int ironmule_profile_pair_unknown(){return 0;}",
        counter + marker.replace(binding.HEADER, "wrong"),
        *(counter + marker.replace(binding.HEADER, old.decode()) for old in binding._RETIRED),
        *(counter + marker + 'const char *old_header = "' + old.decode() + '";' for old in binding._RETIRED),
        counter + marker + "int ironmule_layout_calls(){return 0;}",
        "int ironmule_profile_mmq_calls;" + marker,
    ):
        link(wrong)
        with pytest.raises(ValueError):
            binding.verify_exports(tmp_path, True)
