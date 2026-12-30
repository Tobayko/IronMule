"""Instrument the V107 head boundary in one image with the frozen V111 expert object."""

import json
import time

from ironmule._experience_store import sha

from . import dream_head107_build as head
from . import dream_tail113_build as experts
from .dream_match import need

HEAD = "4fc71b52630516980847ddfa977b178f68604529a271081306c6ac33dd6a08c5"


def instrument(raw):
    text = head.inject(raw).decode()
    text = head.native.inject(
        text, "int64_t im107_log[6][6];", "int64_t im107_log[6][8];"
    )
    return head.native.inject(
        text,
        "out[1]=im107_clock()-before;",
        "out[6]=before; out[7]=im107_clock(); out[1]=out[7]-before;",
    ).encode()


LINK = """        repack='/build/ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu/repack.cpp.o'
        if args.count(repack)!=1: raise ValueError('repack')
        args=['/repack.o' if t==repack else t for t in args]
        return run(['/usr/bin/g++',*args[1:],'/out/candidate.o',*san],**kw)"""
PROGRAM = head.native.inject(
    head.PROGRAM,
    "        return run(['/usr/bin/g++',*args[1:],'/out/candidate.o',*san],**kw)",
    LINK,
)


def compile_one(src, root, build, folder, repack, recipe, checked):
    expected = experts.OBJECTS[checked]
    need(
        type(checked) is bool and sha(repack.read_bytes()) == expected,
        "expert identity",
    )
    harness = instrument((root / "ggml/src/ggml-cpu/ggml-cpu.c").read_bytes())
    candidate = head.gen.emit(recipe)
    need(sha(candidate) == HEAD, "head identity")
    for ext, data in ((".c", harness), (".cpp", candidate)):
        with folder.with_suffix(ext).open("xb") as file:
            file.write(data)
    folder.mkdir(mode=0o700)
    before = time.monotonic_ns()
    run = head.box.execute(
        src,
        {
            "/native": root,
            "/build": build,
            "/repack.o": repack,
            "/candidate.cpp": folder.with_suffix(".cpp"),
            "/harness.c": folder.with_suffix(".c"),
        },
        ["-c", PROGRAM, "check" if checked else "plain"],
        folder,
        timeout=200,
    )
    elapsed = time.monotonic_ns() - before
    info = json.loads(run.stdout)
    lib = folder / "bin/libggml-cpu.so.1"
    need(
        lib.resolve() == lib
        and info["source"] == sha(harness)
        and info["objects"] == head.native.OBJ_HASH
        and sha(lib.read_bytes()) == info["binary"]
        and sha(repack.read_bytes()) == expected,
        "foreign image",
    )
    return {
        **info,
        "cpp": HEAD,
        "repack": expected,
        "compile_ns": elapsed,
        "sanitizer": checked,
    }


# The coordinator can link the two already compiled plain objects directly,
# avoiding additional driver processes on a task-limited host.
PLAIN = {
    "changed.o": "3778c04741fd38150eb821ac0c6b8173c42acf8406d1de36fd23a5321f86c4c0",
    "candidate.o": "da9c7239fcf9f5c3435e4cadf992cc3863d9f50d576b6aa7f0f66f9cbd32b797",
}
DIRECT = """from pathlib import Path
import os,shutil
from lab.portable_gpu.dream_native_cpu import objects,LIBS
files=objects(Path('/build'))
files['ggml-cpu.c.o']=Path('/plain/changed.o')
files['repack.cpp.o']=Path('/repack.o')
dest=Path('/out/bin')
dest.mkdir(mode=0o700)
for lib in LIBS:
    if lib!='ggml-cpu':
        shutil.copyfile(Path('/build/bin')/f'lib{lib}.so.1',dest/f'lib{lib}.so.1')
    (dest/f'lib{lib}.so').symlink_to(f'lib{lib}.so.1')
gcc='/usr/lib/gcc/x86_64-linux-gnu/14'
arch='/usr/lib/x86_64-linux-gnu'
os.execv('/usr/bin/ld',['/usr/bin/ld','--build-id','--eh-frame-hdr','-m','elf_x86_64','--hash-style=gnu','--as-needed','-shared','-o','/out/bin/libggml-cpu.so.1',arch+'/crti.o',gcc+'/crtbeginS.o','-L'+gcc,'-L'+arch,'-soname','libggml-cpu.so.1',*map(str,files.values()),'-rpath','$ORIGIN','/out/bin/libggml-base.so.1','-lgomp','-lpthread','/plain/candidate.o','-lstdc++','-lm','-lgcc_s','-lc','-lgcc_s',gcc+'/crtendS.o',arch+'/crtn.o'])
"""


def direct_link(src, root, build, folder, repack, plain):
    harness = instrument((root / "ggml/src/ggml-cpu/ggml-cpu.c").read_bytes())

    def match():
        head.native.objects(build)
        need(
            plain.joinpath("ggml-cpu.c").read_bytes() == harness
            and sha(plain.with_suffix(".cpp").read_bytes()) == HEAD
            and all(
                sha((plain / name).read_bytes()) == value
                for name, value in PLAIN.items()
            )
            and sha(repack.read_bytes()) == experts.OBJECTS[False],
            "wrong linker input",
        )

    match()
    folder.mkdir(mode=0o700)
    before = time.monotonic_ns()
    head.box.execute(
        src,
        {"/build": build, "/plain": plain, "/repack.o": repack},
        ["-c", DIRECT],
        folder,
        timeout=40,
    )
    elapsed = time.monotonic_ns() - before
    match()
    lib = folder / "bin/libggml-cpu.so.1"
    need(lib.resolve() == lib, "wrong linker output")
    return {
        "unit": "ggml-cpu.c",
        "binary": sha(lib.read_bytes()),
        "source": sha(harness),
        "cpp": HEAD,
        "repack": experts.OBJECTS[False],
        "plain": PLAIN,
        "objects": head.native.OBJ_HASH,
        "link_ns": elapsed,
        "sanitizer": False,
    }
