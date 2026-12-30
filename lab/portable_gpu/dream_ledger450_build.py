"""V425 control relink and V450 observer, in a disposable compiler namespace."""

from ironmule._experience_store import sha

from . import dream_ledger450_trace as trace
from .dream_match import need

INPUTS = {
    "build425-checked.json": "bff39aa66524acb8f4a8a22c86aeafa1d80ed07b0e18b8c283a2964328b113f5",
    "build425-release.json": "4d8c9c784c23702cb2cb54b54e9374401675a325fc4c7ed4d81f282341f9c28d",
    "record425.py": "920a3d5ca014559ef2f10eeefabb5013943cf1ee3d3151ff06789dd4c77d5f7d",
    "source425.json": "2349d49be6e309591a09385598e84d105d5e7e3238e81803961706559f6c0cc8",
}
OBSERVER = "dc8aac2e766fb8c03d8fed3b2ee4d3a9cb5778fba8ae076df02aa17e75a659f6"
TOOLS = ("repack.o", "sgemm.o", "cpu.o")
CONTROLS = {
    "checked": (
        "200cd6d8ffb863ab0a9aebe6553754da2c33a1bdacba02f2c4ac58290514cedf",
        "e7cab2c94b4da4f2c67aa9ab3bfe214b20609953d5ccb515c0664fc61f9d3157",
        "97d68d35c6a15470fb32731ce1925947f2098e6e971c17b35a3e317f0315e8e8",
        "953b8c297ec2ff0cd1ec665de3e8c0895efc4794ddcaa443a97bee2c315b9ffe",
    ),
    "release": (
        "5994aa7a61a587fa25142d4bc7c5f828a21da32aa08edc127c2acc66d3e5bd42",
        "e7cab2c94b4da4f2c67aa9ab3bfe214b20609953d5ccb515c0664fc61f9d3157",
        "440486467a225aeff80812edbfae3751eb759a292cc3ebcec7b26a475410abb5",
        "fc88aa5380a146011816d17b2c5d74a3b6145d58801de23c4943ac5f3cfde384",
    ),
}


def pins(receipt, stage):
    d = receipt["receipt"]
    need(
        stage in CONTROLS
        and (d["binary"], d["linked"][0], d["object"], d["linked"][1])
        == CONTROLS[stage]
        and d["reference"]["source"] == trace.PARENT,
        "wrong control objects",
    )
    return dict(zip(TOOLS, CONTROLS[stage][1:], strict=True)) | {"ggml-cpu.c": OBSERVER}


def unit(data):
    src = trace.generate(data)
    need(sha(src) == OBSERVER, "observer drift")
    return src


def compiler():
    return SCRIPT


SCRIPT = r"""import json,subprocess,sys
from pathlib import Path
from ironmule._experience_store import sha
from lab.portable_gpu.dream_native_cpu import _compile
from lab.portable_gpu.dream_ledger450_build import CONTROLS,TOOLS,OBSERVER
native,build,base,inputs=map(Path,('/native','/build','/out','/input'))
stage=sys.argv[1]
parent,*pinned=CONTROLS[stage]
expected=dict(zip(TOOLS,pinned,strict=True))|{'ggml-cpu.c':OBSERVER}
def validate():
    if {f.name:sha(f.read_bytes()) for f in inputs.iterdir()}!=expected: raise ValueError('input')
validate()
san=['-fsanitize=undefined,bounds','-fno-sanitize-recover=all'] if stage=='checked' else []
run=subprocess.run
objects=build/'ggml/src/CMakeFiles/ggml-cpu.dir/ggml-cpu'
linked=[]
def compiler(args,**kw):
    if kw['cwd']!=base: raise ValueError('bad scope')
    tool={'/usr/bin/cc':'/usr/bin/gcc','/usr/bin/c++':'/usr/bin/g++'}[args[0]]
    args=[tool,*map(str,args[1:]),*san]
    if '-shared' in args:
        for original,name in [('repack.cpp.o','repack.o'),('llamafile/sgemm.cpp.o','sgemm.o')]:
            src=str(objects/original)
            if args.count(src)!=1: raise ValueError('missing object')
            args[args.index(src)]=str(inputs/name)
        old=args.copy()
        changed=str(base/'changed.o')
        if old.count(changed)!=1: raise ValueError('compound mutation')
        old[old.index(changed)]=str(inputs/'cpu.o')
        target=base/'reference.so'
        old[old.index('-o')+1]=str(target)
        run(old,**kw)
        if sha(target.read_bytes())!=parent: raise ValueError('control relink mismatch')
        linked.append(parent)
    return run(args,**kw)
subprocess.run=compiler
doc=_compile(native,build,base,'ggml-cpu.c',(inputs/'ggml-cpu.c').read_bytes())
if linked!=[parent] or doc['binary']==parent: raise ValueError('unbound observer')
validate()
print(json.dumps(dict(doc,reference=parent,sanitizer=bool(san),linked=expected,
    object=sha((base/'changed.o').read_bytes()))))
"""
