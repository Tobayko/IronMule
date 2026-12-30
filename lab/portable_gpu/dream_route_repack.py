"""Generate one untimed CPU_REPACK diagnostic from the rejected replay."""

import shutil
import tempfile
from pathlib import Path

from ironmule._experience_store import sha

from . import dream_route_native as native
from .dream_match import need

host, sub = native.host, native.host.sub
RULE = "4762dc7a32e0d40c95f2cc3a2ce26360c26d6f81ab8c31fa48f1d2dae6c8d122"


def source():
    raw = host.old.read("dream_route_native.cpp", native.WORKER).decode()
    text = sub(raw, "OFFSETS84", str(host.OFFSETS).replace("[", "{").replace("]", "}"))
    text = (
        text[: text.index("uint64_t clock_ns()")] + text[text.index("void *scratch") :]
    )
    text = sub(
        text,
        "    Replay() {",
        """    ggml_backend_buffer_t packed[2]{};
    unsigned char *canonical[2]{};
    void prepare(const unsigned char *model,int layer) {
        for(int k=0;k<2;k++){
            ggml_backend_tensor_set(w[k],model+offsets[layer][k],0,ggml_nbytes(w[k]));
            std::memcpy(canonical[k],w[k]->data,ggml_nbytes(w[k]));
        }
    }
    Replay() {""",
    )
    text = sub(
        text,
        "w[i]->data=scratch(ggml_nbytes(w[i]));",
        """if (i==2) {
                w[i]->data=scratch(ggml_nbytes(w[i]));
                continue;
            }
            auto reg=ggml_backend_cpu_reg();
            auto proc=reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
                ggml_backend_reg_get_proc_address(reg,"ggml_backend_dev_get_extra_bufts"));
            check(proc);
            auto extras=proc(ggml_backend_reg_dev_get(reg,0));
            check(extras);
            for(;*extras;extras++) {
                if (std::strcmp(ggml_backend_buft_name(*extras),"CPU_REPACK")) continue;
                check(!packed[i]);
                packed[i]=ggml_backend_buft_alloc_buffer(*extras,ggml_nbytes(w[i]));
            }
            check(packed[i] && ggml_backend_tensor_alloc(packed[i],w[i],
                ggml_backend_buffer_get_base(packed[i]))==GGML_STATUS_SUCCESS);
            check(w[i]->extra && w[i]->data && w[i]->buffer==packed[i]);
            canonical[i]=static_cast<unsigned char *>(scratch(ggml_nbytes(w[i])));""",
    )
    text = sub(
        text,
        "for (auto *tensor:w) std::free(tensor->data);",
        """std::free(w[2]->data);
        for(int i=0;i<2;++i){
            ggml_backend_buffer_free(packed[i]);
            std::free(canonical[i]);
        }""",
    )
    text = sub(
        text,
        "for (int row=-1;row<6;++row) for (int j=0;j<3;++j) {",
        "for (int j=0;j<3;++j) {",
    )
    text = sub(text, "const int arm=row<0?j:order[row][j];", "const int arm=j;")
    text = sub(
        text,
        "model+offsets[layer][k]+p.ids[i]*stride",
        "(k<2?canonical[k]:model+offsets[layer][k])+p.ids[i]*stride",
    )
    start = text.index("            const uint64_t begin=")
    text = (
        text[:start]
        + """            check(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS);
"""
        + text[text.index("            for (int k=0;k<4;++k) {", start) :]
    )
    text = sub(text, "row<0 && j==0", "j==0")
    text = sub(
        text,
        """for (int i=0;i<40;++i)
            replay.frame(static_cast<const unsigned char *>(mapping),i%4,packets[i],results[i]);""",
        """for(int il=0;il<4;++il){
            replay.prepare(static_cast<const unsigned char *>(mapping),il);
            for(int i=il;i<40;i+=4)
                replay.frame(static_cast<const unsigned char *>(mapping),il,packets[i],results[i]);
        }""",
    )
    need("clock_" not in text and "out.ns" not in text, "unexpected clock")
    return text.encode()


def build(tree, output, libs):
    cpp = shutil.which("g++")
    need(
        cpp
        and output.is_absolute()
        and libs.is_absolute()
        and all(sha((libs / k).read_bytes()) == v for k, v in native.LIBS.items()),
        "native build",
    )
    src = source()
    output.mkdir(mode=0o700, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        job = Path(temp)
        for k, v in native.HEADERS.items():
            (job / k).write_bytes(host.old.prior.artifact(tree / "ggml/include" / k, v))
        (job / "repack.cpp").write_bytes(src)
        host.bridge.run(
            [
                cpp,
                *native.FLAGS,
                "repack.cpp",
                *[str(libs / k) for k in reversed(native.LIBS)],
                "-o",
                "repack",
            ],
            job,
            timeout=60,
        )
        (job / "repack").rename(output / "repack")
    return {
        "source": sha(src),
        "binary": sha((output / "repack").read_bytes()),
        "flags": native.FLAGS,
        "libs": native.LIBS,
        "headers": native.HEADERS,
        "backend": "CPU_REPACK",
        "timed": False,
        "gpu_executed": False,
    }
