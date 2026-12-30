"""Pinned single-change counterexperiment. Bytes only. No installation or model loading."""

from ironmule._experience_store import sha

from .dream_match import need

FIX = "1dab0e83d0d56230651ac46eb31870fe95eb099934b742503f015b64695eac83"
SOURCE = "46723120bde8147076a9e5fe98421230a0a7ad63f959926a9e0420ad291cfb30"
PRESSURE = "03f258be502d453a1d869a413da3e126caaed2e2892443252839828450aacf6c"
HARNESS = "72074161f4ea29e9149ce3340d173e5a727bbca7eb0e0901e4e227068fce3065"
PROBE = "cbac65cf191dd89d869c850c505221d1053d10f84796d481031324d9aaf23df5"
OBJECTS = [
    "Unity/unity_11_cxx.cxx.o",
    "Unity/unity_10_cxx.cxx.o",
    "Unity/unity_9_cxx.cxx.o",
    "Unity/unity_8_cxx.cxx.o",
    "Unity/unity_7_cxx.cxx.o",
    "Unity/unity_6_cxx.cxx.o",
    "Unity/unity_5_cxx.cxx.o",
    "Unity/unity_4_cxx.cxx.o",
    "Unity/unity_3_cxx.cxx.o",
    "Unity/unity_2_cxx.cxx.o",
    "Unity/unity_1_cxx.cxx.o",
    "Unity/unity_0_cxx.cxx.o",
    "llama.cpp.o",
    "llama-adapter.cpp.o",
    "llama-arch.cpp.o",
    "llama-batch.cpp.o",
    "llama-chat.cpp.o",
    "llama-context.cpp.o",
    "llama-cparams.cpp.o",
    "llama-grammar.cpp.o",
    "llama-graph.cpp.o",
    "llama-hparams.cpp.o",
    "llama-impl.cpp.o",
    "llama-io.cpp.o",
    "llama-kv-cache.cpp.o",
    "llama-kv-cache-iswa.cpp.o",
    "llama-kv-cache-dsa.cpp.o",
    "llama-kv-cache-dsa-iswa.cpp.o",
    "llama-kv-cache-msa.cpp.o",
    "llama-kv-cache-dsv4.cpp.o",
    "llama-memory.cpp.o",
    "llama-moe-cache.cpp.o",
    "llama-memory-hybrid.cpp.o",
    "llama-memory-hybrid-iswa.cpp.o",
    "llama-memory-hybrid-idx.cpp.o",
    "llama-memory-recurrent.cpp.o",
    "llama-mmap.cpp.o",
    "llama-model-loader.cpp.o",
    "llama-model-saver.cpp.o",
    "llama-model.cpp.o",
    "llama-quant.cpp.o",
    "llama-sampler.cpp.o",
    "llama-vocab.cpp.o",
    "unicode-data.cpp.o",
    "unicode.cpp.o",
]
LINK = "c214e851089f497786f7e017407dbd717ade44ec97a29df442145c683d2210a0"


def patch(source):
    """Return a diagnostic copy only for the precise upstream revision."""
    before = b"head = it->v_heads_old[s];"
    after = b"head = it->v_heads_old[sinfo.strm[s]];"
    need(
        type(source) is bytes and sha(source) == SOURCE and source.count(before) == 1,
        "wrong upstream",
    )
    result = source.replace(before, after)
    need(
        sha(result) == FIX and result.replace(after, before) == source,
        "unexpected change",
    )
    return result


def harness(source, pressure):
    need(sha(source) == HARNESS and sha(pressure) == PRESSURE, "unbound harness")
    result = source.replace(b"} // namespace", pressure + b"} // namespace").replace(
        b"history(cache);", b"history(cache);\n    pressure(cache);"
    )
    need(sha(result) == PROBE, "wrong pressure probe")
    return result
