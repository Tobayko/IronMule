"""Instrument only the archived V115 control in a disposable GGML build."""

from . import dream_native_cpu as native
from .dream_match import need

SOURCE = "22854b02964baee01d06e7d42f635a614f033273133e06c9b37a2083fa47b31c"
INCLUDES = "ccb9634538fe42c42a1f38e273f4bfcf1a9b4bab808289b94a0199b89fb971e6"
QUANT = """        // src1: float32 => param type
        for (int64_t i12 = 0; i12 < ne12; ++i12) {
            for (int64_t i11 = ith; i11 < ne11; i11 += nth) {"""
ENTRY = """        auto *im=observe ? im161::enter(ith, im110_workers[ith].count, ne12) : nullptr;
"""


def instrument(data):
    need(type(data) is bytes and native.sha(data) == SOURCE, "unexpected expert source")
    text = data.decode()
    begin = text.index(
        "    void forward_mul_mat_id(ggml_compute_params * params, ggml_tensor * op) {"
    )
    end = text.index("#undef MMID_MATRIX_ROW", begin)
    op = text[begin:end]

    def change(anchor, pre="", post=""):
        nonlocal op
        op = native.inject(op, anchor, pre + anchor + post)

    change(QUANT, ENTRY, "\n                if(im) ++im->quantized;")
    change(
        "#define MMID_MATRIX_ROW(row_id, i1)",
        "        if(im) im->stamp[1]=im160::sample();\n",
    )
    change(
        "                    matrix_row_counts[i02] += 1;",
        post="\n                    if(im) ++im->routes;",
    )
    change(
        "        ggml_barrier(params->threadpool);\n\n        auto evaluate",
        "        if(im) im->stamp[2]=im160::sample();\n",
    )
    op = native.inject(
        op,
        "\n\n        auto evaluate",
        "\n        if(im) im->stamp[3]=im160::sample();\n\n        auto evaluate",
    )
    change(
        "            const int64_t active=im110_ns();",
        "            if(im) im->stamp[4]=im160::sample();\n",
        "\n            im161::pulse(im);",
    )
    change(
        "            const int64_t finish=im110_ns();",
        post="\n            if(im) im->stamp[5]=im160::sample();",
    )
    change(
        "            record[0]=arm;",
        "            if(im) im->stamp[6]=im160::sample();\n            im161::leave(im);\n",
    )
    need(
        op.count("ggml_barrier(") == text[begin:end].count("ggml_barrier("),
        "altered barrier count",
    )
    return ('#include "dream_ggml161.hpp"\n' + text[:begin] + op + text[end:]).encode()


def ablation(data):
    """Fixed diagnostic. Change only ownership of input conversion, before the existing barrier."""
    text = instrument(data).decode()
    serial = QUANT[QUANT.index("        for (int64_t i12") :]
    parallel = """        const bool stripe=im && im->kind==3;
        for (int64_t i12 = stripe ? ith : 0; i12 < ne12; i12 += stripe ? nth : 1) {
            for (int64_t i11 = stripe ? 0 : ith; i11 < ne11; i11 += nth) {"""
    anchor = ENTRY + QUANT
    return native.inject(text, anchor, anchor.replace(serial, parallel)).encode()
