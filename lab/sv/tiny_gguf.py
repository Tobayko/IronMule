"""Create the deterministic random Llama fixture for GGML mechanics tests. It cannot answer questions."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np


def write_fixture(path: Path):
    # The GGML build already contains gguf-py. No trained weights or network access required.
    from gguf import GGUFWriter

    writer = GGUFWriter(path, "llama")
    d, f, blocks, heads = 64, 160, 2, 2
    writer.add_name("IronMule test synthetic random tiny")
    writer.add_context_length(4096)
    writer.add_embedding_length(d)
    writer.add_block_count(blocks)
    writer.add_feed_forward_length(f)
    writer.add_head_count(heads)
    writer.add_head_count_kv(heads)
    writer.add_rope_dimension_count(d // heads)
    writer.add_rope_freq_base(10000.0)
    writer.add_layer_norm_rms_eps(1e-5)
    tokens = (
        ["<unk>", "<s>", "</s>"]
        + [f"<0x{i:02X}>" for i in range(256)]
        + ["▁"]
        + [chr(i) for i in range(33, 127)]
    )
    writer.add_tokenizer_model("llama")
    writer.add_token_list(tokens)
    writer.add_token_scores([-1000.0] * 259 + [0.0] * (len(tokens) - 259))
    writer.add_token_types([2, 3, 3] + [6] * 256 + [1] * (len(tokens) - 259))
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)
    writer.add_add_bos_token(True)
    writer.add_chat_template(
        "{{ bos_token }}{% for msg in messages %}{{ msg['role'] + ': ' + msg['content'] + '\\n' }}{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
    )
    rng = np.random.default_rng(42)

    def matrix(name, m, n):
        a = rng.normal(0.0, 0.05, size=(m, n)).astype(np.float32)
        if name == "output":
            # Suppress control and raw byte output to keep test responses printable.
            a[:259] = 0.0
        writer.add_tensor(name + ".weight", a)

    def norm(name):
        writer.add_tensor(name + ".weight", np.ones(d, dtype=np.float32))

    matrix("token_embd", len(tokens), d)
    matrix("output", len(tokens), d)
    norm("output_norm")
    for i in range(blocks):
        prefix = f"blk.{i}."
        norm(prefix + "attn_norm")
        norm(prefix + "ffn_norm")
        for x in ("attn_q", "attn_k", "attn_v", "attn_output"):
            matrix(prefix + x, d, d)
        matrix(prefix + "ffn_up", f, d)
        matrix(prefix + "ffn_gate", f, d)
        matrix(prefix + "ffn_down", d, f)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    fixture = Path(tempfile.mkdtemp(prefix="ironmule-fixture-")) / "random-tiny.gguf"
    write_fixture(fixture)
    print(fixture)
