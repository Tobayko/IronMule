"""Conditional 35B workload accounting for the paired-generation protocol.

One full forward pass at each step of a synchronous, padded-free wave. This
is a comparison workload, not a reconstruction of actual backend batches.
Stop rows leave immediately. The first generated token belongs to prefill.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict

from ironmule._experience_store import encode, sha
from ironmule.performance_architecture import Stack, price
from ironmule.performance_work import Attention, Batch, Projection, block_bytes
from ironmule.resource_roofline import Rate, _key, _nat, _require
from ironmule_product import hardware_profile as hardware

MODEL = "3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375"
INDEX = "ae2935bb11bf6fe5722597030551da2855caef131d4a50a28d6141c1ac72b913"
SIZE = 22_016_023_168
OFFSET = 10_989_696
FORMATS = {0: "F32", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K"}
# Tensor suffixes and matrix geometries. Shared router is a single vector.
COMMON = (
    (("ffn_gate_inp",), 2048, 256, "F32"),
    (("ffn_gate_inp_shexp",), 2048, 1, "F32"),
    (("ffn_up_shexp", "ffn_gate_shexp"), 2048, 512, "Q8_0"),
    (("ffn_down_shexp",), 512, 2048, "Q8_0"),
)
RECURRENT = (
    (("attn_gate",), 2048, 4096, "Q8_0"),
    (("attn_qkv",), 2048, 8192, "Q8_0"),
    (("ssm_alpha", "ssm_beta"), 2048, 32, "Q8_0"),
    (("ssm_out",), 4096, 2048, "Q8_0"),
)
FULL = (
    (("attn_q",), 2048, 8192, "Q8_0"),
    (("attn_k", "attn_v"), 2048, 512, "Q8_0"),
    (("attn_output",), 4096, 2048, "Q8_0"),
)
EXPERT = (
    (("ffn_gate_exps", "ffn_up_exps"), 2048, 512, "Q4_K"),
    (("ffn_down_exps",), 512, 2048, "Q5_K"),
)


def geometry(model, kv_type):
    _require(model == MODEL and kv_type in ("F16", "F32"))
    fixed = tuple(
        ("+".join(names), n, Projection(i, j, len(names), fmt))
        for n, block in ((40, COMMON), (30, RECURRENT), (10, FULL))
        for names, i, j, fmt in block
    )
    routed = tuple(
        ("+".join(names), Projection(i, j, len(names), fmt, 256, 8))
        for names, i, j, fmt in EXPERT
    )
    spec = Stack(
        model,
        262144,
        40,
        fixed,
        routed,
        Attention(10, 16, 2, 256, kv_type, kv_type),
        Projection(2048, 248320, 1, "Q8_0"),
        Projection(2048, 248320, 1, "Q6_K"),
        4_639_232,
    )
    _require(spec.size() + OFFSET == SIZE)
    return spec


def certify(prefix_digest, metadata, table):
    """Check all tensor extents against an independently decoded pinned GGUF."""
    _require(
        prefix_digest == INDEX
        and type(metadata) is dict
        and type(table) is dict
        and len(table) == 733
    )
    expected = {
        "block_count": 40,
        "context_length": 262144,
        "embedding_length": 2048,
        "attention.head_count": 16,
        "attention.head_count_kv": 2,
        "expert_count": 256,
        "expert_used_count": 8,
        "attention.key_length": 256,
        "attention.value_length": 256,
        "expert_feed_forward_length": 512,
        "expert_shared_feed_forward_length": 512,
        "full_attention_interval": 4,
        "ssm.conv_kernel": 4,
        "ssm.inner_size": 4096,
    }
    _require(encode({k: metadata[k] for k in expected}) == encode(expected))
    primary = {
        "output.weight": ("Q6_K", [2048, 248320]),
        "token_embd.weight": ("Q8_0", [2048, 248320]),
    }
    rest = {"output_norm.weight": [2048]}
    for layer in range(40):
        key = f"blk.{layer}."
        full = (layer + 1) % 4 == 0
        for names, i, j, fmt in COMMON + EXPERT + (FULL if full else RECURRENT):
            for name in names:
                dims = [i] if j == 1 else [i, j]
                primary[key + name + ".weight"] = (
                    fmt,
                    dims + ([256] if name.endswith("_exps") else []),
                )
        for norm in ("attn_norm", "post_attention_norm"):
            rest[key + norm + ".weight"] = [2048]
        more = (
            {"attn_q_norm.weight": [256], "attn_k_norm.weight": [256]}
            if full
            else {
                "ssm_a": [32],
                "ssm_dt.bias": [32],
                "ssm_norm.weight": [128],
                "ssm_conv1d.weight": [4, 8192],
            }
        )
        rest.update({key + k: d for k, d in more.items()})
    _require(
        set(primary).isdisjoint(rest) and table.keys() == primary.keys() | rest.keys()
    )
    size = other = 0
    by_format = Counter()
    for name, (t, q, offset) in sorted(table.items(), key=lambda x: x[1][2]):
        _require(_nat(t) and t in FORMATS and _nat(offset) and offset == size)
        fmt = FORMATS[t]
        if name in primary:
            _require(encode(primary[name]) == encode((fmt, q)))
        else:
            _require(fmt == "F32" and encode(rest[name]) == encode(q))
        length = block_bytes(fmt, q[0])
        for n in q[1:]:
            length *= n
        size += length
        by_format[fmt] += length
        if name in rest:
            other += length
    spec = geometry(MODEL, "F16")
    _require(spec.size() == size and spec.other_bytes == other)
    return {
        "descriptors": INDEX,
        "gguf": MODEL,
        "end": OFFSET + size,
        "block_bytes": dict(by_format),
        "tensors": len(table),
        "primary": len(primary),
        "other_bytes": other,
        "spec": sha(encode(asdict(spec))),
    }


def nominal(machine):
    _require(
        type(machine) is dict
        and _key(machine.get("device_sha256"))
        and type(machine.get("gpu")) is str
    )
    device = machine["device_sha256"]
    bw = hardware.bandwidth_gb_s(machine["gpu"])
    return (
        ()
        if bw is None
        else (
            Rate(
                device,
                "dram",
                "bytes",
                "nominal",
                int(bw * 10**9),
                sha(encode([machine["gpu"], hardware.BANDWIDTH_GB_S])),
            ),
        )
    )


def segments(lengths):
    """Constant membership spans. Prefix length grows by one every decode."""
    _require(type(lengths) is tuple and 1 <= len(lengths) <= 4096)
    for row in lengths:
        _require(
            type(row) is tuple
            and len(row) == 2
            and all(_nat(v, 1) for v in row)
            and sum(row) - 1 <= 262144
        )
    yield 1, tuple((p, 0, False) for p, _ in lengths)
    cursor = 1
    for end in sorted({m for _, m in lengths if m > 1}):
        yield (
            end - cursor,
            tuple((1, p + cursor - 1, True) for p, m in lengths if m > cursor),
        )
        cursor = end


def wave(spec, machine, lengths):
    """Charge the exact integer sum for linearly growing causal contexts."""
    device = machine["device_sha256"]
    rates = nominal(machine)
    price_per_s = rates[0].per_s if rates else None
    workload = sha(encode(lengths))
    phases = []
    tokens = sum(m for _, m in lengths)
    attended = decode = output = 0
    peaks = []
    row = (
        spec.attention.layers
        * spec.attention.kv_heads
        * sum(
            block_bytes(x, spec.attention.head_dim)
            for x in (spec.attention.key_format, spec.attention.value_format)
        )
    )
    for steps, requests in segments(lengths):
        batch = Batch(spec.model, workload, requests)
        n = len(requests)
        first = price(spec, batch, logit_rows=n, device=device, rates=rates)
        p = first["profile"]
        # Additional positions touched in subsequent single-token steps.
        extra = n * steps * (steps - 1) // 2
        kv = p["attention"]
        attended += steps * kv["attended_positions"] + extra
        peak = kv["kv_storage_without_shared_prefix"] + (steps - 1) * row * n
        peaks.append(peak)
        output += steps * n
        decode += steps * batch.wire()["decode_tokens"]
        work = (
            steps * p["logical_ops"]
            + 4
            * spec.attention.layers
            * spec.attention.query_heads
            * spec.attention.head_dim
            * extra
        )
        traffic = [
            r["demand"]["dram"] * steps + extra * row
            for r in first["conditional_active_once"]
        ]
        phases.append(
            {
                "steps": steps,
                "width": n,
                "new": batch.tokens,
                "prefix": batch.wire()["incoming_kv_tokens"],
                "logical_ops": work,
                "active_expert_layers_per_step": p["active_expert_layers"],
                "active_bytes_per_step": p["weight_bytes"],
                "kv_growth_bytes": kv["write_bytes"] * steps,
                "cold_bytes": traffic,
                "dram_only_ns": None
                if not rates
                else [(v * 10**9 + price_per_s - 1) // price_per_s for v in traffic],
            }
        )
    _require(
        output == tokens
        and decode == tokens - len(lengths)
        and attended == sum((p + m - 1) * (p + m) // 2 for p, m in lengths)
    )
    return {
        "shape": workload,
        "width": len(lengths),
        "prompt": sum(p for p, _ in lengths),
        "outputs": tokens,
        "decode": decode,
        "private_kv_high_bytes": max(peaks),
        "positions": attended,
        "phases": phases,
    }


def panel(archive):
    """Use only the control shape after identity validation. No target timings."""
    scope = archive["scope"]
    machine = scope["hardware"]
    rates = nominal(machine)
    waves = {}
    stamps = []
    counts = Counter()
    for period in archive["rounds"]:
        controls = [a for a in period["arms"] if a["name"] == "A"]
        _require(len(controls) == 1)
        a = controls[0]
        kv = a["before"]["settings"]["kv_f32"]
        _require(
            type(kv) is bool
            and all(
                x[t]["settings"]["kv_f32"] is kv
                for x in period["arms"]
                for t in ("before", "after")
            )
        )
        spec = geometry(scope["gguf_sha256"], "F32" if kv else "F16")
        stamps.append(sha(encode(asdict(spec))))
        for k in ("copy_waves", "quality_waves"):
            for x in a["result"][k]:
                lengths = tuple(
                    sorted(
                        (r["prompt_tokens"], r["completion_tokens"])
                        for r in x["requests"]
                    )
                )
                _require(len(lengths) == x["width"])
                label = (
                    ("copy" if k == "copy_waves" else "mixed")
                    + str(len(lengths))
                    + "/"
                    + sha(encode(lengths))
                )
                if label not in waves:
                    waves[label] = wave(spec, machine, lengths)
                counts[label] += 1
    _require(len(stamps) == 2 and stamps[0] == stamps[1])
    return {
        "schema": "ironmule.qwen-wave-work/1",
        "spec": stamps[0],
        "model": spec.model,
        "device": machine["device_sha256"],
        "nominal_dram": asdict(rates[0]) if rates else None,
        "model_storage_bytes": spec.size(),
        "kv_assumption": spec.attention.key_format,
        "basis": "synchronous_no_reuse_across_steps",
        "unpriced": ["ssm_recurrence", "dequantization", "intermediates", "overlap"],
        "waves": waves,
        "occurrences": dict(counts),
        "measured_memory_bytes": None,
        "measured_gain": None,
        "hardware_maximum": False,
        "permission": False,
    }
