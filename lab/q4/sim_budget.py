"""Q4 time budget of one HTTP wave (2026-12-08): what each lever can bring, before any pod time is spent.

A wave at width w: the burst's gather, the prompt call(s), 31 decode steps (32 tokens a request; the first comes from
the prompt call), a small delivery tail. Components are taken from the traced runs of session 13 (US-NC-1,
Q4F8 + PK8 + Q4U2) and checked against the measured untraced HTTP rates before any lever is applied. A lever is a change of
one component with its source. Width 1 is a sequence of 8 one-request waves of 230 tokens in all (GS2 MTP drafts),
modelled by its measured rate.

  python lab/q4/sim_budget.py
"""
from __future__ import annotations

TOKENS = {8: 256, 32: 1024}
# s13 (US-NC-1, Q4F8 + PK8 + Q4U2, QS1 default server): host gap and call from the traced server (calls_agent.txt);
# the prompt component is what is left of the measured untraced wave (http_summary.txt) after gather, steps and tail
BASE = {
    8: {"gather": 8.0, "prompt": 157.0, "steps": 31, "step": 9.75, "gap": 0.30, "tail": 4.0, "measured": 532.77},
    32: {"gather": 10.0, "prompt": 527.0, "steps": 31, "step": 18.43, "gap": 0.64, "tail": 5.0, "measured": 903.33},
}
VLLM = {"US-NC-1 (s13)": {1: 176.54, 8: 581.7, 32: 1216.92}, "US-NE-1 (s9)": {1: 154.9, 8: 499.9, 32: 1217.1}}
IRONMULE_1 = {"US-NC-1 (s13)": 185.07, "US-NE-1 (s9)": 178.2}  # measured width-1 rates

# lever -> {width: (component, change in ms)}, and its evidence; a 'step' change is the mean over the 31 steps
LEVERS = {
    # s20 (2026-12-10): K1-K3 measured. K2's step cost is the experts and the model's own QSA indexer; Q4G1/Q4G2 kept
    # the graphs (K1, K3) and gained nothing (+0.2 / -0.6 %): the scheduler's split and allocation remain. Kept here
    # with their measured effect, zero.
    "K1 KV-256: graph for 512 cells kept (no rebuild at the crossing)": (
        {8: ("step", 0.0), 32: ("step", 0.0)},
        "the crossing step costs 4.5-7 ms more than its neighbours, llama_decode 10-17 ms (s13 kv256_steps.txt)"),
    "K2 KV-256: no per-step penalty after the crossing": (
        {8: ("step", 0.0), 32: ("step", 0.0)},
        "server steps after the crossing +0.45-0.63 ms (8) / +0.48-0.91 ms (32), 24 of 31 steps (s13)"),
    "K3 first step without a graph rebuild": (
        {8: ("step", 0.0), 32: ("step", 0.0)},
        "first step 12.6-13.0 / 21.0-21.9 ms against 9.5 / 18.0 (s13)"),
    "L2 one prompt pass for mixed lengths": (
        {8: ("prompt", -15.0), 32: ("prompt", -40.0)},
        "pass 1 (32x33 rows) 78 ms at 74 us/row against 58 us/row, plus a second graph build and host gap (s8)"),
    "L3b server host gap = engine gap": (
        {8: ("gap", 0.10 - 0.30), 32: ("gap", 0.16 - 0.64)},
        "host time between calls, engine 0.10 / 0.16 ms against server 0.30 / 0.64 ms (s13)"),
    "L4 graph build overlapped with the previous pass": (
        {8: ("prompt", -5.0), 32: ("prompt", -13.0)},
        "7-13 ms graph build before a pass (s8 host timers)"),
    "L5 16-bit hyper-connection streams (quality gate)": (
        {8: ("prompt", -12.0), 32: ("prompt", -50.0)},
        "about 100 ms of bandwidth-bound f32 stream kernels a 6,576-row pass at half the bytes (playbook)"),
    "L6 chunked GDN prefill (tensor cores; llama.cpp #26001, PrismML #387)": (
        {8: ("prompt", -4.0), 32: ("prompt", -16.0)},
        "gdn_single 21.4 ms of the 369 ms 32-request pass (s13 k32.txt); PrismML reports 850 -> 210 ms at 16k tokens"),
    # L7 (2026-12-10, estimate): MXFP4_MOE weights (experts MXFP4, the rest Q8_0; requantized from ggml-org's Q8_0).
    # llama.cpp 0c602eb runs MXFP4 matmuls on Blackwell's block-scaled FP4 tensor cores, W4A4 by default
    # (mmq.cu ggml_cuda_mmq_get_prec_src1); s13's 32-request pass: mul_mat_q 144 ms + quantize_mmq 20 of 369. Assumed:
    # those at about half (-24 % of the pass), the decode step's expert reads 20-25 % fewer bytes (about 26 GB
    # against 33). Output-changing: the quality gate decides, not this estimate.
    "L7 MXFP4_MOE weights on FP4 tensor cores (quality gate)": (
        {8: ("prompt", 0.0), 32: ("prompt", 0.0)},  # s21 measured: prompt pass 0.45 against 0.46 s
        "mul_mat_q 144 + quantize_mmq 20 ms of the 369 ms pass at about half (s13 k32.txt; mmq.cu W4A4 path)"),
    # L8 (s22 probe, 2026-12-10): FP8 E4M3 expert GEMMs batched over 256 experts at 238 rows run 0.91 ms a layer on
    # the card (cublasLt, 422 TFLOPS) against MMQ's 3.6. Assumed for a grouped FP8 MoE GEMM with the token sort,
    # activation quantization and scatter: 1.5 ms a layer, so 144 -> 60 ms of the 369 ms pass (-23 %). Needs FP8
    # expert weights resident beside the Q4_K ones for decode (about 32 GB more) and the quality gate.
    "L8 grouped FP8 MoE GEMM in the prompt pass (quality gate)": (
        {8: ("prompt", -0.23 * 157.0), 32: ("prompt", -0.23 * 527.0)},
        "s22 probe: 0.91 ms a layer FP8 batched against 3.6 MMQ; 1.5 assumed with sort, quantize and scatter"),
    "L7b MXFP4_MOE: decode step": (
        {8: ("step", -0.2), 32: ("step", +6.0)},  # s21 measured: 9.9-10.0 / 24.7-25.2 against 10.1-10.2 / 18.8-19.1 ms
        "expert matmuls 2.2 ms (8, mmvq) and 7.3 + 1.4 fixup ms (32, mmq) of the step, 20-25 % fewer bytes or FP4 mma"),
}


def wave_ms(c: dict) -> float:
    return c["gather"] + c["prompt"] + c["steps"] * (c["step"] + c["gap"]) + c["tail"]


def apply(levers: list[str]) -> dict[int, float]:
    """Projected rates, calibrated: each width's model rate is scaled to the measured rate before any lever."""
    out = {}
    for w, base in BASE.items():
        c = dict(base)
        for name in levers:
            comp, delta = LEVERS[name][0][w]
            c[comp] += delta
        calibration = base["measured"] / (TOKENS[w] / wave_ms(base) * 1000)
        out[w] = TOKENS[w] / wave_ms(c) * 1000 * calibration
    return out


def main() -> None:
    print("check: the model against the measured untraced rates (tok/s)")
    for w, c in BASE.items():
        print(f"  width {w}: model {TOKENS[w] / wave_ms(c) * 1000:.1f}, measured {c['measured']}")
    print()
    for name, (_, why) in LEVERS.items():
        r = apply([name])
        print(f"{name}: 8 -> {r[8]:.0f}, 32 -> {r[32]:.0f} tok/s   [{why}]")
    print()
    k = [n for n in LEVERS if n.startswith("K")]
    l7 = ["L7 MXFP4_MOE weights on FP4 tensor cores (quality gate)", "L7b MXFP4_MOE: decode step"]
    l8 = ["L8 grouped FP8 MoE GEMM in the prompt pass (quality gate)"]
    rest = ["L2 one prompt pass for mixed lengths", "L4 graph build overlapped with the previous pass",
            "L5 16-bit hyper-connection streams (quality gate)", "L6 chunked GDN prefill (tensor cores; llama.cpp #26001, PrismML #387)"]
    sets = [l8, l8 + rest, l7, l7 + ["L2 one prompt pass for mixed lengths", "L4 graph build overlapped with the previous pass",
                      "L5 16-bit hyper-connection streams (quality gate)", "L6 chunked GDN prefill (tensor cores; llama.cpp #26001, PrismML #387)"],
            k, k + ["L3b server host gap = engine gap"], k + ["L3b server host gap = engine gap", "L2 one prompt pass for mixed lengths", "L4 graph build overlapped with the previous pass"], list(LEVERS)]
    for chosen in sets:
        r = apply(chosen)
        print("+".join(n.split()[0] for n in chosen))
        for host, v in VLLM.items():
            one = IRONMULE_1[host] / v[1]
            print(f"   vs vLLM {host}: 1: {one:.2f}x  8: {r[8] / v[8]:.2f}x  32: {r[32] / v[32]:.2f}x")
    need = {w: 1.10 * VLLM["US-NC-1 (s13)"][w] for w in (8, 32)}
    print()
    print("+10 % against vLLM on US-NC-1 needs a wave of "
          + ", ".join(f"{TOKENS[w] / need[w] * 1000:.0f} ms at {w}" for w in (8, 32))
          + f" (now {wave_ms(BASE[8]):.0f} / {wave_ms(BASE[32]):.0f} ms)")


if __name__ == "__main__":
    main()
