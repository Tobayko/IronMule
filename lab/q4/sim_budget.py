"""Q4 time budget of one HTTP wave (2026-12-08): what each lever can bring, before any pod time is spent.

A wave at width w: the burst's gather, the prompt call(s), 31 decode steps (32 tokens a request; the first comes from
the prompt call), a small delivery tail. Components are taken from the traced runs of sessions 11/11b (US-NC-2,
Q4F8 + PK8) and checked against the measured untraced HTTP rates before any lever is applied. A lever is a change of
one component with its source. Width 1 is a sequence of 8 one-request waves of 230 tokens in all (GS2 MTP drafts),
modelled by its measured rate.

  python lab/q4/sim_budget.py
"""
from __future__ import annotations

TOKENS = {8: 256, 32: 1024}
# measured, s11b traced server on US-NC-2 (calls_pk8.txt) and its untraced rates (http_ironmule_q4f8_pk8.jsonl)
BASE = {
    8: {"gather": 8.0, "prompt": 147.7, "steps": 31, "step": 9.78, "gap": 0.30, "tail": 4.0, "measured": 529.8},
    32: {"gather": 10.0, "prompt": 486.0, "steps": 31, "step": 18.56, "gap": 0.82, "tail": 5.0, "measured": 888.8},
}
VLLM = {"US-NC-2 (s10)": {1: 173.2, 8: 577.1, 32: 1345.2}, "US-NE-1 (s9)": {1: 154.9, 8: 499.9, 32: 1217.1}}
IRONMULE_1 = {"US-NC-2 (s10)": 183.2, "US-NE-1 (s9)": 178.2}  # measured width-1 rates (s11b, s9)

# lever -> {width: (component, change in ms, or a factor if a float below 1 on 'prompt'/'step')}, and its evidence
LEVERS = {
    "L1 MoE ids counting sort (unsloth PR #264)": (
        {8: ("prompt", -2.0), 32: ("prompt", -9.0)},
        "mm_ids_helper 10.7 ms of the 6,576-row pass (s8 k32f5), O(n_experts*n_tokens) -> O(assignments), from 512 tokens"),
    "L2 one prompt pass for mixed lengths": (
        {8: ("prompt", -15.0), 32: ("prompt", -40.0)},
        "pass 1 (32x33 rows) 78 ms at 74 us/row against 58 us/row, plus a second graph build and host gap (s8)"),
    "L3 server step = engine step": (
        {8: ("step", 9.30 - 9.78), 32: ("step", 17.53 - 18.56)},
        "traced engine 17.53 / 9.30 ms against the server's 18.56 / 9.78 (s11b); cause not yet found"),
    "L3b server host gap = engine gap": (
        {8: ("gap", 0.13 - 0.30), 32: ("gap", 0.22 - 0.82)},
        "host time between calls, engine 0.13-0.22 ms against server 0.30-0.82 ms (s11)"),
    "L4 graph build overlapped with the previous pass": (
        {8: ("prompt", -5.0), 32: ("prompt", -13.0)},
        "7-13 ms graph build before a pass (s8 host timers)"),
    "L5 16-bit hyper-connection streams (quality gate)": (
        {8: ("prompt", -12.0), 32: ("prompt", -50.0)},
        "about 100 ms of bandwidth-bound f32 stream kernels a 6,576-row pass at half the bytes (playbook)"),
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
    sets = [
        ["L1 MoE ids counting sort (unsloth PR #264)"],
        ["L1 MoE ids counting sort (unsloth PR #264)", "L3 server step = engine step", "L3b server host gap = engine gap"],
        list(LEVERS)[:4] + ["L4 graph build overlapped with the previous pass"],
        list(LEVERS),
    ]
    for chosen in sets:
        r = apply(chosen)
        print("+".join(n.split()[0] for n in chosen))
        for host, v in VLLM.items():
            one = IRONMULE_1[host] / v[1]
            print(f"   vs vLLM {host}: 1: {one:.2f}x  8: {r[8] / v[8]:.2f}x  32: {r[32] / v[32]:.2f}x")
    need = {w: 1.10 * VLLM["US-NC-2 (s10)"][w] for w in (8, 32)}
    print()
    print("+10 % against vLLM on US-NC-2 needs a wave of "
          + ", ".join(f"{TOKENS[w] / need[w] * 1000:.0f} ms at {w}" for w in (8, 32))
          + f" (now {wave_ms(BASE[8]):.0f} / {wave_ms(BASE[32]):.0f} ms)")


if __name__ == "__main__":
    main()
