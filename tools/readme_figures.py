"""Generate the README's two compact charts from the same qualified HTTP trial."""

from __future__ import annotations

import json
import math
from pathlib import Path

SOURCE = Path("lab/portable_gpu/results/rtx-a6000-before-35b-20261222.json")
ORDERS = ("Original first", "G1 first")
# Labels are part of the SVG so each chart can stand alone on a narrow screen.
METRICS = {
    "output_tps": ("throughput", "Throughput", "Output tokens/s · higher is better"),
    "ttft_p50_ms": ("ttft", "Time to first token", "Median ms · lower is better"),
}


def _measurements(study: dict) -> list[dict]:
    first = study["trials"][0]
    if not (
        study["model"] == "Qwen3.5-35B-A3B Q4_K_M"
        and study["hardware"]["gpu"] == "NVIDIA RTX A6000"
        and study["orders"] == ["A,B,AA", "B,A,AA"]
        and study["columns"] == ["A", "B", "AA"]
        and study["qualified_generations"] == 1
        and study["matched_vllm"] is False
        and first["parent"] == "original"
        and first["status"] == "passed"
        and first["correct"] == 636
        and not first["reasons"]
        and len(first["measurements"]) == len(ORDERS)
    ):
        raise ValueError("Review the README against the current 35B service evidence")
    return [order["mixed"] for order in first["measurements"]]


def _chart(metric: str, measurements: list[dict], dark: bool) -> str:
    rate = metric == "output_tps"
    _, title, subtitle = METRICS[metric]
    rows = []
    for order, values in zip(ORDERS, measurements, strict=True):
        a, b, aa = values[metric]  # Column order stays fixed even when B runs first.
        if not all(
            type(x) in (int, float) and math.isfinite(x) and x > 0 for x in (a, b, aa)
        ):
            raise ValueError(f"Invalid {metric} in {order}")
        control = max(a, aa) if rate else min(a, aa)
        rows.append((order, control, b))

    # Bars start at zero and use a single scale for both orders of each metric.
    scale = 185 / max(max(a, b) for _, a, b in rows)
    if dark:
        paper, ink, muted, line, base = (
            "#06282f",
            "#fff4d9",
            "#b6cfd0",
            "#28474b",
            "#7d9da2",
        )
        accent, bar = ("#6ce3c6", "#2ec4a4") if rate else ("#ffae79", "#ff8c51")
    else:
        paper, ink, muted, line, base = (
            "#f4f9f8",
            "#062b31",
            "#405c61",
            "#cddfdf",
            "#81969b",
        )
        accent, bar = ("#006754", "#008675") if rate else ("#a83705", "#d65312")

    parts = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" width="380" height="286" '
            'viewBox="0 0 380 286" role="img" aria-labelledby="title description">'
        ),
        f'<title id="title">{title} · RTX A6000 · Qwen3.5-35B-A3B Q4_K_M</title>',
        (
            f'<desc id="description">{subtitle}. Mixed requests. Each order compares G1 '
            "with the stronger of two original controls.</desc>"
        ),
        f'<rect x=".5" y=".5" width="379" height="285" rx="14" fill="{paper}" stroke="{line}"/>',
        '<g font-family="Arial, Helvetica, sans-serif" font-size="15">',
        f'<text x="20" y="33" fill="{ink}" font-size="22" font-weight="700">{title}</text>',
        f'<text x="20" y="56" fill="{muted}">{subtitle}</text>',
        # The ridgeline echoes the banner. It occupies only the title margin.
        f'<circle cx="337" cy="27" r="10" fill="{bar}"/>',
        f'<path d="M280 60 308 31 330 51 347 36 366 60Z" fill="{line}"/>',
        f'<path d="M293 60 321 36 338 51 348 44 366 60Z" fill="{bar}"/>',
        f'<path d="M323 60 348 44 366 60Z" fill="{accent}"/>',
    ]
    for i, (order, control, candidate) in enumerate(rows):
        y = 73 + 101 * i
        change = f"{candidate / control - 1:+.1%}".replace("-", "−")
        parts += [
            f'<path d="M20 {y}h340" stroke="{line}"/>',
            f'<text x="20" y="{y + 25}" font-weight="700" fill="{ink}">{order}</text>',
            (
                f'<text x="360" y="{y + 26}" text-anchor="end" font-size="18" '
                f'font-weight="700" fill="{accent}">{change}</text>'
            ),
        ]
        for label, amount, shade, color, weight, pos in (
            ("Original", control, base, muted, 400, y + 52),
            ("G1", candidate, bar, ink, 700, y + 79),
        ):
            parts += [
                f'<text x="20" y="{pos}" font-weight="{weight}" fill="{color}">{label}</text>',
                f'<rect x="94" y="{pos - 12}" width="{amount * scale:.2f}" height="13" rx="3" fill="{shade}"/>',
                (
                    f'<text x="360" y="{pos}" text-anchor="end" font-size="16" '
                    f'font-weight="{weight}" fill="{color}">{amount:.2f}</text>'
                ),
            ]
    return "\n".join([*parts, "</g>", "</svg>", ""])


def render(root: Path, destination: Path, theme: str) -> list[dict]:
    study = json.loads((root / SOURCE).read_bytes())
    measurements = _measurements(study)
    manifest = []
    for metric, (slug, _, _) in METRICS.items():
        name = f"mixed-{slug}{'-dark' if theme == 'dark' else ''}.svg"
        (destination / name).write_text(
            _chart(metric, measurements, theme == "dark"), encoding="utf-8"
        )
        manifest.append(
            {
                "figure": f"docs/assets/{name}",
                "sources": [SOURCE.as_posix()],
                "device": study["hardware"]["gpu"],
                "models": [study["model"]],
                "theme": theme,
                "samples": "18 mixed HTTP requests, both run orders, two controls per order",
            }
        )
    return manifest
