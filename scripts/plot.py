"""Render the convergence figure from the committed benchmark using just Python."""

import json
from math import log10
from pathlib import Path

results = json.loads(Path("results/benchmark.json").read_text())["test"]["methods"]
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 342" width="880" height="342">',
    "<title>Mean pitch error by eigensolve budget on the held-out test set</title>",
    '<rect width="880" height="342" rx="16" fill="#151518"/>',
    '<g font-family="system-ui,sans-serif" font-size="15" fill="#c0bfc9">',
    '<text x="32" y="36" fill="#f6f4f0" font-size="18" font-weight="600">Mean pitch error in cents</text>',
    '<text x="848" y="36" text-anchor="end">1,024 drums  ·  Log scale  ·  Lower is better</text>',
]


def vertical(error):
    return 124 - 125 * log10(error)


for tick in [2, 1, 0.5, 0.2, 0.1, 0.05]:
    y = vertical(tick)
    svg.extend(
        [
            f'<path d="M86 {y}H654" stroke="#38383e"/>',
            f'<text x="68" y="{y + 5}" text-anchor="end">{tick}</text>',
        ]
    )
for step in range(5):
    svg.append(
        f'<text x="{86 + 142 * step}" y="306" text-anchor="middle">{(step + 1) * 3}</text>'
    )

for name, label, color, dy in [
    ("spectral", "Eigenear", "#b5aaff", -11),
    ("nearest", "Nearest neighbor", "#ff996b", 21),
]:
    values = [r["mean"] for r in results[name]["rms_cents_by_step"]]
    pts = [(86 + 142 * i, vertical(y)) for i, y in enumerate(values)]
    path = " ".join(f"{x},{y:.3f}" for x, y in pts)
    svg.append(
        f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="3"/>'
    )
    for x, y in pts:
        svg.append(
            f'<circle cx="{x}" cy="{y:.3f}" r="5" stroke="#151518" stroke-width="2" fill="{color}"/>'
        )
    svg.append(
        f'<text x="674" y="{pts[-1][1] + dy}" fill="{color}" font-size="16" font-weight="600">{label}</text>'
    )
    svg.append(
        f'<text x="674" y="{pts[-1][1] + dy + 21}" fill="{color}">{values[-1]:.3f} cents</text>'
    )

svg.extend(
    [
        '<text x="370" y="326" text-anchor="middle">Eigensolves per target</text>',
        "</g></svg>",
    ]
)
Path("results/convergence.svg").write_text("\n".join(svg) + "\n")
