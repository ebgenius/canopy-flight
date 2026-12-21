"""Draw the measured top-down path from an evaluation directory as portable SVG."""

import csv
import sys
from pathlib import Path

import numpy as np

from canopy_flight.scene import HALF_GATE, Course


def plot(directory):
    course = Course.forest(int(np.random.default_rng(0).integers(2**31)))
    with (directory / "15-0-adapted.csv").open(encoding="utf-8") as file:
        track = list(csv.DictReader(file))

    def xy(x, y):
        return 50 + 15 * x, 210 - 15 * y

    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 396" font-family="system-ui,sans-serif">',
        "<title>Measured top view, YOPO flight with adapted 150 g carriage, seed 0</title>",
        '<rect width="1100" height="396" rx="14" fill="#102832"/>',
        '<text x="35" y="39" font-size="21" font-weight="600" fill="white">63 m course   /   top view</text>',
        '<text x="1065" y="38" text-anchor="end" font-size="16" fill="#83e9de">YOPO   ·   150 g carriage   ·   adapted   ·   seed 0</text>',
    ]
    for x in range(0, 64, 7):
        px, _ = xy(x, 0)
        items.append(
            f'<path d="M{px} 60V355" stroke="#26434b"/><text x="{px}" y="380" text-anchor="middle" fill="#adbec1" font-size="14">{x} m</text>'
        )
    for x, y, r in course.trees:
        px, py = xy(x, y)
        items.append(
            f'<circle cx="{px:.2f}" cy="{py:.2f}" r="{r * 15:.2f}" fill="#759b8b" stroke="#9bc5a8"/>'
        )
    for i, (x, y, _) in enumerate(course.gates, 1):
        px, py = xy(x, y)
        top = py - 15 * HALF_GATE
        bottom = py + 15 * HALF_GATE
        items.append(
            f'<path d="M{px} {top}V{bottom}" stroke="#ffb965" stroke-dasharray="4 3" stroke-width="2"/>'
        )
        for end in (top, bottom):
            items.append(f'<circle cx="{px}" cy="{end}" r="5" fill="#ffb965"/>')
        items.append(
            f'<text x="{px + 11}" y="{bottom + 5}" font-size="14" fill="#ffcb8d">G{i}</text>'
        )
    points = [xy(float(row["x"]), float(row["y"])) for row in track]
    polyline = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    items.append(f'<polyline points="{polyline}" fill="none" stroke="#56f3df" stroke-width="3.5"/>')
    for px, py in (points[0], points[-1]):
        items.append(f'<circle cx="{px}" cy="{py}" r="5" fill="white"/>')
    items.append("</svg>")
    (directory / "flight.svg").write_text("\n".join(items) + "\n", encoding="utf-8")


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
