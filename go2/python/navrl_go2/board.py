"""Drawings of the markers of a dock, in their true size, to print at 100 %.

python3 -m navrl_go2.board config/mission_example.yaml out/      # out/marker_0.svg, ...
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .marker import Marker, _dictionary, marker_image
from .mission import dock_config, load


def drawing(dictionary: str, m: Marker, page=(210.0, 297.0)) -> str:
    """SVG page [mm] with one marker in the middle. The marker needs a white margin of at least one of its squares."""
    n = _dictionary(dictionary).markerSize + 2
    img = marker_image(dictionary, m.id, n)
    size, w, h = 1000 * m.size, *page
    if size * (1 + 2 / n) > w:
        w = h = size * (1 + 4 / n)
    x0, y0, q = (w - size) / 2, (h - size) / 2, size / n
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}mm" height="{h}mm" viewBox="0 0 {w} {h}">',
           f'<rect width="{w}" height="{h}" fill="white"/>', f'<rect x="{x0}" y="{y0}" width="{size}" height="{size}" fill="black"/>']
    out += [f'<rect x="{x0 + j * q:.4f}" y="{y0 + i * q:.4f}" width="{q + 0.02:.4f}" height="{q + 0.02:.4f}" fill="white"/>' for i, j in np.argwhere(img > 127)]
    out.append(f'<text x="{w / 2}" y="{h - 4}" font-size="4" text-anchor="middle" fill="#888">{dictionary} {m.id}: black square {size:.0f} mm, '
               f'centre {1000 * m.z:.0f} mm above the floor, this side up</text></svg>')
    return "\n".join(out)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    cfg, out = dock_config(load(sys.argv[1]).get("dock")), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for m in cfg.markers:
        path = out / f"marker_{m.id}.svg"
        path.write_text(drawing(cfg.dictionary, m))
        print(path)


if __name__ == "__main__":
    main()
