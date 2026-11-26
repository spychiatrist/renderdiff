"""Error maps: turn per-pixel error arrays into colour PNGs.

Three maps per comparison, all "dark = same, bright = different":
  diff   largest channel difference |B - A|, multiplied by DIFF_GAIN and clipped.
  ssim   (1 - SSIM) * SSIM_GAIN, clipped.
  flip   the FLIP error as is (0..1), when FLIP is available.
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np
from PIL import Image

DIFF_GAIN = 8.0
SSIM_GAIN = 2.0

# Ten evenly spaced stops approximating the "inferno" and "magma" colour maps
# (black, purple, red/orange, pale yellow). Interpolated linearly in between.
_STOPS = {
    "inferno": ["000004", "1b0c42", "4b0c6b", "781c6d", "a52c60", "cf4446", "ed6925", "fb9a06", "f7d03c", "fcffa4"],
    "magma": ["000004", "180f3e", "451077", "721f81", "9f2f7f", "cd4071", "f1605d", "fd9567", "fec98d", "fcfdbf"],
}


def _lut(name: str) -> np.ndarray:
    stops = np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in _STOPS[name]], dtype=np.float64)
    x = np.linspace(0, 1, 256)
    xp = np.linspace(0, 1, len(stops))
    return np.stack([np.interp(x, xp, stops[:, c]) for c in range(3)], axis=1).round().astype(np.uint8)


_LUTS = {name: _lut(name) for name in _STOPS}


def colorize(values: np.ndarray, cmap: str = "inferno") -> np.ndarray:
    """Map an array of 0..1 values to uint8 RGB."""
    idx = np.clip(np.nan_to_num(values) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return _LUTS[cmap][idx]


def write_maps(maps: Dict[str, Optional[np.ndarray]], out_dir: str) -> Dict[str, Dict[str, str]]:
    """Write the available maps as PNG into out_dir. Returns {kind: {"file", "legend"}}."""
    os.makedirs(out_dir, exist_ok=True)
    written: Dict[str, Dict[str, str]] = {}

    def save(kind: str, rgb: np.ndarray, legend: str) -> None:
        name = kind + ".png"
        Image.fromarray(rgb).save(os.path.join(out_dir, name), optimize=True)
        written[kind] = {"file": name, "legend": legend}

    if maps.get("flip") is not None:
        save("flip", colorize(maps["flip"], "magma"),
             "FLIP error per pixel, 0 (black) to 1 (pale yellow). Bright = a viewer would notice.")
    save("diff", colorize(maps["diff"] * DIFF_GAIN, "inferno"),
         "Absolute difference, largest channel, x%g. Black = same, pale yellow = %d/255 or more."
         % (DIFF_GAIN, round(255 / DIFF_GAIN)))
    if maps.get("ssim") is not None:
        save("ssim", colorize((1.0 - maps["ssim"]) * SSIM_GAIN, "inferno"),
             "1 - SSIM per pixel, x%g. Black = same structure, bright = structure changed." % SSIM_GAIN)
    return written
