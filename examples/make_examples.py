#!/usr/bin/env python3
"""Generate synthetic before/after pairs and a manifest for renderdiff.

Nothing here is a real render. The "scene" is drawn with numpy: a sky gradient,
a sun, a ground plane with a perspective checker, some spheres and fine stripes.
Each B image applies one known change to A, so you can see how every metric and
view mode reacts to it.

    python examples/make_examples.py            # writes examples/out/
    renderdiff build examples/out/manifest.json -o examples/site
    open examples/site/index.html               # or just double-click it

The numbers under "stats" in the manifest are made up, to show where
performance figures from your own capture step would appear.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage

W, H = 960, 540


def scene(width: int = W, height: int = H, seed: int = 7) -> np.ndarray:
    """A synthetic test scene as float RGB in 0..1."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    u, v = x / width, y / height
    horizon = 0.52
    img = np.zeros((height, width, 3), np.float32)

    # Sky: vertical gradient plus soft cloud-like low-frequency noise.
    t = np.clip(v / horizon, 0, 1)[..., None]
    sky = (1 - t) * np.array([0.20, 0.42, 0.80], np.float32) + t * np.array([0.78, 0.86, 0.95], np.float32)
    clouds = ndimage.gaussian_filter(rng.standard_normal((height, width)).astype(np.float32), 18)
    clouds = np.clip(clouds / clouds.std() * 0.5, 0, 1)[..., None]
    sky = sky * (1 - 0.6 * clouds) + 0.6 * clouds
    sun = np.exp(-(((u - 0.78) * width / height) ** 2 + (v - 0.18) ** 2) / 0.002)[..., None]
    sky = np.clip(sky + sun * np.array([1.0, 0.9, 0.6], np.float32), 0, 1)

    # Ground: perspective checker that gets finer towards the horizon.
    depth = 1.0 / np.maximum(v - horizon, 1e-3)
    gx, gz = (u - 0.5) * depth * 1.2, depth * 0.35
    check = ((np.floor(gx * 4) + np.floor(gz * 4)) % 2).astype(np.float32)
    fog = np.clip((v - horizon) * 6, 0, 1)
    ground = (0.22 + 0.38 * check) * fog + 0.75 * (1 - fog)
    ground = ground[..., None] * np.array([0.85, 0.95, 0.80], np.float32)

    img[:] = np.where((v < horizon)[..., None], sky, ground)

    # Spheres with simple diffuse shading and a contact shadow.
    for cx, cy, r, col in ((0.25, 0.70, 0.11, (0.85, 0.25, 0.20)),
                           (0.55, 0.64, 0.08, (0.20, 0.55, 0.85)),
                           (0.80, 0.78, 0.14, (0.90, 0.75, 0.25))):
        dx, dy = (u - cx) * width / height, v - cy
        shadow = np.exp(-((dx * 0.9) ** 2 + ((dy - r) * 4) ** 2) / (r * r * 0.9))
        img *= (1 - 0.45 * shadow)[..., None]
        d2 = dx * dx + dy * dy
        inside = d2 < r * r
        nz = np.sqrt(np.clip(1 - d2 / (r * r), 0, 1))
        light = np.clip(0.25 + 0.75 * (nz * 0.7 - dx / r * 0.35 - dy / r * 0.6), 0.05, 1)
        spec = np.clip(nz * 0.75 - dx / r * 0.3 - dy / r * 0.55, 0, 1) ** 40
        shaded = light[..., None] * np.array(col, np.float32) + spec[..., None] * 0.8
        img = np.where(inside[..., None], shaded, img)

    # A panel of fine stripes: single-pixel detail that blur and resampling destroy.
    px0, px1, py0, py1 = int(0.04 * width), int(0.16 * width), int(0.08 * height), int(0.30 * height)
    stripes = ((x[py0:py1, px0:px1] + y[py0:py1, px0:px1] // 12) % 2)
    img[py0:py1, px0:px1] = (0.15 + 0.7 * stripes)[..., None]
    return np.clip(img, 0, 1)


def save(img: np.ndarray, path: str, **kwargs) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.clip(img * 255 + 0.5, 0, 255).astype(np.uint8)).save(path, **kwargs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("-o", "--out", default=os.path.join(here, "out"), help="output folder (default: examples/out)")
    args = ap.parse_args()
    out = args.out
    rng = np.random.default_rng(1)

    a = scene()
    save(a, os.path.join(out, "before", "scene.png"))

    def blur(img):
        return ndimage.gaussian_filter(img, (1.2, 1.2, 0))

    def noise(img):
        return np.clip(img + rng.normal(0, 0.03, img.shape).astype(np.float32), 0, 1)

    def shift(img):
        return np.roll(img, 2, axis=1)

    def brighter(img):
        return np.clip(img * 1.06 + 0.01, 0, 1)

    def shadow_change(img):
        # A local change: lighter contact shadows in the lower part only.
        out_img = img.copy()
        cut = int(0.6 * img.shape[0])
        out_img[cut:] = np.clip(out_img[cut:] ** 0.85, 0, 1)
        return out_img

    comparisons = []

    def add(cid, title, group, notes, b_img, b_label, stats=None, regions=None, ext="png", **save_kwargs):
        b_rel = "after/%s.%s" % (cid, ext)
        save(b_img, os.path.join(out, b_rel), **save_kwargs)
        c = {"id": cid, "title": title, "group": group, "notes": notes,
             "a": {"path": "before/scene.png", "label": "before"},
             "b": {"path": b_rel, "label": b_label}}
        if stats:
            c["stats"] = stats
        if regions:
            c["regions"] = regions
        comparisons.append(c)

    add("identical", "Identical", "Baseline", "The same image twice. Every metric should read as identical.",
        a, "after (no change)")
    add("blur", "Gaussian blur, sigma 1.2", "Filtering",
        "B is a blurred A. Fine detail gain drops well below 1; look at the stripe panel and the checker near the horizon.",
        blur(a), "blurred",
        stats={"Frame time": {"a": 16.4, "b": 13.1, "unit": "ms", "better": "lower"},
               "Blur pass": {"a": "off", "b": "on"}})
    add("noise", "Added noise, sigma 0.03", "Filtering",
        "B is A plus Gaussian noise. Fine detail gain rises above 1 and the difference is spread over all frequencies.",
        noise(a), "noisy",
        stats={"Samples per pixel": {"a": 64, "b": 8, "better": "higher"},
               "Frame time": {"a": 41.0, "b": 7.9, "unit": "ms", "better": "lower"}})
    add("shift", "Shifted 2 px to the right", "Geometry",
        "Same content, moved. PSNR and SSIM punish this heavily although nothing looks wrong on its own; flicker shows the jump.",
        shift(a), "shifted")
    add("brightness", "6 % brighter", "Colour",
        "A global exposure change. Structure is unchanged, so SSIM stays high while the mean difference is large.",
        brighter(a), "brighter")
    add("local", "Lighter shadows in the lower part", "Colour",
        "Only the ground changes. The named regions show that the sky is untouched.",
        shadow_change(a), "lighter shadows",
        regions={"sky": [0, 0, 1, 0.5], "ground": [0, 0.6, 1, 1]},
        stats={"Shadow cascades": {"a": 4, "b": 2}, "GPU time": {"a": 9.8, "b": 8.6, "unit": "ms", "better": "lower"},
               "Build": "synthetic example"})
    add("jpeg", "JPEG quality 30", "Encoding",
        "B is A saved as a low-quality JPEG. The blockiness table shows the 8 px grid.",
        a, "JPEG q30", ext="jpg", quality=30)
    half = np.asarray(Image.fromarray((a * 255 + 0.5).astype(np.uint8)).resize((W // 2, H // 2), Image.BILINEAR),
                      dtype=np.float32) / 255
    add("half-res", "Rendered at half resolution", "Encoding",
        "B is 480x270. renderdiff resizes it to A's size and says so; the metrics include the upscale.",
        half, "half resolution",
        stats={"Render scale": {"a": 1.0, "b": 0.5}, "GPU time": {"a": 9.8, "b": 3.4, "unit": "ms", "better": "lower"}})

    manifest = {
        "title": "renderdiff synthetic examples",
        "description": "Generated by examples/make_examples.py. Not real renders; the stats are made up.",
        "comparisons": comparisons,
    }
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print("wrote %d pairs and manifest.json to %s" % (len(comparisons), out))
    print("next: renderdiff build %s -o %s" % (os.path.join(out, "manifest.json"), os.path.join(here, "site")))


if __name__ == "__main__":
    main()
