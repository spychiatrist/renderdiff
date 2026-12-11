#!/usr/bin/env python3
"""Generate the example pairs and a manifest for renderdiff.

Three groups:

- Synthetic pairs. The "scene" is drawn with numpy: a sky gradient, a sun, a
  ground plane with a perspective checker, some spheres and fine stripes. Each
  B image applies one known change to A, so you can see how every metric and
  view mode reacts to it. Their "stats" are made up, to show where performance
  figures from your own capture step would appear.
- Path-traced pairs: a Cornell box with a window to the sea and a skylight,
  rendered with Mitsuba 3 by examples/render_cornell.py. That script is not run
  here (it needs Mitsuba and a few minutes); its PNGs and renders.json are
  committed in examples/renders/ and copied. Their render times are real.
- NVIDIA's FLIP sample pair, cropped, from examples/flip_attic/.

    python examples/make_examples.py            # writes examples/out/
    renderdiff build examples/out/manifest.json -o examples/site
    open examples/site/index.html               # or just double-click it
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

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


# Path-traced pairs: (id, title, B image, B label, notes). A is always the converged reference.
# The numbers in the notes were measured with renderdiff on the committed images.
RENDERED = [
    ("cornell-raster", "Path traced vs direct light + flat ambient", "cornell_direct_ambient", "direct + ambient",
     "B lights the room the way a raster renderer without global illumination would: exact direct light from the "
     "sun and sky, plus one flat ambient colour times albedo, fitted to the reference's average indirect light, "
     "instead of light bouncing between surfaces. The red and green walls no longer tint the white surfaces next "
     "to them, and the shading in the corners goes flat. Compare it with the 64 spp pair: PSNR is about the same "
     "(21.0 against 21.5 dB), SSIM much higher (0.91 against 0.29) and FLIP twice as high (0.29 against 0.13). "
     "The metrics disagree on which image is worse."),
    ("cornell-denoised", "16 spp, then Intel Open Image Denoise", "cornell_16spp_denoised", "16 spp denoised",
     "The 16 spp image after Intel Open Image Denoise, guided by albedo and normals: under 1.5 s of work instead of "
     "7.5 minutes. PSNR (38.8 dB) is 3 dB from the noise floor, and SSIM (0.966) is higher than the floor's 0.951: "
     "SSIM rates it closer to the reference than a second reference is, because it has no noise at all. FLIP "
     "(0.063) is 2.7 times the floor and higher than for 1024 spp, and fine detail gain drops to 0.70. Zoom into "
     "the window: the small waves on the sea are smoothed away, and the window has the lowest PSNR of the regions."),
    ("cornell-floor", "Two references, different seeds (the noise floor)", "cornell_reference_seed1",
     "reference, seed 1",
     "Two references with 16384 samples per pixel each and different random seeds. Neither is wrong: the "
     "difference is only the reference's own noise. Read the other path-traced pairs against these numbers "
     "(PSNR 41.9 dB, SSIM 0.951, FLIP 0.024). renderdiff reads them as very close, not identical, and does not "
     "subtract the floor from the other pairs."),
    ("cornell-1024spp", "1024 samples per pixel", "cornell_1024spp", "1024 spp",
     "1/16 of the reference's samples, 56 s instead of 7.5 minutes. At a glance it looks the same. The difference "
     "is fine grain, strongest on surfaces lit only by bounced light: the green wall region reads 35.3 dB, the "
     "window 39.2 dB."),
    ("cornell-256spp", "256 samples per pixel", "cornell_256spp", "256 spp",
     "Every 4x more samples halves the noise, about 6 dB of PSNR: 21.5 dB at 64 spp, 27.5 here, 33.2 at 1024. "
     "SSIM climbs much more slowly on the walls that are lit indirectly."),
    ("cornell-64spp", "64 samples per pixel", "cornell_64spp", "64 spp",
     "Grain everywhere that is lit indirectly. The sun patches and the window are cleaner, because direct light "
     "converges faster. Fine detail gain is 4.7: B has far more high-frequency energy than A, and here it is "
     "noise, not detail."),
    ("cornell-16spp", "16 samples per pixel", "cornell_16spp", "16 spp",
     "The input of the denoised pair, 1.2 s. SSIM is 0.16 overall and 0.05 on the green wall: on noise SSIM "
     "drops to almost nothing, even where the large-scale brightness is right (low-frequency gain 1.03)."),
    ("cornell-one-bounce", "One bounce of indirect light", "cornell_one_bounce", "one bounce",
     "Path traced with at most one bounce of indirect light (path depth 3 instead of 16). Light that bounces "
     "twice or more is missing, so everything lit indirectly is darker. The green wall loses most (FLIP 0.54 "
     "there, 0.13 in the window). Unlike the noise pairs, the large-scale contrast changes too (low-frequency "
     "gain 1.20)."),
]
CORNELL_REGIONS = {"window": [0.385, 0.285, 0.615, 0.535], "sun on floor": [0.465, 0.765, 0.84, 0.89],
                   "green wall": [0.735, 0.08, 1.0, 0.7]}
ATTIC_NOTES = ("NVIDIA's sample pair from the FLIP repository, cropped to the central 960x540: a path-traced attic "
               "against a noisier render of it. It looks alike at a glance, but PSNR is 17.1 dB, SSIM 0.39 and "
               "FLIP 0.18, and fine detail gain is 4.6: the noise is everywhere.")


def add_rendered(out: str, here: str, comparisons: list) -> None:
    """Copy the committed Mitsuba renders and the FLIP sample pair into out/ and add their comparisons."""
    src = os.path.join(here, "renders")
    with open(os.path.join(src, "renders.json"), encoding="utf-8") as f:
        meta = json.load(f)
    imgs = meta["images"]
    os.makedirs(os.path.join(out, "renders"), exist_ok=True)

    def copy(name: str) -> str:
        shutil.copyfile(os.path.join(src, name + ".png"), os.path.join(out, "renders", name + ".png"))
        return "renders/%s.png" % name

    ref = imgs["cornell_reference"]
    a_path = copy("cornell_reference")
    machine = meta.get("machine", "")
    for cid, title, b_name, b_label, notes in RENDERED:
        b = imgs[b_name]
        stats = {
            "Samples per pixel": {"a": ref["spp"], "b": b["spp"], "better": "higher"},
            "Render time": {"a": ref["seconds"], "b": b["seconds"], "unit": "s", "better": "lower"},
            "Max path depth": {"a": ref["max_depth"], "b": b["max_depth"]},
        }
        if "denoiser" in b:
            stats["Denoiser"] = {"a": "none", "b": "Intel OIDN, %.1f s" % b["denoise_seconds"]}
        if machine:
            stats["Machine"] = machine
        comparisons.append({"id": cid, "title": title, "group": "Path traced (Mitsuba 3)", "notes": notes,
                            "a": {"path": a_path, "label": "reference"},
                            "b": {"path": copy(b_name), "label": b_label},
                            "regions": CORNELL_REGIONS, "stats": stats})

    attic = os.path.join(here, "flip_attic")
    os.makedirs(os.path.join(out, "flip_attic"), exist_ok=True)
    for n in ("reference", "test"):
        shutil.copyfile(os.path.join(attic, n + ".png"), os.path.join(out, "flip_attic", n + ".png"))
    comparisons.append({"id": "flip-attic", "title": "NVIDIA's FLIP sample: attic", "group": "FLIP sample",
                        "notes": ATTIC_NOTES,
                        "a": {"path": "flip_attic/reference.png", "label": "reference"},
                        "b": {"path": "flip_attic/test.png", "label": "test"}})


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

    add_rendered(out, here, comparisons)

    manifest = {
        "title": "renderdiff examples",
        "description": ("Generated by examples/make_examples.py. The synthetic pairs are not real renders and "
                        "their stats are made up. The path-traced pairs are Mitsuba 3 renders with real render "
                        "times; the attic pair is NVIDIA's FLIP sample."),
        "comparisons": comparisons,
    }
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print("wrote %d pairs and manifest.json to %s" % (len(comparisons), out))
    print("next: renderdiff build %s -o %s" % (os.path.join(out, "manifest.json"), os.path.join(here, "site")))


if __name__ == "__main__":
    main()
