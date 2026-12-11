#!/usr/bin/env python3
"""Render the path-traced example pairs: a Cornell box with a window and a skylight.

The room is the classic Cornell box (red left wall, green right wall, two white
blocks), made deeper and closed behind the camera. All light comes from outside:
a sun and sky (Mitsuba's `sunsky` emitter) through a window in the back wall,
which looks out over open water to the horizon, and through a skylight in the
ceiling. Every image is rendered with Mitsuba 3 from the same scene, camera and
tonemap, so a pair differs only in how the light was computed.

This script is NOT run by CI: it needs Mitsuba 3, Intel Open Image Denoise and
about 20 minutes on an Apple M1 Max. Its output, examples/renders/*.png and
renders.json, is committed and copied by make_examples.py. Linear renders are
cached in .tmp/cornell-hdr, keyed by the scene, so a re-run only redoes what changed.

    uv venv -p 3.12 .venv-mitsuba && uv pip install -p .venv-mitsuba/bin/python mitsuba numpy pillow
    brew install open-image-denoise     # or a release from https://github.com/RenderKit/oidn
    .venv-mitsuba/bin/python examples/render_cornell.py            # full quality, examples/renders/
    .venv-mitsuba/bin/python examples/render_cornell.py --preview  # 256 spp, .tmp/cornell-preview/

On Apple silicon the `metal_ad_rgb` variant uses the GPU; elsewhere the script
falls back to `cuda_ad_rgb`, `llvm_ad_rgb`, then `scalar_rgb`.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import platform
import shutil
import subprocess
import time

import numpy as np
from PIL import Image

import mitsuba as mi

for _variant in ("metal_ad_rgb", "cuda_ad_rgb", "llvm_ad_rgb", "scalar_rgb"):
    try:
        mi.set_variant(_variant)
        break
    except Exception:  # variant not built or backend unavailable
        continue

T = mi.ScalarTransform4f
W, H = 960, 540

# Red and green as in Mitsuba 3's mi.cornell_box(); a neutral off-white instead of its pinkish white.
WHITE = (0.80, 0.78, 0.75)
GREEN = (0.105421, 0.37798, 0.076425)
RED = (0.570068, 0.0430135, 0.0443706)

# Room bounds (metres, y up, camera looks down -z).
X0, X1, Y0, Y1, Z0, Z1 = -1.5, 1.5, -1.0, 1.0, -1.0, 4.0
WIN = (-0.75, 0.75, -0.30, 0.60)      # window in the back wall: x0, x1, y0, y1
SKY = (-0.50, 0.50, -0.75, 0.25)      # skylight in the ceiling: x0, x1, z0, z1
WALL = 0.15                            # wall thickness at the openings

SUN_ELEVATION, SUN_AZIMUTH = 38.0, 32.0   # degrees; azimuth from -z towards -x
# A stone quay at water level in front of the house. Sunlight that the water
# reflects towards the window would come from the first few metres of water;
# the quay takes their place, so the room gets diffuse bounce light from the
# quay instead of sun glints that a path tracer resolves only very slowly. It is
# too close to the wall to be seen through the window from the camera.
QUAY = 8.0


def sun_direction() -> list:
    """World-space direction towards the sun (beyond the back wall, to the left)."""
    e, a = math.radians(SUN_ELEVATION), math.radians(SUN_AZIMUTH)
    return [-math.sin(a) * math.cos(e), math.sin(e), -math.cos(a) * math.cos(e)]


def rect(center, u, v, bsdf) -> dict:
    """A rectangle spanning center +- u +- v; it faces along u x v."""
    c, u, v = (np.asarray(t, float) for t in (center, u, v))
    n = np.cross(u, v)
    n = n / np.linalg.norm(n)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = u, v, n, c
    return {"type": "rectangle", "to_world": T(m.tolist()), "bsdf": bsdf}


def box(center, size, angle_deg, bsdf) -> dict:
    return {"type": "cube", "bsdf": bsdf,
            "to_world": T().translate(list(center)) @ T().rotate([0, 1, 0], angle_deg) @ T().scale([s / 2 for s in size])}


def diffuse(rgb) -> dict:
    return {"type": "diffuse", "reflectance": {"type": "rgb", "value": list(rgb)}}


def wall_with_hole(axis_pts, hole, make) -> list:
    """Four rectangles around a hole. axis_pts = (a0, a1, b0, b1) wall extent, hole = (a0, a1, b0, b1)."""
    a0, a1, b0, b1 = axis_pts
    h0, h1, k0, k1 = hole
    parts = []
    for (p0, p1, q0, q1) in ((a0, a1, b0, k0), (a0, a1, k1, b1), (a0, h0, k0, k1), (h1, a1, k0, k1)):
        parts.append(make((p0 + p1) / 2, (q0 + q1) / 2, (p1 - p0) / 2, (q1 - q0) / 2))
    return parts


def water_normals(size: int = 512, seed: int = 3, steepness: float = 0.3) -> np.ndarray:
    """A tileable tangent-space normal map of small wind waves (sum of integer-frequency sines).

    steepness scales the slopes: at 0.3 the facets tilt about 3 degrees (median), 10 at most,
    a calm sea. Steeper waves reflect the sun into the room from water beyond the quay and
    into the camera as glitter, both of which a path tracer resolves only very slowly."""
    rng = np.random.default_rng(seed)
    v, u = np.mgrid[0:size, 0:size].astype(np.float64) / size
    dhdu = np.zeros_like(u)
    dhdv = np.zeros_like(u)
    for _ in range(48):
        k = rng.integers(1, 24)
        theta = rng.normal(0.0, 0.5)            # waves mostly travel along one wind direction
        kx, ky = int(round(k * math.cos(theta))), int(round(k * math.sin(theta)))
        if kx == 0 and ky == 0:
            continue
        amp = 0.02 / (kx * kx + ky * ky) ** 0.75
        ph = 2 * math.pi * (kx * u + ky * v) + rng.uniform(0, 2 * math.pi)
        dhdu += amp * 2 * math.pi * kx * np.cos(ph)
        dhdv += amp * 2 * math.pi * ky * np.cos(ph)
    n = np.stack([-steepness * dhdu, -steepness * dhdv, np.ones_like(u)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return (n * 0.5 + 0.5).astype(np.float32)


def scene_dict(integrator: dict, spp: int) -> dict:
    white, red, green = diffuse(WHITE), diffuse(RED), diffuse(GREEN)
    d = {
        "type": "scene",
        "integrator": integrator,
        "sensor": {
            "type": "perspective", "fov_axis": "y", "fov": 44.0,
            "to_world": T().look_at(origin=[0.0, 0.22, 3.6], target=[0.0, -0.18, -1.0], up=[0, 1, 0]),
            # A box filter keeps every sample inside its own pixel, so noise stays per pixel, which is
            # what denoisers such as OIDN expect (a wider filter spreads it into blotches they keep).
            "film": {"type": "hdrfilm", "width": W, "height": H, "pixel_format": "rgb", "rfilter": {"type": "box"}},
            "sampler": {"type": "independent", "sample_count": spp},
        },
        "sky": {"type": "sunsky", "sun_direction": sun_direction(), "turbidity": 3.0,
                "to_world": T().rotate([1, 0, 0], -90)},   # the emitter is z-up; the scene is y-up
        # Room: floor, front wall (behind the camera), side walls.
        "floor": rect([0, Y0, (Z0 + Z1) / 2], [(X1 - X0) / 2, 0, 0], [0, 0, -(Z1 - Z0) / 2], white),
        "front": rect([0, 0, Z1], [(X1 - X0) / 2, 0, 0], [0, -(Y1 - Y0) / 2, 0], white),
        "left": rect([X0, 0, (Z0 + Z1) / 2], [0, 0, -(Z1 - Z0) / 2], [0, (Y1 - Y0) / 2, 0], red),
        "right": rect([X1, 0, (Z0 + Z1) / 2], [0, 0, (Z1 - Z0) / 2], [0, (Y1 - Y0) / 2, 0], green),
        # Blocks.
        "tall": box([-0.78, Y0 + 0.6, 0.1], [0.6, 1.2, 0.6], -18.0, white),
        "short": box([-0.62, Y0 + 0.3, 1.45], [0.6, 0.6, 0.6], 24.0, white),
    }
    # Back wall with the window, facing +z.
    for i, r in enumerate(wall_with_hole((X0, X1, Y0, Y1), WIN, lambda a, b, ha, hb:
                                         rect([a, b, Z0], [ha, 0, 0], [0, hb, 0], white))):
        d["back%d" % i] = r
    # Ceiling with the skylight, facing -y.
    for i, r in enumerate(wall_with_hole((X0, X1, Z0, Z1), SKY, lambda a, c, ha, hc:
                                         rect([a, Y1, c], [ha, 0, 0], [0, 0, hc], white))):
        d["ceil%d" % i] = r
    # Window reveals (the wall's thickness) and a cross mullion.
    wx0, wx1, wy0, wy1 = WIN
    zc = Z0 - WALL / 2
    d["rev_l"] = rect([wx0, (wy0 + wy1) / 2, zc], [0, 0, -WALL / 2], [0, (wy1 - wy0) / 2, 0], white)
    d["rev_r"] = rect([wx1, (wy0 + wy1) / 2, zc], [0, 0, WALL / 2], [0, (wy1 - wy0) / 2, 0], white)
    d["rev_b"] = rect([0, wy0, zc], [(wx1 - wx0) / 2, 0, 0], [0, 0, -WALL / 2], white)
    d["rev_t"] = rect([0, wy1, zc], [(wx1 - wx0) / 2, 0, 0], [0, 0, WALL / 2], white)
    d["mullion_v"] = box([0, (wy0 + wy1) / 2, zc], [0.04, wy1 - wy0, 0.06], 0, white)
    d["mullion_h"] = box([0, wy0 + 0.6 * (wy1 - wy0), zc], [wx1 - wx0, 0.04, 0.06], 0, white)
    # Skylight shaft (ceiling thickness).
    sx0, sx1, sz0, sz1 = SKY
    yc = Y1 + WALL / 2
    d["shaft_l"] = rect([sx0, yc, (sz0 + sz1) / 2], [0, 0, -(sz1 - sz0) / 2], [0, WALL / 2, 0], white)
    d["shaft_r"] = rect([sx1, yc, (sz0 + sz1) / 2], [0, 0, (sz1 - sz0) / 2], [0, WALL / 2, 0], white)
    d["shaft_f"] = rect([0, yc, sz0], [(sx1 - sx0) / 2, 0, 0], [0, WALL / 2, 0], white)
    d["shaft_b"] = rect([0, yc, sz1], [-(sx1 - sx0) / 2, 0, 0], [0, WALL / 2, 0], white)
    # Outside: open water to the horizon over a dark sea floor.
    d["water"] = {
        "type": "rectangle",
        "to_world": T().translate([0, -1.6, -1000.0]) @ T().rotate([1, 0, 0], -90) @ T().scale(998.0),
        "bsdf": {"type": "normalmap",
                 "normalmap": {"type": "bitmap", "bitmap": mi.Bitmap(water_normals()), "raw": True,
                               "filter_type": "bilinear", "wrap_mode": "repeat",
                               "to_uv": T().scale([500.0, 500.0, 1.0])},
                 "bsdf": {"type": "dielectric", "int_ior": 1.333}},
    }
    if QUAY > 0:
        d["quay"] = {"type": "rectangle", "bsdf": diffuse((0.36, 0.34, 0.31)),
                     "to_world": T().translate([0, -1.59, Z0 - QUAY / 2]) @ T().rotate([1, 0, 0], -90)
                     @ T().scale([30.0, QUAY / 2, 1.0])}
    d["seabed"] = {"type": "rectangle", "bsdf": diffuse((0.01, 0.035, 0.045)),
                   "to_world": T().translate([0, -8.0, -1000.0]) @ T().rotate([1, 0, 0], -90) @ T().scale(1000.0)}
    return d


AOVS = "alb:albedo,nn:sh_normal,dd:depth"   # channels 3-5, 6-8, 9 after RGB


def render(integrator: dict, checkpoints, seed: int, pass_spp: int = 32, aov: bool = False):
    """Progressive render: average independent passes of pass_spp samples each.

    Returns {spp: (image, seconds)} for every spp in checkpoints, where image is
    H x W x C float32 linear radiance (+ AOV channels if aov) and seconds is the
    wall time to reach that many samples, scene loading and kernel compilation included.
    """
    checkpoints = sorted(checkpoints)
    integ = {"type": "aov", "aovs": AOVS, "img": integrator} if aov else integrator
    t0 = time.time()
    scene = mi.load_dict(scene_dict(integ, pass_spp))
    acc, done, out, i = None, 0, {}, 0
    for target in checkpoints:
        while done < target:
            n = min(pass_spp, target - done)   # passes never overshoot a checkpoint
            img = np.array(mi.render(scene, spp=n, seed=seed * 1000003 + i), dtype=np.float64) * n
            acc = img if acc is None else acc + img
            done, i = done + n, i + 1
        out[target] = ((acc / done).astype(np.float32), time.time() - t0)
    return out


_SCENE_KEY = None


def scene_key() -> str:
    """Changes whenever the scene does, so cached renders are never stale. Computed once per
    run: it reads the source file, which may be edited while a long render is going."""
    global _SCENE_KEY
    if _SCENE_KEY is not None:
        return _SCENE_KEY
    src = inspect.getsource(scene_dict) + inspect.getsource(water_normals) + repr(
        (WHITE, GREEN, RED, X0, X1, Y0, Y1, Z0, Z1, WIN, SKY, WALL, SUN_ELEVATION, SUN_AZIMUTH, QUAY, W, H, AOVS))
    _SCENE_KEY = hashlib.sha1(src.encode()).hexdigest()[:10]
    return _SCENE_KEY


def cached(cache: str, name: str, fn):
    """Load {spp: (image, seconds)} from cache/name.npz, or compute and store it."""
    path = os.path.join(cache, "%s-%s.npz" % (name, scene_key()))
    if os.path.exists(path):
        z = np.load(path)
        return {int(k[4:]): (z[k], float(z["sec_" + k[4:]])) for k in z.files if k.startswith("img_")}
    res = fn()
    os.makedirs(cache, exist_ok=True)
    np.savez(path, **{"img_%d" % k: v[0] for k, v in res.items()}, **{"sec_%d" % k: v[1] for k, v in res.items()})
    return res


def write_pfm(path: str, img: np.ndarray) -> None:
    h, w = img.shape[:2]
    with open(path, "wb") as f:
        f.write(b"PF\n%d %d\n-1.0\n" % (w, h))                      # -1: little-endian
        f.write(np.ascontiguousarray(img[::-1, :, :3], "<f4").tobytes())  # PFM rows run bottom to top


def read_pfm(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        kind = f.readline().strip()
        w, h = (int(v) for v in f.readline().split())
        scale = float(f.readline())
        data = np.frombuffer(f.read(), "<f4" if scale < 0 else ">f4")
    return data.reshape(h, w, 3 if kind == b"PF" else 1)[::-1].astype(np.float32)


def oidn_denoise(rgb: np.ndarray, albedo: np.ndarray, normal: np.ndarray, work: str) -> np.ndarray:
    """Denoise linear HDR radiance with Intel Open Image Denoise's `oidnDenoise` tool (RT filter,
    high quality), using albedo and normals as guides. Install: `brew install open-image-denoise`
    or a release from https://github.com/RenderKit/oidn."""
    exe = shutil.which("oidnDenoise")
    if not exe:
        raise SystemExit("oidnDenoise not found: install Intel Open Image Denoise (brew install open-image-denoise)")
    os.makedirs(work, exist_ok=True)
    names = {k: os.path.join(work, k + ".pfm") for k in ("color", "albedo", "normal", "out")}
    write_pfm(names["color"], rgb)
    write_pfm(names["albedo"], albedo)
    write_pfm(names["normal"], normal)
    subprocess.run([exe, "-f", "RT", "-q", "high", "--hdr", names["color"], "--alb", names["albedo"],
                    "--nrm", names["normal"], "-o", names["out"]], check=True, capture_output=True)
    return read_pfm(names["out"])


EXPOSURE = 9.0


def tonemap(rgb: np.ndarray, exposure: float = None) -> np.ndarray:
    """Fixed exposure, the ACES filmic fit by Krzysztof Narkowicz, then the sRGB transfer function."""
    x = np.maximum(rgb[..., :3] * (EXPOSURE if exposure is None else exposure), 0)
    x = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def save_png(img01: np.ndarray, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.clip(img01 * 255 + 0.5, 0, 255).astype(np.uint8)).save(path, optimize=True)


def machine() -> str:
    """CPU name, plus the GPU backend in use, for the render-time stats."""
    name = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            name = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, check=True).stdout.strip() or name
        except (OSError, subprocess.CalledProcessError):
            pass
    backend = {"metal": "Metal GPU", "cuda": "CUDA GPU", "llvm": "CPU (LLVM)", "scalar": "CPU (scalar)"}
    return "%s, %s" % (name, backend.get(mi.variant().split("_")[0], mi.variant()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--preview", action="store_true", help="one 256 spp render, to check the scene quickly")
    ap.add_argument("--out", default=None,
                    help="output folder (default examples/renders, or .tmp/cornell-preview with --preview)")
    ap.add_argument("--exposure", type=float, default=None)
    ap.add_argument("--ref-spp", type=int, default=16384, help="samples per pixel of the reference (default 16384)")
    ap.add_argument("--cache", default=os.path.join(here, "..", ".tmp", "cornell-hdr"),
                    help="where linear renders are cached between runs (default .tmp/cornell-hdr)")
    args = ap.parse_args()
    if args.out is None:
        args.out = os.path.join(here, "..", ".tmp", "cornell-preview") if args.preview else os.path.join(here, "renders")
    global EXPOSURE
    if args.exposure:
        EXPOSURE = args.exposure
    t0 = time.time()
    path = {"type": "path", "max_depth": 16}
    if args.preview:
        img = render(path, [256], seed=0)[256][0]
        save_png(tonemap(img), os.path.join(args.out, "preview.png"))
        lum = img[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        print("preview %.1fs  mean %.3f  p50 %.3f  p99 %.3f  max %.1f  variant %s"
              % (time.time() - t0, lum.mean(), np.median(lum), np.percentile(lum, 99), lum.max(), mi.variant()))
        return

    R = args.ref_spp
    log = lambda msg: print("%6.0fs  %s" % (time.time() - t0, msg), flush=True)
    ref0 = cached(args.cache, "ref_s0_%d" % R, lambda: render(path, [R // 4, R], seed=0, pass_spp=64))
    log("reference, seed 0")
    ref1 = cached(args.cache, "ref_s1_%d" % R, lambda: render(path, [R // 4, R], seed=1, pass_spp=64))
    log("reference, seed 1")
    prog = cached(args.cache, "progressive", lambda: render(path, [4, 16, 64, 256, 1024], seed=3, pass_spp=64, aov=True))
    log("progressive 4..1024 spp")
    direct = cached(args.cache, "direct", lambda: render({"type": "path", "max_depth": 2}, [1024], seed=2, aov=True))
    log("direct light only")
    bounce = cached(args.cache, "one_bounce_%d" % (R // 4),
                    lambda: render({"type": "path", "max_depth": 3}, [R // 4], seed=4))
    log("one indirect bounce")

    ref, ref_sec = ref0[R]
    meta = {"renderer": "Mitsuba %s, variant %s" % (mi.__version__, mi.variant()), "machine": machine(), "size": [W, H],
            "exposure": EXPOSURE, "tonemap": "ACES fit (Narkowicz) + sRGB", "images": {}}

    def out(name, img, **info):
        save_png(tonemap(img), os.path.join(args.out, name + ".png"))
        meta["images"][name] = info

    out("cornell_reference", ref, spp=R, seconds=round(ref_sec, 1), max_depth=16, seed=0)
    out("cornell_reference_seed1", ref1[R][0], spp=R, seconds=round(ref1[R][1], 1), max_depth=16, seed=1)
    for spp, (img, sec) in sorted(prog.items()):
        if spp >= 16:
            out("cornell_%dspp" % spp, img[..., :3], spp=spp, seconds=round(sec, 1), max_depth=16, seed=3)

    # Raster-style approximation: direct light (exact shadows from the sun and sky)
    # plus one flat ambient colour times albedo, fitted by least squares to the
    # reference's indirect light, on interior surfaces only. No bounce light.
    d_img, d_sec = direct[1024]
    rgb, alb, depth = d_img[..., :3], d_img[..., 3:6], d_img[..., 9]
    interior = (depth < 20.0) & (alb.sum(-1) > 0)
    indirect = (ref[..., :3] - rgb)[interior]
    k = (alb[interior] * indirect).sum(0) / (alb[interior] ** 2).sum(0)
    raster = rgb + np.where(interior[..., None], alb * k, 0)
    out("cornell_direct_ambient", raster, spp=1024, seconds=round(d_sec, 1), max_depth=2, seed=2,
        ambient=[round(float(v), 4) for v in k])

    p16, p16_sec = prog[16]
    t1 = time.time()
    den = oidn_denoise(p16[..., :3], p16[..., 3:6], p16[..., 6:9], os.path.join(args.cache, "oidn"))
    out("cornell_16spp_denoised", den, spp=16, seconds=round(p16_sec, 1),
        denoise_seconds=round(time.time() - t1, 1), denoiser="Intel Open Image Denoise (oidnDenoise, RT, high)",
        max_depth=16, seed=3)
    b_img, b_sec = bounce[R // 4]
    out("cornell_one_bounce", b_img, spp=R // 4, seconds=round(b_sec, 1), max_depth=3, seed=4)

    with open(os.path.join(args.out, "renders.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    log("wrote %d images and renders.json to %s" % (len(meta["images"]), args.out))


if __name__ == "__main__":
    main()
