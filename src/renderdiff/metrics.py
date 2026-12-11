"""Image comparison metrics for A/B render work.

Everything here compares two images of the same size, A (the reference, "before")
and B (the test, "after"). Images are 8-bit sRGB, loaded as float RGB in 0..1.

Per image and per region
------------------------
  psnr          RGB peak signal-to-noise ratio in dB, on sRGB code values.
                HIGHER is closer. Capped at 99 when the images are identical.
  ssim          Structural similarity on luma (Gaussian window, sigma 1.5).
                HIGHER is closer, 1 = identical.
  flip          Mean NVIDIA FLIP error (LDR). A perceptual difference estimate
                that models what a viewer notices when alternating the images.
                LOWER is closer, 0 = identical, 1 = maximal. Needs the optional
                ``flip-evaluator`` package; null when it is not installed.
  mae_255       Mean absolute difference per channel in 8-bit code values (0..255).
                LOWER is closer, 0 = identical.
  max_diff_255  Largest single-channel difference in 8-bit code values.
                LOWER is closer, 0 = identical.
  changed_pct   Percentage of pixels where any channel differs at all.
                LOWER is closer, 0 = identical.

Whole image only
----------------
  msssim        Multi-scale SSIM, 5 scales, Wang et al. 2003 weights.
                HIGHER is closer, 1 = identical. Less sensitive than SSIM to
                very fine differences, more to structure at larger scales.

Frequency (luma, Hann windowed, f in cycles per pixel, Nyquist = 0.5)
---------------------------------------------------------------------
  freq.gain[f]  sqrt(power_B(f) / power_A(f)), radially averaged.
                1 = same amount of detail at that scale. Below 1 at high f means
                B is blurrier or lost detail. Above 1 means B has added noise,
                aliasing, sharpening or block edges. CLOSER TO 1 is closer.
  freq_gain     The same ratio pooled into three bands: low (f < 1/16),
                mid (1/16 <= f < 1/4) and high (f >= 1/4, the finest detail).
  freq.err_power[f]
                Radially averaged power of (B - A): where in frequency the
                difference lives. LOWER is closer.
  bands[i]      Laplacian pyramid relative error per octave, finest first:
                RMS of the band difference divided by RMS of A's band.
                LOWER is closer, 0 = identical.

Blockiness
----------
  blockiness.a[P], blockiness.b[P]
                Strength of a periodic grid with period P pixels in the row and
                column gradient spectra, relative to neighbouring frequencies.
                About 1 = no periodic structure; clearly above 1 = a visible
                grid (P = 8 is the JPEG block grid; other periods show up with
                tiled, checkerboard or reduced-resolution rendering). Compare
                B against A: a scene can have its own periodic content.
                Only meaningful on lossless captures.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy import fft as sfft
from scipy import ndimage
from skimage.metrics import structural_similarity

PSNR_CAP = 99.0
BLOCK_PERIODS = (4, 8, 16, 32, 64)  # P = 2 sits at Nyquist and cannot be measured
WHOLE = "all"  # reserved region name: the whole image
FREQ_BINS = 64

Rect = Tuple[float, float, float, float]

# Machine- and human-readable description of every metric. Written into
# metrics.json and shown in the viewer, so the explanation travels with the numbers.
METRIC_INFO: Dict[str, Dict[str, Any]] = {
    "psnr": {
        "name": "PSNR", "unit": "dB", "better": "higher", "identical": PSNR_CAP,
        "description": "Peak signal-to-noise ratio on sRGB code values. Higher is closer. "
                       "Capped at 99 when the images are identical. Reacts to any numeric "
                       "difference, visible or not.",
    },
    "ssim": {
        "name": "SSIM", "unit": "", "better": "higher", "identical": 1.0,
        "description": "Structural similarity on luma, Gaussian window sigma 1.5. Higher is "
                       "closer, 1 = identical. Sensitive to changes in local structure and contrast.",
    },
    "msssim": {
        "name": "MS-SSIM", "unit": "", "better": "higher", "identical": 1.0,
        "description": "Multi-scale SSIM over 5 scales. Higher is closer, 1 = identical. "
                       "Weights structure at larger scales more than plain SSIM.",
    },
    "flip": {
        "name": "FLIP", "unit": "", "better": "lower", "identical": 0.0,
        "description": "Mean NVIDIA FLIP error (LDR): an estimate of the difference a viewer "
                       "notices when flipping between the images. Lower is closer, 0 = identical, "
                       "1 = maximal. Needs the optional flip-evaluator package.",
    },
    "mae_255": {
        "name": "Mean difference", "unit": "/255", "better": "lower", "identical": 0.0,
        "description": "Mean absolute difference per channel in 8-bit code values. Lower is closer.",
    },
    "max_diff_255": {
        "name": "Max difference", "unit": "/255", "better": "lower", "identical": 0.0,
        "description": "Largest single-channel difference in 8-bit code values. Lower is closer. "
                       "One bad pixel is enough to make this large.",
    },
    "changed_pct": {
        "name": "Changed pixels", "unit": "%", "better": "lower", "identical": 0.0,
        "description": "Percentage of pixels where any channel differs at all. Lower is closer. "
                       "Close to 100 for lossy (JPEG) input or any noise.",
    },
    "freq_gain_high": {
        "name": "Fine detail gain", "unit": "x", "better": "closer to 1", "identical": 1.0,
        "description": "Detail of B relative to A at the finest scales (0.25 to 0.5 cycles per "
                       "pixel). 1 = same. Below 1 = B is blurrier. Above 1 = B has more noise, "
                       "aliasing, sharpening or block edges.",
    },
    "freq_gain_mid": {
        "name": "Mid detail gain", "unit": "x", "better": "closer to 1", "identical": 1.0,
        "description": "Detail of B relative to A at medium scales (1/16 to 1/4 cycles per pixel). 1 = same.",
    },
    "freq_gain_low": {
        "name": "Coarse detail gain", "unit": "x", "better": "closer to 1", "identical": 1.0,
        "description": "Contrast of B relative to A at large scales (below 1/16 cycles per pixel). 1 = same.",
    },
    "bands": {
        "name": "Relative error per octave", "unit": "", "better": "lower", "identical": 0.0,
        "description": "Laplacian pyramid band RMS difference divided by A's band RMS, finest "
                       "octave first. Lower is closer.",
    },
    "blockiness": {
        "name": "Blockiness", "unit": "", "better": "B not above A", "identical": None,
        "description": "Strength of a periodic grid with period P pixels, relative to neighbouring "
                       "frequencies. About 1 = none. Compare B against A. Only meaningful on "
                       "lossless captures.",
    },
}

# Plain-language reading of a value. Rules of thumb, not standards: they depend
# on content, display and viewing distance. Level 0 = best, 4 = worst.
LEVEL_TEXT = ["looks identical", "very close", "small visible differences",
              "clearly different", "very different"]

# How each scalar metric is written in text output: the text summary and the
# threshold-rule messages share these, so a value reads the same everywhere.
FORMATS: Dict[str, str] = {
    "psnr": "%.2f dB", "ssim": "%.4f", "msssim": "%.4f", "flip": "%.4f", "mae_255": "%.2f /255",
    "max_diff_255": "%.0f /255", "changed_pct": "%.2f %%",
    "freq_gain_high": "%.3f x", "freq_gain_mid": "%.3f x", "freq_gain_low": "%.3f x",
}


def format_value(metric: str, value: Optional[float]) -> str:
    """A scalar metric in the units of its METRIC_INFO entry, or 'n/a' when missing."""
    if value is None:
        return "n/a"
    fmt = FORMATS.get(metric)
    return fmt % value if fmt else "%g" % value


_THRESHOLDS: Dict[str, Tuple[str, Sequence[float]]] = {
    "psnr": ("higher", (45.0, 38.0, 30.0, 22.0)),
    "ssim": ("higher", (0.998, 0.98, 0.92, 0.75)),
    "msssim": ("higher", (0.9995, 0.995, 0.97, 0.88)),
    "flip": ("lower", (0.01, 0.03, 0.08, 0.25)),
    "mae_255": ("lower", (0.5, 1.5, 4.0, 12.0)),
}


def reading(metric: str, value: Optional[float]) -> Optional[Dict[str, Any]]:
    """Plain-language reading of one metric value: {"level": 0..4, "text": "..."}.

    Returns None when the value is missing or the metric has no rule of thumb.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if metric in _THRESHOLDS:
        direction, cuts = _THRESHOLDS[metric]
        level = len(cuts)
        for i, cut in enumerate(cuts):
            if (value >= cut) if direction == "higher" else (value <= cut):
                level = i
                break
        return {"level": level, "text": LEVEL_TEXT[level]}
    if metric.startswith("freq_gain_"):
        what = {"freq_gain_high": "fine detail", "freq_gain_mid": "mid-scale detail",
                "freq_gain_low": "large-scale contrast"}[metric]
        if value < 0.5:
            return {"level": 3, "text": "B has much less %s (blurrier)" % what}
        if value < 0.9:
            return {"level": 2, "text": "B has less %s (blurrier)" % what}
        if value <= 1.1:
            return {"level": 0, "text": "same %s" % what}
        more = "noisier, sharper or aliased" if metric != "freq_gain_low" else "higher contrast"
        if value <= 2.0:
            return {"level": 2, "text": "B has more %s (%s)" % (what, more)}
        return {"level": 3, "text": "B has much more %s (%s)" % (what, more)}
    return None


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_image(path: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load an image as float32 RGB in 0..1. Returns (array HxWx3, info)."""
    with Image.open(path) as im:
        info = {"path": str(path), "size": [im.width, im.height], "format": im.format, "mode": im.mode}
        info["has_alpha"] = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return arr, info


def resize_to(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """Lanczos resize of a float RGB image to width x height."""
    lanczos = getattr(Image, "Resampling", Image).LANCZOS
    im8 = Image.fromarray(np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8))
    return np.asarray(im8.resize((width, height), lanczos), dtype=np.float32) / 255.0


def luma(img: np.ndarray) -> np.ndarray:
    return img @ np.array([0.2126, 0.7152, 0.0722], np.float32)


# ---------------------------------------------------------------------------
# Regions
# ---------------------------------------------------------------------------

def parse_region(text: str) -> Tuple[str, Rect]:
    """Parse 'name=x0,y0,x1,y1' (fractions of width and height, origin top left)."""
    if "=" not in text:
        raise ValueError("region must look like name=x0,y0,x1,y1, got %r" % text)
    name, _, nums = text.partition("=")
    try:
        vals = [float(v) for v in nums.split(",")]
    except ValueError:
        raise ValueError("region %r: coordinates must be numbers" % text)
    return name.strip(), check_rect(name.strip(), vals)


def check_rect(name: str, vals: Sequence[float]) -> Rect:
    if not name or name == WHOLE:
        raise ValueError("region name %r is not allowed (%r is reserved for the whole image)" % (name, WHOLE))
    if len(vals) != 4:
        raise ValueError("region %r needs four numbers x0,y0,x1,y1" % name)
    x0, y0, x1, y1 = (float(v) for v in vals)
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError("region %r: need 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1, got %s" % (name, list(vals)))
    return (x0, y0, x1, y1)


def normalize_regions(regions: Optional[Mapping[str, Sequence[float]]]) -> Dict[str, Rect]:
    return {str(n): check_rect(str(n), r) for n, r in (regions or {}).items()}


def _crop(arr: np.ndarray, rect: Rect) -> np.ndarray:
    h, w = arr.shape[:2]
    x0, y0, x1, y1 = rect
    c0, r0 = min(int(x0 * w), w - 1), min(int(y0 * h), h - 1)
    c1, r1 = max(int(round(x1 * w)), c0 + 1), max(int(round(y1 * h)), r0 + 1)
    return arr[r0:r1, c0:c1]


# ---------------------------------------------------------------------------
# Individual metrics
# ---------------------------------------------------------------------------

def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0:
        return PSNR_CAP
    return float(min(PSNR_CAP, 10.0 * math.log10(1.0 / mse)))


def ssim_map(a: np.ndarray, b: np.ndarray) -> Tuple[Optional[float], Optional[np.ndarray]]:
    """Mean SSIM and the per-pixel SSIM map (luma). (None, None) if the image is under 11 px."""
    if min(a.shape[:2]) < 11:
        return None, None
    s, m = structural_similarity(luma(a), luma(b), data_range=1.0, gaussian_weights=True,
                                 sigma=1.5, use_sample_covariance=False, full=True)
    return float(s), np.asarray(m, dtype=np.float32)


def msssim(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    """5-scale MS-SSIM on luma. Uses fewer scales on small images; None under 16 px."""
    w = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])
    x, y = luma(a).astype(np.float64), luma(b).astype(np.float64)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    vals: List[float] = []
    for i in range(5):
        if min(x.shape) < 16:
            break
        mu_x, mu_y = ndimage.gaussian_filter(x, 1.5), ndimage.gaussian_filter(y, 1.5)
        sxx = ndimage.gaussian_filter(x * x, 1.5) - mu_x ** 2
        syy = ndimage.gaussian_filter(y * y, 1.5) - mu_y ** 2
        sxy = ndimage.gaussian_filter(x * y, 1.5) - mu_x * mu_y
        cs = float(np.mean((2 * sxy + c2) / (sxx + syy + c2)))
        lum = float(np.mean((2 * mu_x * mu_y + c1) / (mu_x ** 2 + mu_y ** 2 + c1)))
        vals.append(max(cs, 1e-6))
        last_lum = lum
        x = ndimage.zoom(ndimage.uniform_filter(x, 2), 0.5, order=0)
        y = ndimage.zoom(ndimage.uniform_filter(y, 2), 0.5, order=0)
    if not vals:
        return None
    vals[-1] = max(vals[-1] * last_lum, 1e-6)  # luminance term at the coarsest scale used
    ww = w[:len(vals)] / w[:len(vals)].sum()
    return float(min(1.0, np.prod(np.array(vals) ** ww)))


def flip_available() -> bool:
    try:
        import flip_evaluator  # noqa: F401
        return True
    except Exception:
        return False


FLIP_INSTALL_HINT = 'FLIP not computed: the optional flip-evaluator package is not installed (pip install "renderdiff[flip]").'


def flip(a: np.ndarray, b: np.ndarray) -> Tuple[Optional[float], Optional[np.ndarray], Optional[str]]:
    """NVIDIA FLIP (LDR) through the flip-evaluator package.

    Returns (mean, map, note). mean and map are None when FLIP could not be
    computed, and note says why.
    """
    try:
        import flip_evaluator as fe
    except Exception:
        return None, None, FLIP_INSTALL_HINT
    try:
        fmap, mean, _ = fe.evaluate(np.ascontiguousarray(a, dtype=np.float32),
                                    np.ascontiguousarray(b, dtype=np.float32), "LDR",
                                    inputsRGB=True, applyMagma=False, computeMeanError=True)
        fmap = np.asarray(fmap, dtype=np.float32)
        if fmap.ndim == 3:
            fmap = fmap[..., 0]
        return float(mean), fmap, None
    except Exception as e:  # keep the other metrics if FLIP fails on this pair
        return None, None, "FLIP not computed: flip-evaluator failed (%s)." % e


def _power(img2d: np.ndarray) -> np.ndarray:
    h, w = img2d.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    F = sfft.rfft2((img2d - img2d.mean()).astype(np.float32) * win)
    return (F.real.astype(np.float64) ** 2) + (F.imag.astype(np.float64) ** 2)


def spectra(a: np.ndarray, b: np.ndarray, nbins: int = FREQ_BINS) -> Optional[Dict[str, Any]]:
    """Radially averaged power spectra and the B/A gain. None for images under 16 px."""
    la, lb = luma(a), luma(b)
    h, w = la.shape
    if min(h, w) < 16:
        return None
    r = np.sqrt(sfft.fftfreq(h)[:, None] ** 2 + sfft.rfftfreq(w)[None, :] ** 2)
    pa, pb, pe = _power(la), _power(lb), _power(lb - la)
    # Power below this is numerical dust (a difference far under one 8-bit step).
    floor = 1e-9 * h * w
    edges = np.linspace(0, 0.5, nbins + 1)
    idx = np.digitize(r.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < nbins)
    cnt = np.maximum(np.bincount(idx[ok], minlength=nbins), 1)

    def radial(p: np.ndarray) -> np.ndarray:
        return np.bincount(idx[ok], p.ravel()[ok], nbins) / cnt

    ra, rb, re = radial(pa), radial(pb), radial(pe)
    gain = np.sqrt((rb + floor) / (ra + floor))

    def pooled(lo: float, hi: float) -> float:
        m = (r >= lo) & (r < hi) & (r > 0)
        n = max(int(m.sum()), 1)
        return float(math.sqrt((pb[m].sum() / n + floor) / (pa[m].sum() / n + floor)))

    return {
        "f": ((edges[:-1] + edges[1:]) / 2).tolist(),
        "gain": gain.tolist(),
        "a_power": ra.tolist(),
        "b_power": rb.tolist(),
        "err_power": re.tolist(),
        "pooled": {"low": pooled(0.0, 1 / 16), "mid": pooled(1 / 16, 0.25), "high": pooled(0.25, 9.0)},
    }


def band_errors(a: np.ndarray, b: np.ndarray, levels: int = 6) -> List[float]:
    """Laplacian pyramid relative error per octave, finest (0.25..0.5 cycles/px) first."""
    x, y = luma(a).astype(np.float64), luma(b).astype(np.float64)
    out: List[float] = []
    for _ in range(levels):
        if min(x.shape) < 4:
            break
        gx, gy = ndimage.gaussian_filter(x, 1.0), ndimage.gaussian_filter(y, 1.0)
        bx, by = x - gx, y - gy
        out.append(float(np.sqrt(np.mean((by - bx) ** 2)) / max(np.sqrt(np.mean(bx ** 2)), 1e-6)))
        x, y = gx[::2, ::2], gy[::2, ::2]
    return out


def blockiness(img: np.ndarray, periods: Sequence[int] = BLOCK_PERIODS) -> Dict[str, Optional[float]]:
    """Periodic-grid detector on the gradient spectra (worst of rows and columns)."""
    l = luma(img).astype(np.float64)
    res: Dict[str, Optional[float]] = {}
    for P in periods:
        best: Optional[float] = None
        for axis in (1, 0):
            if l.shape[axis] < 4 * P:
                continue
            g = np.abs(np.diff(l, axis=axis))
            prof = g.mean(axis=0 if axis == 1 else 1)
            prof = prof - prof.mean()
            S = np.abs(np.fft.rfft(prof * np.hanning(len(prof)))) ** 2
            n = len(prof)
            ratios = []
            for k in range(1, P // 2 + 1):  # harmonics k/P below Nyquist
                bin_ = int(round(k * n / P))
                if bin_ < 7 or bin_ >= len(S) - 7:
                    continue
                nb = np.r_[S[bin_ - 6:bin_ - 1], S[bin_ + 2:bin_ + 7]]
                ratios.append(S[bin_ - 1:bin_ + 2].max() / max(float(np.median(nb)), 1e-20))
            if ratios:
                v = float(np.median(ratios))
                best = v if best is None else max(best, v)
        res[str(P)] = best
    return res


# ---------------------------------------------------------------------------
# Full comparison
# ---------------------------------------------------------------------------

def _region_metrics(a: np.ndarray, b: np.ndarray, rect: Rect, smap: Optional[np.ndarray],
                    fmap: Optional[np.ndarray]) -> Dict[str, Any]:
    ra, rb = _crop(a, rect), _crop(b, rect)
    d = np.abs(ra - rb)
    return {
        "rect": list(rect),
        "pixels": [int(ra.shape[1]), int(ra.shape[0])],
        "psnr": psnr(ra, rb),
        "ssim": None if smap is None else float(_crop(smap, rect).mean()),
        "flip": None if fmap is None else float(_crop(fmap, rect).mean()),
        "mae_255": float(d.mean() * 255.0),
        "max_diff_255": float(d.max() * 255.0),
        "changed_pct": float((d.max(axis=2) > 0.5 / 255.0).mean() * 100.0),
    }


def compare_arrays(a: np.ndarray, b: np.ndarray, regions: Optional[Mapping[str, Sequence[float]]] = None,
                   use_flip: bool = True) -> Tuple[Dict[str, Any], Dict[str, Optional[np.ndarray]]]:
    """Compare two float RGB images of identical shape.

    Returns (metrics, maps). ``metrics`` is a JSON-friendly dict (see the module
    docstring for every field). ``maps`` holds per-pixel arrays: "diff" (largest
    channel difference, 0..1), "ssim" (SSIM map, 1 = same) and "flip" (FLIP
    error, 0 = same), the last two possibly None.
    """
    if a.shape != b.shape:
        raise ValueError("size mismatch %s vs %s: resize first (compare_files does this)" % (a.shape, b.shape))
    rects: Dict[str, Rect] = {WHOLE: (0.0, 0.0, 1.0, 1.0)}
    rects.update(normalize_regions(regions))

    s_all, smap = ssim_map(a, b)
    if use_flip:
        f_mean, fmap, f_note = flip(a, b)
    else:
        f_mean, fmap, f_note = None, None, "FLIP not computed: disabled with --no-flip."

    m: Dict[str, Any] = {
        "size": [int(a.shape[1]), int(a.shape[0])],
        "identical": bool(np.array_equal(a, b)),
        "regions": {name: _region_metrics(a, b, rect, smap, fmap) for name, rect in rects.items()},
        "msssim": msssim(a, b),
        "flip_available": fmap is not None,
        "flip_note": f_note,
    }
    whole = m["regions"][WHOLE]
    if s_all is not None:
        whole["ssim"] = s_all
    if f_mean is not None:
        whole["flip"] = f_mean

    sp = spectra(a, b)
    if sp is not None:
        m["freq_gain"] = sp.pop("pooled")
        m["freq"] = sp
    else:
        m["freq_gain"] = {"low": None, "mid": None, "high": None}
        m["freq"] = None
    m["bands"] = band_errors(a, b)
    m["blockiness"] = {"a": blockiness(a), "b": blockiness(b)}

    values = headline_values(m)
    m["readings"] = {k: reading(k, v) for k, v in values.items() if reading(k, v) is not None}
    # One plain-language verdict per region: from FLIP when available, otherwise from PSNR.
    for r in m["regions"].values():
        vm = "flip" if r.get("flip") is not None else "psnr"
        r["verdict"] = dict(reading(vm, r[vm]), metric=vm)
    m["verdict"] = whole["verdict"]

    maps = {"diff": np.abs(b - a).max(axis=2), "ssim": smap, "flip": fmap}
    return m, maps


def headline_values(m: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    """The whole-image scalar metrics of a comparison, flat, keyed like METRIC_INFO."""
    whole = m["regions"][WHOLE]
    fg = m.get("freq_gain") or {}
    return {
        "psnr": whole.get("psnr"),
        "ssim": whole.get("ssim"),
        "msssim": m.get("msssim"),
        "flip": whole.get("flip"),
        "mae_255": whole.get("mae_255"),
        "max_diff_255": whole.get("max_diff_255"),
        "changed_pct": whole.get("changed_pct"),
        "freq_gain_high": fg.get("high"),
        "freq_gain_mid": fg.get("mid"),
        "freq_gain_low": fg.get("low"),
    }


def compare_files(a_path: str, b_path: str, regions: Optional[Mapping[str, Sequence[float]]] = None,
                  use_flip: bool = True) -> Dict[str, Any]:
    """Load two image files and compare them. B is resized to A's size if they differ.

    Returns a dict with "metrics", "maps", the arrays "a" and "b" as compared,
    the file infos "a_info" and "b_info", and "notes": plain-text remarks about
    anything that was adjusted (resize, ignored alpha, lossy input).
    """
    a, a_info = load_image(a_path)
    b, b_info = load_image(b_path)
    notes: List[str] = []
    resized_from = None
    if a.shape != b.shape:
        resized_from = list(b_info["size"])
        b = resize_to(b, a.shape[1], a.shape[0])
        note = "B was %dx%d and was resized to A's %dx%d (Lanczos) before comparing" % (
            resized_from[0], resized_from[1], a.shape[1], a.shape[0])
        aspect_a, aspect_b = a.shape[1] / a.shape[0], resized_from[0] / resized_from[1]
        if abs(aspect_a - aspect_b) / aspect_a > 0.01:
            note += "; the aspect ratios differ, so B is stretched"
        notes.append(note + ". Every metric includes the resampling.")
    for side, info in (("A", a_info), ("B", b_info)):
        if info["has_alpha"]:
            notes.append("%s has an alpha channel, which is ignored." % side)
        if info["format"] == "JPEG":
            notes.append("%s is a JPEG: compression artefacts are part of what is measured." % side)
    metrics, maps = compare_arrays(a, b, regions, use_flip)
    metrics["resized_b_from"] = resized_from
    return {"metrics": metrics, "maps": maps, "a": a, "b": b, "a_info": a_info, "b_info": b_info, "notes": notes}


def json_clean(o: Any) -> Any:
    """Replace NaN and infinity with None, and numpy scalars with Python ones, for strict JSON."""
    if isinstance(o, (np.floating, np.integer)):
        o = o.item()
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, Mapping):
        return {str(k): json_clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return json_clean(o.tolist())
    return o
