# renderdiff

An A/B render comparison viewer, built to be used alongside AI coding agents.

[![The viewer on the generated example set: swipe, zoom, FLIP and difference maps, regions, A/B toggle](docs/demo.gif)](https://spychiatrist.github.io/renderdiff/#blur)

**[Live demo](https://spychiatrist.github.io/renderdiff/#blur)**: the same viewer in your browser.
The GIF shows the synthetic example pairs. The live demo also has path-traced pairs (a Cornell
box rendered with Mitsuba 3) and NVIDIA's FLIP sample pair; see the example set under Quick start.

## What it is

You change something in a renderer: a shader, a quality setting, an upscaler, a culling
rule. You capture the same views before and after. renderdiff takes those image pairs and
produces two things from one run:

- `metrics.json`, with every number, for the agent (or a script) to read.
- A static web page, for a person to look at: side by side, swipe, flicker, error maps,
  synced zoom and pan, and the numbers in a table with a plain-language reading.

The intended loop is: the agent makes a change, captures before and after, runs
`renderdiff`, reads `metrics.json`, and reports. The person opens the page and checks
with their own eyes. The numbers narrow down where to look; they do not replace looking.

renderdiff does not capture images and does not measure performance. It compares image
files you give it, and it can show performance numbers you pass in (frame time, GPU time,
draw calls, anything) next to the pictures.

## What you get

For every pair:

- PSNR, SSIM, MS-SSIM, mean and maximum difference, percentage of changed pixels.
- FLIP, NVIDIA's perceptual difference metric, when the optional package is installed.
- A frequency analysis: is B blurrier or noisier than A, and at which detail size.
- A block pattern detector (JPEG-style grids, tiled or reduced-resolution artefacts).
- The same metrics for named rectangles of the image, if you define any.
- Error maps: absolute difference, SSIM, and FLIP when available.

The page shows the images at the top and the numbers below them. These screenshots are
from two of the path-traced example pairs; click one to open that pair in the live demo.

**Error maps and regions.** A converged path trace (A) against direct light plus a flat
ambient term (B), with the FLIP map over B and three regions outlined. The map is dark
where light comes straight from the sun and sky (the window, the sun patch on the floor)
and bright where bounced light is missing: the boxes, the floor in front of them, the
corners.

[![Side by side view: the path-traced reference on the left, the FLIP error map of the direct-plus-ambient image on the right, with the regions window, sun on floor and green wall outlined](docs/screenshots/flip-map.jpg)](https://spychiatrist.github.io/renderdiff/#cornell-raster)

**Your own numbers, and metrics per region.** Stats you pass in (render time, samples,
anything) are shown next to the measured ones. The regions table repeats the metrics for
each rectangle: here the green wall has the highest FLIP of the three and the window the
lowest.

[![Stats from the caller (samples per pixel, render time, path depth, machine) and the per-region table with PSNR, SSIM, FLIP, mean and max difference and changed pixels for the whole image, window, sun on floor and green wall](docs/screenshots/stats-regions.png)](https://spychiatrist.github.io/renderdiff/#cornell-raster)

**Every metric with a reading.** Each number gets a plain-language reading and a note on
how to read it. On the denoised pair (16 samples per pixel, then Intel Open Image
Denoise) PSNR says "very close", SSIM and FLIP say "small visible differences", and the
fine detail gain (0.70) says B is blurrier: the denoiser smoothed away the small waves on
the sea.

[![Image metrics table for the denoised pair: PSNR 38.75 dB very close; SSIM 0.9661, MS-SSIM 0.9904 and FLIP 0.0630 small visible differences; fine detail gain 0.704, B has less fine detail](docs/screenshots/metrics.png)](https://spychiatrist.github.io/renderdiff/#cornell-denoised)

**Where the difference lives.** The same pair split by detail size, from large shapes on
the left to single pixels on the right. The detail gain stays at 1 and falls only at the
finest scales, and the relative error is largest in the finest octave (2 to 4 pixels): B
lost fine detail and nothing else. Noise shows the other way, as a gain above 1 (see the
64 spp pair).

[![Three charts for the denoised pair: detail gain of B relative to A, flat at 1 and falling to about 0.6 at the finest scales; power of the difference against the image; relative error per octave, largest (0.575) at 2 to 4 pixels](docs/screenshots/charts.png)](https://spychiatrist.github.io/renderdiff/#cornell-denoised)

## Install

Python 3.9 or newer.

```sh
git clone https://github.com/spychiatrist/renderdiff.git
cd renderdiff
python3 -m venv .venv
.venv/bin/pip install ".[flip]"     # with FLIP
# or
.venv/bin/pip install .             # without FLIP
```

Dependencies: numpy, pillow, scipy, scikit-image. The page that renderdiff writes has no
dependencies at all: one HTML file, no build step, no CDN, works offline.

### About FLIP

FLIP is NVIDIA's metric, described in "FLIP: A Difference Evaluator for Alternating
Images" (Andersson et al., 2020). renderdiff does not contain or vendor it. It calls the
separate `flip-evaluator` package from PyPI, whose source is the `NVlabs/flip` repository
on GitHub (https://github.com/NVlabs/flip), under that project's own license.

Without `flip-evaluator`, everything else still works. The command output, `metrics.json`
and the page all say that FLIP was not computed, `flip` is `null`, and the verdict falls
back to PSNR.

## Quick start

One pair:

```sh
renderdiff compare before.png after.png
renderdiff compare before.png after.png -o site/ --label before --label after
```

The first form prints the metrics. The second also writes a site into `site/`.
Add `--json` to print the full metrics as JSON instead of the text summary.

Two folders with matching file names:

```sh
renderdiff dirs shots/before shots/after -o site/ --label before --label after
```

Files are paired by relative name, ignoring the extension (`cam1.png` pairs with
`cam1.jpg`). Sub-folders become groups. Files present on one side only are listed as
warnings and skipped.

Many pairs with titles, notes and performance numbers:

```sh
renderdiff build manifest.json -o site/
```

Then open `site/index.html`. No server is needed. The folder can also be hosted as
static files.

Try it with the example set (the same one as the live demo):

```sh
python examples/make_examples.py
renderdiff build examples/out/manifest.json -o examples/site
open examples/site/index.html        # macOS; or double-click the file
```

The example set has three groups:

- **Synthetic.** One drawn scene and one known change per pair (blur, noise, a 2 px
  shift, exposure, JPEG and so on), to show what each metric reacts to. Their
  performance numbers are made up.
- **Path traced (Mitsuba 3).** A Cornell box with a window to the sea and a skylight,
  lit only by the sun and sky. Every pair compares a converged path trace (16384
  samples per pixel) with one other way of computing the same image: a second seed of
  the reference (the noise floor), fewer samples, 16 samples plus Intel Open Image
  Denoise, one bounce of indirect light, or direct light plus a flat ambient term, as a
  raster renderer without global illumination would light it. The render times are
  real. `examples/render_cornell.py` makes these images; it needs Mitsuba 3 and is not
  run by `make_examples.py` or CI, which copy the committed PNGs from `examples/renders/`.
- **FLIP sample.** NVIDIA's own reference and test pair from the FLIP repository,
  cropped, in `examples/flip_attic/`.

Options common to all three commands:

| Option | Meaning |
|---|---|
| `-o DIR` | Where to write the site. Required for `build` and `dirs`. |
| `--region NAME=x0,y0,x1,y1` | Also report metrics for this rectangle. Repeatable. |
| `--title TEXT` | Page title. |
| `--no-flip` | Skip FLIP even if it is installed (faster). |
| `--json` | Print the full report as JSON on stdout. |
| `-q` | No progress messages. |

### What is written

```
site/
  index.html          the viewer
  data.js             the viewer's data as a script (so the page works from file://)
  data.json           the same data as JSON (used when data.js is absent and the page is served over HTTP)
  metrics.json        every number, with a description of each metric
  images/<id>/a.*     image A (PNG and JPEG are copied, other formats become PNG)
  images/<id>/b.*     image B as compared
  maps/<id>/diff.png  absolute difference map, always
  maps/<id>/ssim.png  SSIM map
  maps/<id>/flip.png  FLIP map, when FLIP is available
```

### The viewer

- Left: the comparisons, grouped, each with one headline metric. Choose the metric and
  sort by most different or closest first. The filter box narrows the list.
- Views: side by side (`S`), swipe (`W`, drag the handle), A only (`1`), B only (`2`),
  toggle (`T`), hold `Space` to see the other image, auto flicker (`F`).
- Error maps over the image: difference (`D`), SSIM (`M`), FLIP (`P`), off (`N`),
  opacity with `[` and `]`.
- Zoom and pan are shared by both images: wheel to zoom, drag to pan, `0` to fit,
  `Z` for 1:1 (one image pixel per screen pixel), double-click to switch between them.
- `Up` / `Down` step through the comparisons. `R` outlines the regions.
- The address bar holds the current comparison (`index.html#<id>`), so a link opens it directly.
- Light or dark follows the system setting.

The key legend is always visible under the images.

## Manifest format

A JSON file. Image paths are relative to the manifest.

```json
{
  "title": "Shadow filtering change",
  "description": "Branch soft-shadows against main, 3 cameras",
  "labels": { "a": "main", "b": "soft-shadows" },
  "regions": { "sky": [0, 0, 1, 0.4] },
  "comparisons": [
    {
      "id": "cam1-noon",
      "title": "Camera 1, noon",
      "group": "Outdoor",
      "notes": "Look at the contact shadows under the crates.",
      "a": { "path": "before/cam1_noon.png", "label": "main" },
      "b": { "path": "after/cam1_noon.png", "label": "soft-shadows" },
      "regions": { "crates": [0.30, 0.55, 0.70, 0.95] },
      "stats": {
        "GPU ms": { "a": 12.3, "b": 10.1, "unit": "ms", "better": "lower" },
        "Draw calls": [1520, 1498],
        "Build": "local, release"
      }
    }
  ]
}
```

Top level (all optional except `comparisons`). The top level may also be just the list.

| Key | Meaning |
|---|---|
| `title`, `description` | Shown at the top of the page. |
| `labels` | Default labels for A and B. |
| `regions` | Regions applied to every comparison. |
| `comparisons` | The list of pairs. |

Per comparison:

| Key | Required | Meaning |
|---|---|---|
| `a`, `b` | yes | A path, or `{"path": ..., "label": ...}`. A is the reference (before), B is the test (after). |
| `id` | no | Used for the folder names and the link (`index.html#id`). Derived from the title if missing, made unique if repeated. |
| `title` | no | Shown in the list. Defaults to the id or the file name. |
| `group` | no | Comparisons with the same group are listed together. |
| `notes` | no | Free text shown above the images. |
| `regions` | no | `{"name": [x0, y0, x1, y1]}`. Added to the top-level regions. |
| `stats` | no | Numbers of your own to show next to the images. See below. |

**Regions** are rectangles in fractions of the image, origin at the top left:
`[x0, y0, x1, y1]` with `0 <= x0 < x1 <= 1` and `0 <= y0 < y1 <= 1`. The whole image is
always reported under the name `all`, which is therefore reserved. With no regions
defined, only the whole image is measured.

**Stats** are free-form. renderdiff does not interpret or verify them; it shows them in
an A against B table. Each value can be:

- `{"a": 12.3, "b": 10.1, "unit": "ms", "better": "lower"}`: a value per side. `unit` and
  `better` (`"lower"` or `"higher"`) are optional. With `better`, the page marks the
  change as better or worse.
- `[12.3, 10.1]`: short for a value per side.
- a single value: something true for both sides (a build id, a resolution).

## Metrics and how to read them

A is the reference, B is the test. Each metric says how far B is from A.

| Metric | Key in `metrics.json` | Direction | What it tells you |
|---|---|---|---|
| PSNR | `psnr` | higher is closer; 99 = identical (capped) | Numeric difference on sRGB values, in dB. Reacts to any change, visible or not. |
| SSIM | `ssim` | higher is closer; 1 = identical | Change in local structure and contrast, on luma. |
| MS-SSIM | `msssim` | higher is closer; 1 = identical | SSIM over 5 scales. Weights larger structures more. |
| FLIP | `flip` | lower is closer; 0 = identical, 1 = maximal | Estimate of what a viewer notices when flipping between the two images. |
| Mean difference | `mae_255` | lower is closer; 0 = identical | Mean absolute difference per channel, in 8-bit steps (0 to 255). |
| Max difference | `max_diff_255` | lower is closer | Largest single-channel difference. One pixel is enough. |
| Changed pixels | `changed_pct` | lower is closer | Percentage of pixels that differ at all. |
| Fine detail gain | `freq_gain_high` | closer to 1; 1 = same | Detail in B relative to A at 0.25 to 0.5 cycles per pixel. Below 1: B is blurrier. Above 1: B has more noise, aliasing, sharpening or block edges. |
| Mid detail gain | `freq_gain_mid` | closer to 1 | Same, at 1/16 to 1/4 cycles per pixel. |
| Coarse detail gain | `freq_gain_low` | closer to 1 | Same, below 1/16 cycles per pixel (large-scale contrast). |
| Relative error per octave | `metrics.bands` | lower is closer; 0 = identical | Difference divided by A's content, per detail size, finest first. |
| Blockiness | `metrics.blockiness` | B should not exceed A | Strength of a periodic grid of 4, 8, 16, 32, 64 px. About 1 means none. Only meaningful on lossless captures. |

The first seven are also reported per region. The definitions, with the same
directions, are in the docstring of `src/renderdiff/metrics.py` and are repeated inside
`metrics.json` under `how_to_read`.

### Readings

Next to the main metrics the page and `metrics.json` give a plain-language reading:
"looks identical", "very close", "small visible differences", "clearly different" or
"very different". The cut-offs:

| Reading | PSNR (dB) | SSIM | MS-SSIM | FLIP | Mean difference (/255) |
|---|---|---|---|---|---|
| looks identical | 45 or more | 0.998 or more | 0.9995 or more | up to 0.01 | up to 0.5 |
| very close | 38 or more | 0.98 or more | 0.995 or more | up to 0.03 | up to 1.5 |
| small visible differences | 30 or more | 0.92 or more | 0.97 or more | up to 0.08 | up to 4 |
| clearly different | 22 or more | 0.75 or more | 0.88 or more | up to 0.25 | up to 12 |
| very different | below 22 | below 0.75 | below 0.88 | above 0.25 | above 12 |

These are rules of thumb chosen by the authors, not standards. They depend on content,
display and viewing distance, and they have not been calibrated against a study. Use them
to sort and to decide where to look first.

The `verdict` of a comparison is the reading of FLIP when FLIP is available, otherwise
the reading of PSNR. `verdict_metric` says which one was used.

### Some patterns

- PSNR low, SSIM high: a smooth, global change such as exposure or tint. Structure is intact.
- Fine detail gain well below 1: blur, lower resolution, stronger temporal filtering.
- Fine detail gain above 1: noise, aliasing, sharpening, fewer samples.
- All gains near 1 but PSNR and SSIM poor: the content moved (camera or object offset,
  jitter). Use flicker to confirm.
- Whole image poor, one region fine: the change is local. Define regions to separate it.
- Blockiness higher in B than in A at one period: a grid artefact of that size.

## Using it with an AI agent

The agent needs three things: a way to capture images (your project's own tool), the
`renderdiff` command, and `metrics.json`.

A working sequence:

1. Capture the reference views into `shots/before/` before changing anything. Use fixed
   cameras, a fixed time and fixed random seeds, and lossless PNG.
2. Make the change.
3. Capture the same views into `shots/after/` with the same file names.
4. Run `renderdiff dirs shots/before shots/after -o site --label before --label after`.
   If there are performance numbers, write a manifest with `stats` and use
   `renderdiff build` instead.
5. Read `site/metrics.json`. For each entry of `comparisons`, `summary` holds the
   whole-image numbers and the verdict; `metrics.regions` holds the per-region numbers;
   `warnings` says if anything was adjusted (for example B resized).
6. Report the numbers and tell the person to open `site/index.html`, naming the
   comparisons that deserve a look.

What `summary` looks like:

```json
{
  "psnr": 42.43, "ssim": 0.9959, "msssim": 0.9989, "flip": 0.0192,
  "mae_255": 0.83, "max_diff_255": 37.0, "changed_pct": 12.4,
  "freq_gain_high": 0.98, "freq_gain_mid": 1.0, "freq_gain_low": 1.0,
  "verdict": "very close", "verdict_metric": "flip", "identical": false
}
```

Text you can put in the agent's instructions file:

```
After any change that can affect rendering, capture the test views before and after
and run:
  renderdiff dirs shots/before shots/after -o site --label before --label after
Then read site/metrics.json. For every comparison report: verdict, psnr, flip,
freq_gain_high, and any warnings. If the change was meant to leave the image unchanged,
anything other than "looks identical" needs an explanation. If the change was meant to
alter the image, say whether the difference is where you expected it (use regions).
Do not call a visual change acceptable on the numbers alone: ask the user to open
site/index.html and name the comparisons to check.
```

Before trusting a difference, measure the noise floor: capture the same view twice
without changing anything and compare the two captures. If two identical runs already
differ (temporal accumulation, noise, animation), that difference is the baseline every
other result has to be read against.

## Limitations

- 8-bit sRGB images only. HDR formats are not supported. 16-bit input is reduced to 8-bit
  by Pillow, which is not reliable for every 16-bit format. Alpha is ignored, and the
  output says so.
- Still images only. Nothing here measures flicker, ghosting or stability over time.
- The comparison is pixel-aligned and there is no registration. A one-pixel shift, camera
  jitter or any non-deterministic effect counts as a difference.
- If B has a different size it is resized to A with a Lanczos filter and the output says
  so. The resampling is then part of every number. If the aspect ratios differ, B is
  stretched.
- The readings and the verdict are rules of thumb, not a pass/fail gate.
- FLIP is computed with the `flip-evaluator` defaults (LDR, 67 pixels per degree). Other
  viewing conditions are not exposed yet.
- Blockiness reacts to real periodic content (fences, tiles, grids). Compare B with A
  rather than reading B alone.
- Performance numbers under `stats` are displayed as given. renderdiff does not measure
  or check them.
- The site copies the images, so its size is roughly the size of the inputs plus the
  maps. Rebuilding into the same folder overwrites files but does not delete the images
  of comparisons that are no longer in the manifest.
- The page does not reload by itself when the site is rebuilt. Refresh it.
- The viewer has been checked in Chrome. Other browsers should work (plain HTML, CSS and
  JavaScript) but have not been checked yet.

## Development

```sh
python3 -m venv .venv
.venv/bin/pip install -e ".[flip,dev]"
.venv/bin/pytest
```

The tests use generated images only. See `TODO.md` for what is missing.

The live demo is built from the example set by `.github/workflows/pages.yml` on every push
to `main`. `docs/capture_demo.py` records `docs/demo.gif` and `docs/capture_screenshots.py`
takes the README screenshots in `docs/screenshots/`; their docstrings say how.

## References

The metrics:

- Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli. "Image quality assessment: from
  error visibility to structural similarity." *IEEE Transactions on Image Processing*
  13(4), 600-612, 2004. https://doi.org/10.1109/TIP.2003.819861 (SSIM)
- Z. Wang, E. P. Simoncelli, A. C. Bovik. "Multiscale structural similarity for image
  quality assessment." *37th Asilomar Conference on Signals, Systems and Computers*,
  1398-1402, 2003. https://doi.org/10.1109/ACSSC.2003.1292216 (MS-SSIM and its five
  scale weights)
- P. Andersson, J. Nilsson, T. Akenine-Möller, M. Oskarsson, K. Åström, M. D. Fairchild.
  "FLIP: A Difference Evaluator for Alternating Images." *Proceedings of the ACM on
  Computer Graphics and Interactive Techniques* 3(2), 15:1-15:23, 2020.
  https://doi.org/10.1145/3406183 (FLIP, computed by the `flip-evaluator` package)

The example scenes:

- C. M. Goral, K. E. Torrance, D. P. Greenberg, B. Battaile. "Modeling the interaction of
  light between diffuse surfaces." *ACM SIGGRAPH Computer Graphics* 18(3), 213-222, 1984.
  https://doi.org/10.1145/964965.808601 (the Cornell box)
- W. Jakob, S. Speierer, N. Roussel, M. Nimier-David, D. Vicini, T. Zeltner, B. Nicolet,
  M. Crespo, V. Leroy, Z. Zhang. *Mitsuba 3 renderer*, version 3.9.1.
  https://mitsuba-renderer.org (renders the path-traced examples)
- L. Hošek, A. Wilkie. "An analytic model for full spectral sky-dome radiance." *ACM
  Transactions on Graphics* 31(4), 2012. https://doi.org/10.1145/2185520.2185591, and
  "Adding a solar-radiance function to the Hošek-Wilkie skylight model." *IEEE Computer
  Graphics and Applications* 33(3), 44-52, 2013. https://doi.org/10.1109/MCG.2013.18
  (the sky and sun, through Mitsuba's `sunsky` emitter)
- K. Narkowicz. "ACES filmic tone mapping curve." 2016.
  https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/ (the tonemap
  of the path-traced examples)
- The attic pair is NVIDIA's sample pair from https://github.com/NVlabs/flip, under its
  BSD 3-Clause License, cropped. See `examples/flip_attic/README.md`.

## License

MIT. See `LICENSE`. FLIP and `flip-evaluator` belong to their authors and are not part
of this repository. The attic images in `examples/flip_attic/` are NVIDIA's, under the
BSD 3-Clause License in that folder.
