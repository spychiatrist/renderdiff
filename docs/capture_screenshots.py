#!/usr/bin/env python3
"""Take the README screenshots (docs/screenshots/) from the example site.

Build the example site first, then run this script on it:

    python examples/make_examples.py -o /tmp/rd/out
    renderdiff build /tmp/rd/out/manifest.json -o /tmp/rd/site
    python docs/capture_screenshots.py /tmp/rd/site docs/screenshots

Needs playwright and pillow (pip install playwright pillow) and Google Chrome: it
uses the installed Chrome (channel="chrome"), so `playwright install` is not needed.
Run it again whenever the viewer's layout changes.

Each shot opens a fresh page, because the viewer keeps its view settings across
comparisons. Shots are taken at twice the CSS pixel size and cropped to the part
of the page they show, so the page header (with its build time) stays out.
"""
from __future__ import annotations

import io
import os
import sys

from PIL import Image
from playwright.sync_api import sync_playwright

SCALE = 2   # device pixels per CSS pixel
PAD = 8     # CSS pixels of page background kept around each crop

# file name, comparison id, viewport (CSS px), keys to press, elements to crop to (the union of their boxes).
# Shots with rendered images are JPEG (a PNG would be about 1 MB); shots of the page alone are 256-colour PNG.
SHOTS = [
    ("flip-map.jpg", "cornell-raster", (1400, 620), ["p", "r"], ["#toolbar", "#stage", "#status"]),
    ("metrics.png", "cornell-denoised", (1200, 1000), [], ["card:Image metrics, whole image"]),
    ("charts.png", "cornell-denoised", (1200, 1000), [], ["card:Where the difference lives"]),
    ("stats-regions.png", "cornell-raster", (1200, 1000), [], ["card:Stats from the caller", "card:Per region"]),
]

FIND = """sel => {
  if (!sel.startsWith('card:')) return document.querySelector(sel);
  const t = sel.slice(5);
  return [...document.querySelectorAll('#cards > .card')].find(c => (c.querySelector('h3') || {}).textContent?.startsWith(t)) || null;
}"""


def shoot(browser, site: str, name: str, cid: str, viewport, keys, targets) -> Image.Image:
    vw, vh = viewport
    pg = browser.new_page(viewport={"width": vw, "height": vh}, device_scale_factor=SCALE, color_scheme="dark")
    pg.goto("file://%s/index.html#%s" % (site, cid))
    pg.wait_for_selector("#cards .card")
    for k in keys:
        pg.keyboard.press(k)
        pg.wait_for_timeout(150)
    pg.wait_for_function("() => [...document.images].every(i => i.hidden || !i.getAttribute('src') || (i.complete && i.naturalWidth))")
    handles = []
    for t in targets:
        h = pg.evaluate_handle(FIND, t).as_element()
        if h is None:
            raise SystemExit("%s: no element for %r on #%s" % (name, t, cid))
        handles.append(h)
    # scroll the first element near the top of the scrolling main panel, then crop to the union of the boxes
    handles[0].evaluate("e => { e.scrollIntoView({block: 'start'}); document.getElementById('main').scrollTop -= 2 * %d }" % PAD)
    pg.wait_for_timeout(300)
    boxes = [h.bounding_box() for h in handles]
    x0 = min(b["x"] for b in boxes) - PAD
    y0 = min(b["y"] for b in boxes) - PAD
    x1 = max(b["x"] + b["width"] for b in boxes) + PAD
    y1 = max(b["y"] + b["height"] for b in boxes) + PAD
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, vw), min(y1, vh)
    if y1 - y0 < max(b["height"] for b in boxes):
        raise SystemExit("%s: the crop does not fit in a %dx%d viewport" % (name, vw, vh))
    png = pg.screenshot(type="png", clip={"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0})
    pg.close()
    return Image.open(io.BytesIO(png)).convert("RGB")


def save(im: Image.Image, path: str) -> None:
    if path.endswith(".jpg"):
        im.save(path, "JPEG", quality=88, optimize=True, progressive=True)
    else:
        im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(path, optimize=True)


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    site, out = os.path.abspath(sys.argv[1]), sys.argv[2]
    os.makedirs(out, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        for name, cid, viewport, keys, targets in SHOTS:
            im = shoot(browser, site, name, cid, viewport, keys, targets)
            path = os.path.join(out, name)
            save(im, path)
            print("%-30s %5dx%-5d %4d KB" % (path, im.width, im.height, os.path.getsize(path) // 1024))
        browser.close()


if __name__ == "__main__":
    main()
