#!/usr/bin/env python3
"""Record docs/demo.gif: drive the viewer on the example site and save an animated GIF.

Build the example site first, then run this script on it:

    python examples/make_examples.py -o /tmp/rd/out
    renderdiff build /tmp/rd/out/manifest.json -o /tmp/rd/site
    python docs/capture_demo.py /tmp/rd/site docs/demo.gif

Needs playwright, pillow and numpy (pip install playwright pillow numpy) and Google
Chrome: it uses the installed Chrome (channel="chrome"), so `playwright install`
is not needed. The script draws its own cursor and key badges into the page,
because headless screenshots show neither.

After writing the GIF it decodes it again and compares every frame with the
frame it came from, so palette or encoder problems show up as an error. An optional
third argument names a folder for the first and last screenshots, which should match
(the GIF loops).
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
from PIL import Image, ImageSequence
from playwright.sync_api import sync_playwright

VW, VH = 1200, 700  # browser viewport
OUT_W = 880          # GIF width, about the width of a GitHub README column
TRANSPARENT = 255    # palette index for "unchanged since the previous frame"

# The viewer's error-map ramps (same stops as src/renderdiff/maps.py). Their colours get
# reserved palette entries: map frames are a few frames out of many, so a palette fitted
# to all frames would otherwise give them almost no colours.
RAMPS = {
    "inferno": ["000004", "1b0c42", "4b0c6b", "781c6d", "a52c60", "cf4446", "ed6925", "fb9a06", "f7d03c", "fcffa4"],
    "magma": ["000004", "180f3e", "451077", "721f81", "9f2f7f", "cd4071", "f1605d", "fd9567", "fec98d", "fcfdbf"],
}
RAMP_ENTRIES = 28    # per ramp

# Image coordinates (pixels of the 960x540 example images) used by the storyboard.
STRIPES = (95, 100)      # the fine stripe panel, top left
BLUE_BALL = (527, 340)   # the small sphere in the middle

INJECT = r"""
(() => {
  const css = document.createElement('style');
  css.textContent = `
  #democur{position:fixed;left:0;top:0;width:22px;height:22px;z-index:99999;pointer-events:none;
    transform:translate(-3px,-2px);filter:drop-shadow(0 1px 1px rgba(0,0,0,.6))}
  #demokey{position:fixed;z-index:99998;pointer-events:none;display:none;
    font:600 15px/1 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#fff;
    background:rgba(20,20,24,.88);border:1px solid rgba(255,255,255,.25);border-radius:8px;
    padding:8px 12px;box-shadow:0 2px 10px rgba(0,0,0,.4)}
  #demokey kbd{display:inline-block;min-width:12px;text-align:center;font:600 13px/1 ui-monospace,Menlo,monospace;
    background:#fff;color:#111;border-radius:4px;padding:4px 6px;margin-right:9px}`;
  document.head.appendChild(css);
  const cur = document.createElement('div'); cur.id = 'democur';
  cur.innerHTML = '<svg viewBox="0 0 22 22" width="22" height="22"><path d="M3 2 L3 18 L7.5 14 L10.5 20.5 L13 19.4 L10.1 13 L16 13 Z" fill="#fff" stroke="#000" stroke-width="1.3" stroke-linejoin="round"/></svg>';
  document.body.appendChild(cur);
  const key = document.createElement('div'); key.id = 'demokey'; document.body.appendChild(key);
  window.__cur = (x, y) => { cur.style.left = x + 'px'; cur.style.top = y + 'px'; };
  window.__key = (k, text) => {
    if (!text) { key.style.display = 'none'; return; }
    key.innerHTML = (k ? '<kbd>' + k + '</kbd>' : '') + text;
    const r = document.getElementById('stage').getBoundingClientRect();
    key.style.display = 'block'; key.style.left = (r.left + 14) + 'px'; key.style.top = (r.bottom - 52) + 'px';
  };
})();
"""


def record(site: str) -> list[tuple[Image.Image, int]]:
    """Run the storyboard and return (screenshot, duration in ms) pairs."""
    frames: list[tuple[Image.Image, int]] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        pg = browser.new_page(viewport={"width": VW, "height": VH}, device_scale_factor=1, color_scheme="dark")
        pg.goto("file://%s/index.html#blur" % site)
        pg.wait_for_timeout(800)
        pg.evaluate(INJECT)
        pos = [0.0, 0.0]

        def snap(ms):
            png = pg.screenshot(type="png")
            frames.append((Image.open(io.BytesIO(png)).convert("RGB"), ms))

        def cur(x, y):
            pos[0], pos[1] = x, y
            pg.mouse.move(x, y)
            pg.evaluate("([x,y])=>window.__cur(x,y)", [x, y])

        def glide(x, y, steps=10, ms=40, record=True):
            x0, y0 = pos
            for i in range(1, steps + 1):
                t = i / steps
                t = t * t * (3 - 2 * t)
                cur(x0 + (x - x0) * t, y0 + (y - y0) * t)
                if record:
                    snap(ms)

        def badge(label, text):
            pg.evaluate("([k,t])=>window.__key(k,t)", [label, text])

        def key(k, label, text, hold):
            badge(label, text)
            pg.keyboard.press(k)
            pg.wait_for_timeout(120)
            snap(hold)

        def click(x, y, hold):
            cur(x, y)
            pg.mouse.click(x, y)
            pg.wait_for_timeout(150)
            snap(hold)

        def rect(sel):
            return pg.eval_on_selector(sel, "e=>{const r=e.getBoundingClientRect();return [r.left,r.top,r.width,r.height]}")

        sx, sy, sw, sh = rect("#stage")
        mid_y = sy + sh / 2

        def stage_x(f):
            return sx + sw * f

        def fit_xy(ix, iy):
            """Screen position of an image pixel while the 960x540 image is fitted to the stage."""
            s = min(sw / 960, sh / 540)
            return sx + (sw - 960 * s) / 2 + ix * s, sy + (sh - 540 * s) / 2 + iy * s

        def drag_split(targets, steps=12):
            dv = rect("#divider")
            glide(dv[0] + dv[2] / 2, mid_y, steps=8)
            pg.mouse.down()
            for t in targets:
                glide(t, mid_y, steps=steps)
            pg.mouse.up()

        def wheel_zoom(ticks, hold):
            for _ in range(ticks):
                pg.mouse.wheel(0, -200)
                pg.wait_for_timeout(60)
                snap(70)
            snap(hold)

        def row(cid):
            x, y, w, h = rect('#list a.row[data-id="%s"]' % cid)
            return x + w * 0.45, y + h / 2

        start = fit_xy(780, 340)

        # 1. Blur pair in swipe mode. Zoom into the stripe panel and sweep the split across it.
        pg.keyboard.press("w")  # the opening state; the last frame comes back to it
        cur(*start)
        snap(700)
        key("w", "W", "swipe", 700)
        badge(None, None)
        glide(*fit_xy(*STRIPES), steps=10)
        badge("", "scroll to zoom")
        wheel_zoom(5, 450)
        badge(None, None)
        drag_split([stage_x(0.15), stage_x(0.8), stage_x(0.5)])
        snap(400)

        # 2. Error maps at fit. Move the split onto the stripe panel so the map covers the image.
        key("0", "0", "fit", 500)
        key("p", "P", "FLIP error map", 600)
        badge(None, None)
        drag_split([fit_xy(*STRIPES)[0]])
        snap(1200)
        key("d", "D", "difference map", 1100)
        badge(None, None)

        # 3. Another comparison, picked in the list. The difference map stays on; named regions.
        glide(*row("local"), steps=10)
        click(*row("local"), 900)
        key("r", "R", "regions", 1600)
        key("n", "N", "map off", 500)
        badge(None, None)

        # 4. The 2 px shift: zoom on a sphere and toggle A/B by hand, so frames alternate.
        glide(*row("shift"), steps=6)
        click(*row("shift"), 400)
        glide(*fit_xy(*BLUE_BALL), steps=10)
        wheel_zoom(4, 300)
        key("1", "1", "show A", 450)
        badge("T", "toggle A / B")
        for _ in range(4):
            pg.keyboard.press("t")
            pg.wait_for_timeout(80)
            snap(450)
        badge(None, None)

        # 5. Back to the opening state, unrecorded, so the GIF loops without a jump:
        #    blur pair, swipe, split in the middle, fit, no map, regions off.
        pg.keyboard.press("w")
        pg.keyboard.press("0")
        pg.keyboard.press("r")
        dv = rect("#divider")
        cur(dv[0] + dv[2] / 2, mid_y)
        pg.mouse.down()
        cur(stage_x(0.5), mid_y)
        pg.mouse.up()
        pg.mouse.click(*row("blur"))
        cur(*start)
        pg.wait_for_timeout(300)
        state = pg.evaluate("()=>[location.hash, document.getElementById('divider').style.left,"
                            " document.getElementById('divider').hidden]")
        snap(600)
        browser.close()
    first, last = np.asarray(frames[0][0]), np.asarray(frames[-1][0])
    print("end state", state, "| pixels differing from the first frame:", int((first != last).any(-1).sum()))
    if len(sys.argv) > 3:
        frames[0][0].save(sys.argv[3] + "/first.png")
        frames[-1][0].save(sys.argv[3] + "/last.png")
    return frames


def ramp_colours() -> list[tuple[int, int, int]]:
    out = []
    for stops in RAMPS.values():
        rgb = np.array([[int(s[i:i + 2], 16) for i in (0, 2, 4)] for s in stops], float)
        t = np.linspace(0, len(stops) - 1, RAMP_ENTRIES)
        for c in range(RAMP_ENTRIES):
            k = min(int(t[c]), len(stops) - 2)
            f = t[c] - k
            out.append(tuple(int(round(v)) for v in rgb[k] * (1 - f) + rgb[k + 1] * f))
    return out


def build_palette(small: list[Image.Image], durations: list[int]) -> Image.Image:
    """255 colours: the two map ramps, plus a median cut of thumbnails of every frame.

    Each thumbnail is repeated in proportion to how long its frame is shown, so a scene
    that is held (the zoomed sphere) gets as many colours as one the cursor glides over.
    """
    ramps = ramp_colours()
    tw, th = small[0].width // 3, small[0].height // 3
    reps = [max(1, round(ms / 40)) for ms in durations]
    sheet = Image.new("RGB", (tw, th * sum(reps)))
    y = 0
    for im, r in zip(small, reps):
        thumb = im.resize((tw, th), Image.BOX)
        for _ in range(r):
            sheet.paste(thumb, (0, y))
            y += th
    cut = sheet.quantize(colors=255 - len(ramps), method=Image.Quantize.MEDIANCUT,
                         dither=Image.Dither.NONE, kmeans=2)
    cut_rgb = cut.getpalette()[: 3 * (255 - len(ramps))]
    flat = cut_rgb + [v for c in ramps for v in c] + [255, 0, 255]  # last entry: transparent
    pal = Image.new("P", (1, 1))
    pal.putpalette(flat)
    return pal


def write_gif(frames: list[tuple[Image.Image, int]], out: str) -> None:
    size = (OUT_W, round(VH * OUT_W / VW))
    small = [im.resize(size, Image.LANCZOS) for im, _ in frames]
    pal = build_palette(small, [ms for _, ms in frames])
    # Map with the 255 real colours only (index 255 must stay free for transparency).
    pal255 = Image.new("P", (1, 1))
    pal255.putpalette(pal.getpalette()[: 3 * 255])
    idx = [np.asarray(im.quantize(palette=pal255, dither=Image.Dither.NONE)) for im in small]

    # Merge consecutive identical frames, then mark pixels that did not change as transparent,
    # so each frame stores only what moved.
    merged: list[list] = []  # [indices, duration, number of the source frame]
    for n, (a, (_, ms)) in enumerate(zip(idx, frames)):
        if merged and np.array_equal(merged[-1][0], a):
            merged[-1][1] += ms
        else:
            merged.append([a, ms, n])
    ims = []
    for i, (a, _, _) in enumerate(merged):
        b = a if i == 0 else np.where(a == merged[i - 1][0], TRANSPARENT, a).astype(np.uint8)
        im = Image.frombytes("P", size, b.tobytes())
        im.putpalette(pal.getpalette())
        ims.append(im)
    ims[0].save(out, save_all=True, append_images=ims[1:], duration=[m[1] for m in merged],
                loop=0, optimize=False, disposal=1, transparency=TRANSPARENT)

    # Check: decode the file and compare every frame with what it should show.
    rgb_pal = np.array(pal.getpalette()[: 3 * 256], np.uint8).reshape(-1, 3)
    decoded = [np.asarray(f.convert("RGB")) for f in ImageSequence.Iterator(Image.open(out))]
    assert len(decoded) == len(merged), (len(decoded), len(merged))
    bad = max(int((d != rgb_pal[m[0]]).any(-1).sum()) for d, m in zip(decoded, merged))
    # Worst mean colour error of the decoded GIF against the screenshots it was made from.
    worst = max(float(np.abs(d.astype(np.int16) - np.asarray(small[m[2]], np.int16)).mean())
                for d, m in zip(decoded, merged))
    total = sum(m[1] for m in merged)
    print("frames %d -> %d, %.2f s, %dx%d" % (len(frames), len(merged), total / 1000, *size))
    print("round trip: worst frame has %d wrong pixels; worst mean error vs screenshot %.2f / 255" % (bad, worst))
    if bad:
        raise SystemExit("the decoded GIF does not match the frames that were written")


def main() -> None:
    if len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)
    site, out = sys.argv[1], sys.argv[2]
    write_gif(record(os.path.abspath(site)), out)


if __name__ == "__main__":
    main()
