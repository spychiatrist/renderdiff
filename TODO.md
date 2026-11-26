# TODO

- [ ] Make good example screenshots from Unity test projects for the README (before/after pairs that show a real rendering change)

## Left out of the first version

- [ ] Live update: the page does not reload when the site is rebuilt. A `renderdiff serve`
      or a watch mode that refreshes the open page would fit the agent loop well.
- [ ] Clean rebuild: remove images and maps of comparisons that are no longer in the manifest.
- [ ] A pass/fail gate for CI (`--fail-if "flip>0.03"` or thresholds in the manifest, with an exit code).
- [ ] HDR input (EXR) and HDR-FLIP. Today everything is 8-bit sRGB.
- [ ] Expose the FLIP viewing conditions (pixels per degree) instead of the package defaults.
- [ ] Regions from a mask image (for example from a depth or object-id buffer), not only rectangles.
- [ ] Frequency analysis per region. It is whole-image only for now.
- [ ] Optional alignment before comparing (sub-pixel shift), reported as a number.
- [ ] Sequences: frame-to-frame stability, flicker and ghosting.
- [ ] Parallel processing for manifests with many or very large pairs.
- [ ] Pixel values under the cursor in the viewer (A, B and the difference).
- [ ] Touch screens: pinch zoom is not implemented, and touch input has not been tested at all.
- [ ] Check the viewer in Safari and Firefox. Only Chrome has been checked.
- [ ] Calibrate the plain-language readings against real render pairs. The cut-offs are rules of thumb.
- [ ] Capture helpers or recipes per engine (how to get deterministic before/after captures).
- [ ] Publish to PyPI and add CI.
