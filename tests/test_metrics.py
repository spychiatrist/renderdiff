import json
import math

import numpy as np
import pytest

from renderdiff import metrics as M
from renderdiff import maps

from conftest import make_scene, quantize, save_image


def test_identical_images_give_perfect_scores(scene, no_flip):
    m, mp = M.compare_arrays(scene, scene.copy())
    whole = m["regions"]["all"]
    assert m["identical"] is True
    assert whole["psnr"] == M.PSNR_CAP
    assert whole["ssim"] == pytest.approx(1.0, abs=1e-6)
    assert m["msssim"] == pytest.approx(1.0, abs=1e-6)
    assert whole["mae_255"] == 0.0
    assert whole["max_diff_255"] == 0.0
    assert whole["changed_pct"] == 0.0
    for band in ("low", "mid", "high"):
        assert m["freq_gain"][band] == pytest.approx(1.0, abs=1e-6)
    assert all(g == pytest.approx(1.0, abs=1e-6) for g in m["freq"]["gain"])
    assert all(b == 0.0 for b in m["bands"])
    assert m["verdict"]["level"] == 0
    assert m["readings"]["psnr"]["text"] == "looks identical"
    assert float(mp["diff"].max()) == 0.0


def test_flat_identical_images_do_not_divide_by_zero():
    flat = np.full((64, 64, 3), 0.5, np.float32)
    m, _ = M.compare_arrays(flat, flat.copy(), use_flip=False)
    assert m["freq_gain"]["high"] == pytest.approx(1.0)
    assert m["regions"]["all"]["psnr"] == M.PSNR_CAP
    json.dumps(M.json_clean(m), allow_nan=False)


def test_psnr_known_value():
    a = np.full((32, 32, 3), 0.5, np.float32)
    b = a + 0.1  # mse = 0.01 -> 20 dB
    assert M.psnr(a, b) == pytest.approx(20.0, abs=1e-3)


def test_blur_lowers_high_frequency_gain(scene, blurred):
    m, _ = M.compare_arrays(scene, blurred, use_flip=False)
    assert m["freq_gain"]["high"] < 0.5
    assert m["freq_gain"]["high"] < m["freq_gain"]["mid"] < 1.0
    assert m["freq_gain"]["low"] == pytest.approx(1.0, abs=0.1)
    assert "blurrier" in m["readings"]["freq_gain_high"]["text"]
    # the gain curve falls towards fine detail, and the finest octave has the largest error
    gain = m["freq"]["gain"]
    assert np.mean(gain[-16:]) < np.mean(gain[:8])
    assert m["bands"][0] == max(m["bands"])
    assert m["regions"]["all"]["psnr"] < 40
    assert m["regions"]["all"]["ssim"] < 0.99


def test_noise_raises_high_frequency_gain(scene, noisy):
    m, _ = M.compare_arrays(scene, noisy, use_flip=False)
    assert m["freq_gain"]["high"] > 1.02
    assert m["regions"]["all"]["changed_pct"] > 90


def test_stronger_noise_scores_worse(scene):
    rng = np.random.default_rng(3)
    n = rng.normal(0, 1, scene.shape).astype(np.float32)
    weak, _ = M.compare_arrays(scene, quantize(scene + 0.01 * n), use_flip=False)
    strong, _ = M.compare_arrays(scene, quantize(scene + 0.08 * n), use_flip=False)
    w, s = weak["regions"]["all"], strong["regions"]["all"]
    assert w["psnr"] > s["psnr"]
    assert w["ssim"] > s["ssim"]
    assert weak["msssim"] > strong["msssim"]
    assert w["mae_255"] < s["mae_255"]
    assert weak["verdict"]["level"] <= strong["verdict"]["level"]


def test_shifted_copy_keeps_the_spectrum_but_not_the_pixels(scene, shifted):
    m, _ = M.compare_arrays(scene, shifted, use_flip=False)
    assert m["identical"] is False
    assert m["regions"]["all"]["psnr"] < 35
    assert m["freq_gain"]["high"] == pytest.approx(1.0, abs=0.1)
    assert m["freq_gain"]["mid"] == pytest.approx(1.0, abs=0.1)


def test_regions_are_fractional_rectangles(scene):
    b = scene.copy()
    h = scene.shape[0]
    b[h // 2:] = np.clip(b[h // 2:] + 0.1, 0, 1)
    m, _ = M.compare_arrays(scene, b, {"top": [0, 0, 1, 0.5], "bottom": [0, 0.5, 1, 1],
                                       "corner": (0.75, 0.75, 1.0, 1.0)}, use_flip=False)
    r = m["regions"]
    assert list(r) == ["all", "top", "bottom", "corner"]
    assert r["top"]["psnr"] == M.PSNR_CAP and r["top"]["mae_255"] == 0.0
    assert r["top"]["verdict"]["text"] == "looks identical"
    assert r["bottom"]["psnr"] < r["all"]["psnr"] < r["top"]["psnr"]
    assert r["bottom"]["changed_pct"] > 90
    assert r["corner"]["pixels"] == [scene.shape[1] // 4, h // 4]
    assert r["all"]["rect"] == [0.0, 0.0, 1.0, 1.0]


@pytest.mark.parametrize("bad", [
    {"all": [0, 0, 1, 1]},          # reserved name
    {"r": [0, 0, 1]},               # three numbers
    {"r": [0.5, 0, 0.5, 1]},        # empty
    {"r": [0, 0, 1.5, 1]},          # outside the image
    {"r": [0.6, 0, 0.4, 1]},        # x1 < x0
])
def test_bad_regions_are_rejected(scene, bad):
    with pytest.raises(ValueError):
        M.compare_arrays(scene, scene, bad, use_flip=False)


def test_parse_region():
    assert M.parse_region("sky=0,0,1,0.4") == ("sky", (0.0, 0.0, 1.0, 0.4))
    with pytest.raises(ValueError):
        M.parse_region("sky")
    with pytest.raises(ValueError):
        M.parse_region("sky=a,b,c,d")


def test_size_mismatch_is_resized_with_a_note(tmp_path, scene):
    from PIL import Image
    a = save_image(scene, tmp_path / "a.png")
    small = Image.open(a).resize((scene.shape[1] // 2, scene.shape[0] // 2))
    b = str(tmp_path / "b.png")
    small.save(b)
    r = M.compare_files(a, b, use_flip=False)
    assert r["b"].shape == r["a"].shape == scene.shape
    assert r["metrics"]["resized_b_from"] == [scene.shape[1] // 2, scene.shape[0] // 2]
    assert r["metrics"]["size"] == [scene.shape[1], scene.shape[0]]
    assert any("resized" in n for n in r["notes"])
    assert r["metrics"]["freq_gain"]["high"] < 0.9  # the upscale lost fine detail
    assert 10 < r["metrics"]["regions"]["all"]["psnr"] < M.PSNR_CAP


def test_different_aspect_ratio_is_reported(tmp_path, scene):
    a = save_image(scene, tmp_path / "a.png")
    b = save_image(scene[:, : scene.shape[1] // 2], tmp_path / "b.png")
    r = M.compare_files(a, b, use_flip=False)
    assert any("stretched" in n for n in r["notes"])


def test_compare_arrays_refuses_mismatched_shapes(scene):
    with pytest.raises(ValueError):
        M.compare_arrays(scene, scene[:-2], use_flip=False)


def test_jpeg_and_png_input(tmp_path, scene):
    a = save_image(scene, tmp_path / "a.png")
    b = save_image(scene, tmp_path / "b.jpg", quality=60)
    r = M.compare_files(a, b, use_flip=False)
    assert r["b_info"]["format"] == "JPEG"
    assert any("JPEG" in n for n in r["notes"])
    assert 20 < r["metrics"]["regions"]["all"]["psnr"] < 60


def test_alpha_is_ignored_with_a_note(tmp_path, scene):
    from PIL import Image
    rgba = np.dstack([np.clip(scene * 255, 0, 255).astype(np.uint8),
                      np.full(scene.shape[:2], 128, np.uint8)])
    a = str(tmp_path / "a.png")
    Image.fromarray(rgba).save(a)
    r = M.compare_files(a, a, use_flip=False)
    assert r["metrics"]["identical"]
    assert any("alpha" in n for n in r["notes"])


def test_jpeg_blocks_show_up_in_blockiness(tmp_path):
    from PIL import Image
    img = quantize(make_scene(256, 256, seed=5))
    p = save_image(img, tmp_path / "q.jpg", quality=20)
    jpg = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255
    clean, blocky = M.blockiness(img), M.blockiness(jpg)
    assert blocky["8"] > 3 * clean["8"]
    assert set(clean) == {str(p) for p in M.BLOCK_PERIODS}


def test_tiny_images_do_not_crash():
    rng = np.random.default_rng(0)
    a = rng.random((8, 8, 3)).astype(np.float32)
    m, mp = M.compare_arrays(a, a[::-1].copy(), use_flip=False)
    assert m["regions"]["all"]["ssim"] is None and mp["ssim"] is None
    assert m["msssim"] is None and m["freq"] is None
    assert m["verdict"]["metric"] == "psnr"
    json.dumps(M.json_clean(m), allow_nan=False)


def test_without_flip_evaluator_everything_else_still_works(scene, noisy, no_flip):
    assert M.flip_available() is False
    m, mp = M.compare_arrays(scene, noisy)
    assert m["flip_available"] is False
    assert m["regions"]["all"]["flip"] is None
    assert mp["flip"] is None
    assert "flip-evaluator" in m["flip_note"] and "not installed" in m["flip_note"]
    assert m["verdict"]["metric"] == "psnr"
    assert m["regions"]["all"]["psnr"] < M.PSNR_CAP


def test_flip_when_installed(scene, noisy):
    pytest.importorskip("flip_evaluator")
    same, _ = M.compare_arrays(scene, scene.copy())
    diff, mp = M.compare_arrays(scene, noisy, {"left": [0, 0, 0.5, 1]})
    assert same["flip_available"] and same["regions"]["all"]["flip"] == pytest.approx(0.0, abs=1e-6)
    assert same["verdict"] == {"level": 0, "text": "looks identical", "metric": "flip"}
    assert 0.0 < diff["regions"]["all"]["flip"] <= 1.0
    assert 0.0 < diff["regions"]["left"]["flip"] <= 1.0
    assert mp["flip"].shape == scene.shape[:2]
    assert diff["flip_note"] is None


def test_readings_follow_the_direction_of_each_metric():
    assert M.reading("psnr", 50)["level"] == 0 and M.reading("psnr", 10)["level"] == 4
    assert M.reading("flip", 0.0)["level"] == 0 and M.reading("flip", 0.9)["level"] == 4
    assert M.reading("ssim", 1.0)["level"] == 0 and M.reading("ssim", 0.2)["level"] == 4
    assert M.reading("psnr", None) is None and M.reading("psnr", float("nan")) is None
    assert M.reading("max_diff_255", 3.0) is None
    assert "blurrier" in M.reading("freq_gain_high", 0.3)["text"]
    assert "same" in M.reading("freq_gain_high", 1.0)["text"]
    assert "more" in M.reading("freq_gain_high", 1.5)["text"]


def test_every_reported_metric_is_documented(scene, noisy):
    m, _ = M.compare_arrays(scene, noisy, use_flip=False)
    for key in M.headline_values(m):
        info = M.METRIC_INFO[key]
        assert info["better"] in ("higher", "lower", "closer to 1")
        assert info["description"] and info["name"]
    for key in ("psnr", "ssim", "flip", "mae_255", "max_diff_255", "changed_pct"):
        assert key in m["regions"]["all"] and key in M.METRIC_INFO
    for word in ("psnr", "ssim", "msssim", "flip", "mae_255", "max_diff_255", "changed_pct",
                 "freq_gain", "bands", "blockiness", "HIGHER", "LOWER"):
        assert word in M.__doc__


def test_json_clean():
    out = M.json_clean({"a": float("nan"), "b": [float("inf"), np.float32(1.5), np.int64(2)], 3: (1, 2)})
    assert out == {"a": None, "b": [None, 1.5, 2], "3": [1, 2]}
    assert math.isfinite(out["b"][1])


def test_maps_are_written(tmp_path, scene, noisy, no_flip):
    from PIL import Image
    _, mp = M.compare_arrays(scene, noisy)
    written = maps.write_maps(mp, str(tmp_path / "m"))
    assert set(written) == {"diff", "ssim"}  # no FLIP map without flip-evaluator
    for kind, entry in written.items():
        im = Image.open(tmp_path / "m" / entry["file"])
        assert im.size == (scene.shape[1], scene.shape[0]) and im.mode == "RGB"
        assert entry["legend"]
    black = maps.colorize(np.zeros((2, 2)))
    assert black.max() <= 4  # zero error is black
    assert maps.colorize(np.ones((2, 2))).min() > 150  # full error is bright
