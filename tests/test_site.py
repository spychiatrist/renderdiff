import json
import os
import re

import pytest

from renderdiff import cli, site
from renderdiff.site import ManifestError

from conftest import save_image


def strict_json(path):
    def no_constants(name):
        raise AssertionError("non-standard JSON constant %s in %s" % (name, path))
    with open(path, encoding="utf-8") as f:
        return json.load(f, parse_constant=no_constants)


@pytest.fixture
def pairs(tmp_path, scene, blurred, noisy):
    src = tmp_path / "src"
    (src / "before").mkdir(parents=True)
    (src / "after").mkdir()
    save_image(scene, src / "before" / "cam1.png")
    save_image(scene, src / "before" / "cam2.png")
    save_image(blurred, src / "after" / "cam1.png")
    save_image(noisy, src / "after" / "cam2.jpg", quality=85)
    manifest = {
        "title": "Test run",
        "description": "synthetic",
        "labels": {"a": "main", "b": "branch"},
        "regions": {"top": [0, 0, 1, 0.5]},
        "comparisons": [
            {"id": "cam1", "title": "Camera 1", "group": "Blur", "notes": "blurred <b>copy</b>",
             "a": "before/cam1.png", "b": {"path": "after/cam1.png", "label": "blurred"},
             "regions": {"centre": [0.25, 0.25, 0.75, 0.75]},
             "stats": {"GPU ms": {"a": 12.3, "b": 10.1, "unit": "ms", "better": "lower"},
                       "Draw calls": [1520, 1498], "Build": "abc123"}},
            {"title": "Camera 2", "a": {"path": "before/cam2.png"}, "b": {"path": "after/cam2.jpg"}},
            {"title": "Camera 2", "a": "before/cam2.png", "b": "before/cam2.png"},
        ],
    }
    path = src / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return src, str(path)


def test_site_builds_from_a_manifest(tmp_path, pairs):
    src, manifest = pairs
    out = tmp_path / "site"
    assert cli.main(["build", manifest, "-o", str(out), "-q"]) == 0

    for name in ("index.html", "data.js", "data.json", "metrics.json"):
        assert (out / name).is_file(), name
    data = strict_json(out / "data.json")
    report = strict_json(out / "metrics.json")

    # data.js is the same data as a script, so index.html works from file:// without a server
    js = (out / "data.js").read_text(encoding="utf-8")
    assert js.startswith("window.RENDERDIFF_DATA = ") and js.rstrip().endswith(";")
    assert json.loads(js[len("window.RENDERDIFF_DATA = "):].rstrip().rstrip(";")) == data

    ids = [c["id"] for c in data["comparisons"]]
    assert ids == ["cam1", "Camera-2", "Camera-2-2"]
    assert data["title"] == "Test run" and report["title"] == "Test run"
    for c in data["comparisons"]:
        for rel in (c["a"]["src"], c["b"]["src"], c["maps"]["diff"]["src"], c["maps"]["ssim"]["src"]):
            assert (out / rel).is_file(), rel
        if data["flip_available"]:
            assert (out / c["maps"]["flip"]["src"]).is_file()
        else:
            assert "flip" not in c["maps"] and "flip-evaluator" in data["flip_note"]
    assert data["comparisons"][1]["b"]["src"].endswith(".jpg")  # JPEG copied as is

    c1, c2, c3 = report["comparisons"]
    assert c1["a"]["label"] == "main" and c1["b"]["label"] == "blurred"
    assert c2["b"]["label"] == "branch"
    assert list(c1["metrics"]["regions"]) == ["all", "top", "centre"]
    assert list(c2["metrics"]["regions"]) == ["all", "top"]
    assert c1["stats"] == [
        {"name": "GPU ms", "a": 12.3, "b": 10.1, "unit": "ms", "better": "lower"},
        {"name": "Draw calls", "a": 1520, "b": 1498},
        {"name": "Build", "value": "abc123"},
    ]
    assert c1["summary"]["freq_gain_high"] < 0.5
    assert c3["summary"]["identical"] is True and c3["summary"]["psnr"] == 99.0
    assert c3["summary"]["verdict"] == "looks identical"
    assert set(report["how_to_read"]["metrics"]) >= {"psnr", "ssim", "msssim", "flip", "mae_255"}
    assert report["how_to_read"]["metrics"]["psnr"]["better"] == "higher"
    assert report["how_to_read"]["metrics"]["flip"]["better"] == "lower"

    # nothing in the output points back at the machine that built it
    for name in ("data.json", "data.js", "metrics.json", "index.html"):
        text = (out / name).read_text(encoding="utf-8")
        assert str(tmp_path) not in text, name
        assert os.path.expanduser("~") not in text, name


def test_viewer_is_self_contained():
    html = open(site.VIEWER_HTML, encoding="utf-8").read()
    urls = set(re.findall(r"https?://[^\s\"'<>)]+", html))
    assert urls <= {"http://www.w3.org/2000/svg"}, urls  # no CDN, no fonts, no trackers
    assert '<script src="data.js"></script>' in html
    assert "data.json" in html  # fetch fallback when served over HTTP
    assert "prefers-color-scheme" in html
    assert not re.search(r"<link[^>]+href=", html)
    assert "@import" not in html


def test_compare_prints_a_summary_and_json(tmp_path, capsys, scene, blurred):
    a, b = save_image(scene, tmp_path / "a.png"), save_image(blurred, tmp_path / "b.png")
    assert cli.main(["compare", a, b, "-q", "--label", "before", "--label", "after",
                     "--region", "left=0,0,0.5,1"]) == 0
    text = capsys.readouterr().out
    assert "PSNR" in text and "higher is better" in text and "lower is better" in text
    assert "region left" in text and "blurrier" in text

    assert cli.main(["compare", a, b, "-q", "--json", "--no-flip"]) == 0
    report = json.loads(capsys.readouterr().out)
    c = report["comparisons"][0]
    assert c["summary"]["flip"] is None and c["summary"]["verdict_metric"] == "psnr"
    assert "--no-flip" in report["flip_note"]
    assert "maps" not in c  # nothing is kept on disk without -o

    out = tmp_path / "one"
    assert cli.main(["compare", a, b, "-q", "-o", str(out)]) == 0
    assert (out / "index.html").is_file() and (out / "metrics.json").is_file()
    assert len(os.listdir(out / "maps")) == 1


def test_size_mismatch_builds_and_is_flagged(tmp_path, capsys, scene):
    from PIL import Image
    a = save_image(scene, tmp_path / "a.png")
    b = str(tmp_path / "b.png")
    Image.open(a).resize((scene.shape[1] // 2, scene.shape[0] // 2)).save(b)
    out = tmp_path / "site"
    assert cli.main(["compare", a, b, "-q", "-o", str(out), "--no-flip"]) == 0
    assert "resized" in capsys.readouterr().out
    c = strict_json(out / "data.json")["comparisons"][0]
    assert any("resized" in w for w in c["warnings"])
    assert c["metrics"]["resized_b_from"] == [scene.shape[1] // 2, scene.shape[0] // 2]
    assert c["b"]["size"] == [scene.shape[1] // 2, scene.shape[0] // 2]  # the size it came in
    with Image.open(out / c["b"]["src"]) as shown:  # the viewer gets B at A's size
        assert shown.size == (scene.shape[1], scene.shape[0])


def test_dirs_pairs_matching_names(tmp_path, capsys, scene, blurred, noisy):
    a_dir, b_dir = tmp_path / "A", tmp_path / "B"
    (a_dir / "night").mkdir(parents=True)
    (b_dir / "night").mkdir(parents=True)
    save_image(scene, a_dir / "one.png")
    save_image(blurred, b_dir / "one.jpg", quality=90)  # same name, other extension
    save_image(scene, a_dir / "night" / "two.png")
    save_image(noisy, b_dir / "night" / "two.png")
    save_image(scene, a_dir / "only_a.png")
    save_image(scene, b_dir / "only_b.png")
    (a_dir / "readme.txt").write_text("not an image")

    specs, warnings = site.pair_dirs(str(a_dir), str(b_dir))
    assert [(s.id, s.group, s.title) for s in specs] == [("night-two", "night", "two"), ("one", "", "one")]
    assert len(warnings) == 2 and "only_a.png" in warnings[0] and "only_b.png" in warnings[1]

    out = tmp_path / "site"
    assert cli.main(["dirs", str(a_dir), str(b_dir), "-o", str(out), "-q", "--no-flip",
                     "--label", "old", "--label", "new"]) == 0
    capsys.readouterr()
    data = strict_json(out / "data.json")
    assert [c["id"] for c in data["comparisons"]] == ["night-two", "one"]
    assert data["comparisons"][0]["a"]["label"] == "old" and data["comparisons"][0]["b"]["label"] == "new"
    assert len(data["warnings"]) == 2
    assert data["title"] == "A vs B"


def test_cli_errors_are_reported_not_raised(tmp_path, capsys, scene):
    a = save_image(scene, tmp_path / "a.png")
    assert cli.main(["compare", a, str(tmp_path / "missing.png"), "-q"]) == 1
    assert "not found" in capsys.readouterr().err
    assert cli.main(["compare", a, a, "-q", "--region", "all=0,0,1,1"]) == 1
    assert "reserved" in capsys.readouterr().err
    (tmp_path / "empty_a").mkdir()
    (tmp_path / "empty_b").mkdir()
    assert cli.main(["dirs", str(tmp_path / "empty_a"), str(tmp_path / "empty_b"), "-o", str(tmp_path / "s")]) == 1
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert cli.main(["build", str(bad), "-o", str(tmp_path / "s")]) == 1
    notimg = tmp_path / "notimg.png"
    notimg.write_text("hello")
    assert cli.main(["compare", a, str(notimg), "-q"]) == 1


@pytest.mark.parametrize("doc, message", [
    ({"nope": []}, "comparisons"),
    ([{"b": "x.png"}], 'missing "a"'),
    ([{"a": "x.png", "b": 5}], "must be a path"),
    ([{"a": "x.png", "b": "y.png", "regions": {"r": [0, 0, 2, 1]}}], "regions"),
    ([{"a": "x.png", "b": "y.png", "stats": [1, 2]}], "stats"),
    ([{"a": "x.png", "b": "y.png", "stats": {"t": {"a": 1, "b": 2, "better": "faster"}}}], "better"),
    ([{"a": "x.png", "b": "y.png", "stats": {"t": [1, 2, 3]}}], "[a, b]"),
])
def test_manifest_errors_say_what_is_wrong(doc, message):
    with pytest.raises(ManifestError) as e:
        site.parse_manifest(doc)
    assert message in str(e.value)


def test_manifest_as_a_plain_list(tmp_path):
    meta, specs = site.parse_manifest([{"a": "one.png", "b": "two.png"}], str(tmp_path))
    assert meta["title"] == "renderdiff"
    assert specs[0].a_path == str(tmp_path / "one.png") and specs[0].title == "one"
    assert specs[0].a_label == "A" and specs[0].b_label == "B" and specs[0].stats == []
