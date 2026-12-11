"""Threshold rules: parsing, evaluation, and the exit status the CLI reports."""
import json

import pytest

from renderdiff import cli, gate, site

from conftest import save_image


def comparison(cid, **summary):
    """A report-shaped comparison, as build_site produces it."""
    base = dict(psnr=41.2, ssim=0.99, msssim=0.999, flip=0.012, mae_255=0.4, max_diff_255=8.0,
                changed_pct=3.0, freq_gain_high=0.95, freq_gain_mid=1.0, freq_gain_low=1.0,
                verdict="very close", verdict_metric="flip", identical=False)
    base.update(summary)
    return {"id": cid, "title": cid, "summary": base,
            "metrics": {"regions": {"all": {"psnr": base["psnr"], "flip": base["flip"]},
                                    "sky": {"psnr": 31.0, "flip": 0.07}}}}


def rule(text):
    return gate.parse_rule(text)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, metric, op, value, region", [
    ("flip>0.03", "flip", ">", 0.03, "all"),
    ("psnr<35", "psnr", "<", 35.0, "all"),
    ("ssim>=0.99", "ssim", ">=", 0.99, "all"),
    ("mae_255<=1.5", "mae_255", "<=", 1.5, "all"),
    ("sky/flip>0.05", "flip", ">", 0.05, "sky"),
    (" sky / psnr <= 40.5 ", "psnr", "<=", 40.5, "sky"),
    ("all/psnr<40", "psnr", "<", 40.0, "all"),
    ("max_diff_255>+8e1", "max_diff_255", ">", 80.0, "all"),
    ("changed_pct>=100", "changed_pct", ">=", 100.0, "all"),
])
def test_parse_rule_forms(text, metric, op, value, region):
    r = rule(text)
    assert (r.metric, r.op, r.value, r.region) == (metric, op, value, region)


@pytest.mark.parametrize("text, message", [
    ("", "empty"),
    ("flip", "not a rule"),
    ("flip~0.03", "not a rule"),
    ("psnr<", "not a rule"),
    ("flip>0.03>1", "not a rule"),
    ("grain<0.1", "not a known metric"),
    ("blockiness>1", "not a known metric"),  # a per-pixel map, not one number
    ("flip<1e400", "not a finite number"),
    ("sky/msssim<1", "whole image only"),
    ("sky/freq_gain_high<0.9", "whole image only"),
])
def test_parse_rule_errors(text, message):
    with pytest.raises(gate.RuleError) as e:
        rule(text)
    assert message in str(e.value)


def test_parse_rule_errors_list_the_accepted_metrics():
    with pytest.raises(gate.RuleError) as e:
        rule("grain<0.1")
    assert "flip" in str(e.value) and "psnr" in str(e.value)


def test_parse_rules_numbers_the_bad_one():
    assert [r.text for r in gate.parse_rules(["flip>0.01", "psnr<40"], "--fail-if")] == ["flip>0.01", "psnr<40"]
    with pytest.raises(gate.RuleError) as e:
        gate.parse_rules(["flip>0.01", "nope"], "--fail-if")
    assert "--fail-if[1]" in str(e.value)


@pytest.mark.parametrize("text, value, expected", [
    ("flip<=0.03", 0.03, True),
    ("flip<0.03", 0.03, False),
    ("psnr>=30", 30.0, True),
    ("psnr>30", 30.0, False),
    ("flip>0.03", 0.05, True),
    ("psnr<30", 41.0, False),
])
def test_rule_holds(text, value, expected):
    assert rule(text).holds(value) is expected


def test_condition_and_limit_use_the_metric_units():
    r = rule("psnr>45")
    assert r.condition == "psnr > 45.00 dB" and r.limit == "> 45.00 dB"
    assert rule("sky/flip<0.02").scope == "region sky"
    assert rule("flip<0.02").scope == "whole image"


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def test_evaluate_passes_and_counts():
    block = gate.evaluate([(comparison("cam1"), [rule("flip<0.03"), rule("psnr>40")])])
    assert block["passed"] is True
    assert [r["status"] for r in block["results"]] == ["pass", "pass"]
    assert block["counts"] == {"rules": 2, "checked": 2, "passed": 2, "failed": 0,
                              "unavailable": 0, "skipped": 0}


def test_evaluate_failure_names_the_comparison_and_the_limit():
    block = gate.evaluate([(comparison("cam1"), [rule("flip<0.01")])])
    assert block["passed"] is False and block["counts"]["failed"] == 1
    r = block["results"][0]
    assert r["status"] == "fail" and r["actual"] == pytest.approx(0.012)
    assert "cam1" in r["message"] and "< 0.0100" in r["message"] and "rule flip<0.01" in r["message"]


def test_rules_apply_to_every_comparison():
    block = gate.evaluate([(comparison("a"), [rule("psnr>40")]),
                           (comparison("b", psnr=20.0), [rule("psnr>40")])])
    assert [(r["comparison"], r["status"]) for r in block["results"]] == [("a", "pass"), ("b", "fail")]
    assert block["rules"] == ["psnr>40"] and block["counts"]["checked"] == 2


def test_a_region_rule_uses_the_region_value():
    c = comparison("cam1")  # whole flip 0.012, sky flip 0.07
    block = gate.evaluate([(c, [rule("sky/flip>0.05"), rule("flip>0.05")])])
    assert [(r["region"], r["status"], r["actual"]) for r in block["results"]] == [
        ("sky", "pass", pytest.approx(0.07)), ("all", "fail", pytest.approx(0.012))]


def test_a_rule_on_an_undefined_region_is_an_error():
    with pytest.raises(gate.RuleError) as e:
        gate.evaluate([(comparison("cam1"), [rule("ground/flip>0.1")])])
    assert "ground" in str(e.value) and "sky" in str(e.value)


def test_an_uncomputed_metric_leaves_the_gate_undecided():
    c = comparison("cam1", flip=None)
    block = gate.evaluate([(c, [rule("flip<0.03"), rule("psnr>40")])])
    assert [r["status"] for r in block["results"]] == ["unavailable", "pass"]
    assert block["counts"]["unavailable"] == 1 and block["passed"] is False
    assert "flip-evaluator" in block["results"][0]["message"]


def test_a_non_finite_metric_leaves_the_gate_undecided():
    """NaN must never read as a pass, and must not reach metrics.json as a bare NaN."""
    block = gate.evaluate([(comparison("cam1", psnr=float("nan")), [rule("psnr>40")])])
    r = block["results"][0]
    assert r["status"] == "unavailable" and r["actual"] is None
    assert "not a finite number" in r["message"]
    assert block["passed"] is False
    json.dumps(block, allow_nan=False)


def test_allow_missing_skips_instead_of_failing():
    block = gate.evaluate([(comparison("cam1", flip=None), [rule("flip<0.03")])], allow_missing=True)
    assert block["results"][0]["status"] == "skipped" and block["passed"] is True
    assert block["counts"]["skipped"] == 1 and block["allow_missing"] is True
    assert block["results"][0]["actual"] is None


def test_validate_rejects_a_region_the_comparison_lacks():
    specs = [site.Spec(a_path="a.png", b_path="b.png", id="cam1", regions={"sky": (0, 0, 1, 0.4)},
                       checks=[rule("sky/flip>0.05")]),
             site.Spec(a_path="a.png", b_path="b.png", id="cam2", checks=[rule("sky/flip>0.05")])]
    with pytest.raises(gate.RuleError) as e:
        gate.validate(specs)
    assert "cam2" in str(e.value) and "regions: none" in str(e.value)


def test_format_lines_report_every_result():
    block = gate.evaluate([(comparison("a"), [rule("psnr>40")]), (comparison("b", psnr=1.0), [rule("psnr>40")])])
    lines = gate.format_lines(block)
    assert lines[0] == "checks: 1 of 2 rule(s) failed"
    assert lines[1].startswith("  pass") and lines[2].startswith("  fail")


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def test_manifest_checks_are_parsed_for_the_whole_run_and_per_comparison():
    meta, specs = site.parse_manifest({"checks": ["flip>0.03"],
                                       "comparisons": [{"a": "x.png", "b": "y.png"},
                                                       {"a": "x.png", "b": "z.png", "checks": ["psnr>30"]}]})
    assert [r.text for r in specs[0].checks] == ["flip>0.03"]
    assert [r.text for r in specs[1].checks] == ["flip>0.03", "psnr>30"]


@pytest.mark.parametrize("doc, message", [
    ({"checks": "flip>0.03", "comparisons": []}, "checks must be a list"),
    ({"checks": ["flip"], "comparisons": []}, "checks[0]"),
    ({"comparisons": [{"a": "x.png", "b": "y.png", "checks": ["grain<1"]}]}, "comparisons[0].checks"),
    ({"comparisons": [{"a": "x.png", "b": "y.png", "checks": {"flip": 0.03}}]}, "must be a list of rules"),
])
def test_manifest_check_errors_say_where(doc, message):
    with pytest.raises(site.ManifestError) as e:
        site.parse_manifest(doc)
    assert message in str(e.value)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

@pytest.fixture
def images(tmp_path, scene, blurred):
    return (save_image(scene, tmp_path / "a.png"), save_image(blurred, tmp_path / "b.png"),
            save_image(scene, tmp_path / "same.png"))


def test_compare_passes_when_the_rule_holds(images):
    a, _, same = images
    assert cli.main(["compare", a, same, "-q", "--fail-if", "psnr>50"]) == 0


def test_compare_fails_with_status_3(images, capsys):
    a, b, _ = images
    assert cli.main(["compare", a, b, "-q", "--fail-if", "psnr>45", "--no-flip"]) == 3
    assert "gate failed" in capsys.readouterr().err


def test_compare_without_rules_has_no_checks_block(images, tmp_path, capsys):
    a, b, _ = images
    out = tmp_path / "site"
    assert cli.main(["compare", a, b, "-q", "-o", str(out), "--no-flip"]) == 0
    assert "checks" not in json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert "checks:" not in capsys.readouterr().out


def test_a_malformed_rule_is_a_usage_error(images, capsys):
    a, b, _ = images
    assert cli.main(["compare", a, b, "-q", "--fail-if", "flip~0.03"]) == 2
    assert "--fail-if[0]" in capsys.readouterr().err


def test_a_region_rule_without_that_region_writes_nothing(images, tmp_path, capsys):
    a, b, _ = images
    out = tmp_path / "site"
    assert cli.main(["compare", a, b, "-q", "-o", str(out), "--fail-if", "sky/flip>0.1"]) == 2
    assert "region 'sky'" in capsys.readouterr().err
    assert not out.exists()  # checked before any image is measured


def test_an_unchecked_metric_errors_unless_missing_is_allowed(images, capsys):
    a, b, _ = images
    assert cli.main(["compare", a, b, "-q", "--no-flip", "--fail-if", "flip<0.01"]) == 2
    assert "could not be checked" in capsys.readouterr().err
    assert cli.main(["compare", a, b, "-q", "--no-flip", "--fail-if", "flip<0.01",
                     "--allow-missing"]) == 0
    assert "skipped" in capsys.readouterr().out


def test_build_reports_checks_in_the_manifest_and_combines_cli_rules(tmp_path, capsys, scene, blurred):
    save_image(scene, tmp_path / "a.png")
    save_image(blurred, tmp_path / "b.png")
    manifest = {"checks": ["psnr>20"],
                "comparisons": [{"id": "blur", "a": "a.png", "b": "b.png", "checks": ["flip<0.02"]}]}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    out = tmp_path / "site"
    assert cli.main(["build", str(path), "-o", str(out), "-q", "--no-flip", "--fail-if", "ssim>0.9"]) == 3

    report = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert report["checks"]["rules"] == ["psnr>20", "flip<0.02", "ssim>0.9"]
    assert {r["rule"] for r in report["checks"]["results"]} == {"psnr>20", "flip<0.02", "ssim>0.9"}
    statuses = {r["rule"]: r["status"] for r in report["checks"]["results"]}
    assert statuses == {"psnr>20": "pass", "ssim>0.9": "fail", "flip<0.02": "unavailable"}
    assert report["checks"]["passed"] is False
    text = capsys.readouterr().out
    assert "checks: 1 of 2 rule(s) failed, 1 rule(s) could not be checked" in text


def test_json_output_carries_the_checks(images, capsys):
    a, b, _ = images
    assert cli.main(["compare", a, b, "-q", "--fail-if", "flip<0.01", "--json"]) == 3
    report = json.loads(capsys.readouterr().out)
    assert report["checks"]["passed"] is False
    assert report["checks"]["results"][0]["status"] == "fail"
    # the block must survive strict JSON: no NaN, no Infinity
    json.dumps(report, allow_nan=False)


def test_the_gate_message_does_not_repeat_the_rule_value():
    block = gate.evaluate([(comparison("cam1"), [rule("mae_255<0.1")])])
    message = block["results"][0]["message"]
    assert message.count("< 0.10") == 1 and "mae_255 is 0.40 /255" in message
