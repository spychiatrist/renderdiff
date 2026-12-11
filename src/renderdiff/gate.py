"""Pass/fail thresholds: rules, evaluation, and the block that goes into metrics.json.

A rule is ``[<region>/]<metric><op><value>``, for example ``flip>0.03``,
``psnr<35``, ``sky/flip>0.05`` or ``freq_gain_high<0.9``. A rule holds when the
measured value satisfies the comparison it states; the run passes when every
rule holds for every comparison it applies to.

This is the explicit gate. The plain-language readings in :mod:`metrics` stay
rules of thumb: they sort and orient, they do not decide.

Rules are checked against the whole image unless they name a region, in which
case they use that comparison's region numbers. A region a comparison does not
define is an error, never a silent pass, and a metric that was not computed
(FLIP without the optional package, MS-SSIM on a tiny image) makes the gate
undecided unless the caller allows missing values.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import metrics as _metrics

WHOLE = _metrics.WHOLE

# Metrics with a value per region (the first seven entries of METRIC_INFO).
REGION_METRICS: Tuple[str, ...] = ("psnr", "ssim", "flip", "mae_255", "max_diff_255", "changed_pct")
# Every metric that has one formatted number per comparison (site.summary_of);
# METRIC_INFO also describes list-shaped metrics (bands, blockiness), which no
# single value can be thresholded on.
GATE_METRICS: Tuple[str, ...] = tuple(_metrics.FORMATS)
OPS: Tuple[str, ...] = ("<", "<=", ">", ">=")

_RULE_RE = re.compile(
    r"^(?:(?P<region>[^/]+?)\s*/\s*)?(?P<metric>[A-Za-z_][A-Za-z0-9_]*)"
    r"\s*(?P<op><=|>=|<|>)\s*"
    r"(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)$"
)


class RuleError(ValueError):
    """A rule is malformed, names an unknown metric or region, or cannot be checked."""


@dataclass(frozen=True)
class Rule:
    """One threshold, as written and parsed."""

    text: str
    metric: str
    op: str
    value: float
    region: str = WHOLE

    def holds(self, value: float) -> bool:
        """True when a measured value satisfies the rule."""
        if self.op == "<":
            return value < self.value
        if self.op == "<=":
            return value <= self.value
        if self.op == ">":
            return value > self.value
        return value >= self.value

    @property
    def scope(self) -> str:
        return "whole image" if self.region == WHOLE else "region %s" % self.region

    @property
    def condition(self) -> str:
        """The rule with its value in the metric's own units, for messages."""
        return "%s %s %s" % (self.metric, self.op, _metrics.format_value(self.metric, self.value))

    @property
    def limit(self) -> str:
        """Only the operator and the limit, in the metric's units: '> 45.00 dB'."""
        return "%s %s" % (self.op, _metrics.format_value(self.metric, self.value))


def parse_rule(text: Any) -> Rule:
    """Parse one rule, raising :class:`RuleError` with the reason and the accepted metrics."""
    raw = str(text).strip()
    if not raw:
        raise RuleError("an empty rule is not allowed")
    m = _RULE_RE.match(raw)
    if not m:
        raise RuleError(
            "%r is not a rule; write [region/]metric<op>value, for example flip>0.03 or sky/psnr<35 "
            "(metrics: %s)" % (raw, ", ".join(GATE_METRICS)))
    metric = m.group("metric")
    if metric not in GATE_METRICS:
        raise RuleError("%r: %r is not a known metric (metrics: %s)"
                        % (raw, metric, ", ".join(GATE_METRICS)))
    region = (m.group("region") or "").strip() or WHOLE
    if region != WHOLE and metric not in REGION_METRICS:
        raise RuleError("%r: %s is measured on the whole image only, so it cannot be checked for "
                        "region %r (per-region metrics: %s)"
                        % (raw, metric, region, ", ".join(REGION_METRICS)))
    value = float(m.group("value"))
    if not math.isfinite(value):
        raise RuleError("%r: %s is not a finite number" % (raw, m.group("value")))
    return Rule(text=raw, metric=metric, op=m.group("op"), value=value, region=region)


def parse_rules(texts: Optional[Iterable[Any]], where: str = "rules") -> List[Rule]:
    """Parse a list of rules, prefixing each error with its position."""
    out: List[Rule] = []
    for i, text in enumerate(texts or []):
        try:
            out.append(parse_rule(text))
        except RuleError as e:
            raise RuleError("%s[%d]: %s" % (where, i, e))
    return out


def validate(specs: Iterable[Any]) -> None:
    """Check every rule's region against the regions its comparison actually defines.

    Runs before any image is measured, so a typo in a region name costs a usage
    error instead of a full build followed by a confusing verdict.
    """
    for s in specs:
        for rule in getattr(s, "checks", []) or []:
            if rule.region != WHOLE and rule.region not in (s.regions or {}):
                name = s.id or s.title or (s.a_path if hasattr(s, "a_path") else "comparison")
                defined = ", ".join(sorted(s.regions or {})) or "none"
                raise RuleError("%s: rule %r names region %r, which that comparison does not define "
                                "(regions: %s)" % (name, rule.text, rule.region, defined))


def _measurement(comparison: Mapping[str, Any], rule: Rule) -> Optional[float]:
    """The number a rule is about: whole-image summary, or one region's value."""
    if rule.region == WHOLE:
        return (comparison.get("summary") or {}).get(rule.metric)
    regions = (comparison.get("metrics") or {}).get("regions") or {}
    if rule.region not in regions:
        defined = ", ".join(sorted(regions)) or "none"
        raise RuleError("%s: rule %r names region %r, which that comparison does not define "
                        "(regions: %s)" % (comparison.get("id") or "?", rule.text, rule.region, defined))
    return regions[rule.region].get(rule.metric)


def _not_computed(metric: str, non_finite: bool = False) -> str:
    name = _metrics.METRIC_INFO[metric]["name"]
    if non_finite:
        return "%s is not a finite number for this comparison" % name
    if metric == "flip":
        return "FLIP was not computed (flip-evaluator is not installed, or FLIP was disabled)"
    if metric == "msssim":
        return "MS-SSIM was not computed (the image is too small)"
    return "%s was not computed for this comparison" % name


def _result(comparison_id: str, rule: Rule, actual: Optional[float], status: str,
            non_finite: bool = False) -> Dict[str, Any]:
    if status == "pass":
        message = "%s: %s is %s (rule %s)" % (
            comparison_id, rule.metric, _metrics.format_value(rule.metric, actual), rule.text)
    elif status == "fail":
        message = "%s: %s is %s, needs %s (rule %s)" % (
            comparison_id, rule.metric, _metrics.format_value(rule.metric, actual), rule.limit, rule.text)
    elif status == "skipped":
        message = "%s: %s, so %r was skipped" % (
            comparison_id, _not_computed(rule.metric, non_finite), rule.text)
    else:
        message = "%s: %s, so %r could not be checked" % (
            comparison_id, _not_computed(rule.metric, non_finite), rule.text)
    return {
        "comparison": comparison_id,
        "rule": rule.text,
        "metric": rule.metric,
        "region": rule.region,
        "op": rule.op,
        "value": rule.value,
        "actual": actual,
        "status": status,
        "message": message,
    }


def evaluate(pairs: Sequence[Tuple[Mapping[str, Any], Sequence[Rule]]],
             allow_missing: bool = False) -> Dict[str, Any]:
    """Apply rules to comparisons and return the checks block for the report.

    ``pairs`` is ``(comparison, rules)`` in report shape: each comparison needs
    an ``id``, its ``summary`` and ``metrics.regions``. A rule whose metric is
    null is ``unavailable``, or ``skipped`` when ``allow_missing`` is set; the
    run only passes when nothing failed and nothing was left unchecked.
    """
    results: List[Dict[str, Any]] = []
    rules_seen: List[str] = []
    for comparison, rules in pairs:
        cid = str(comparison.get("id") or comparison.get("title") or "?")
        for rule in rules:
            if rule.text not in rules_seen:
                rules_seen.append(rule.text)
            actual = _measurement(comparison, rule)
            non_finite = actual is not None and not math.isfinite(float(actual))
            if actual is None or non_finite:  # an undecidable number never counts as a pass
                status = "skipped" if allow_missing else "unavailable"
            else:
                status = "pass" if rule.holds(float(actual)) else "fail"
            results.append(_result(cid, rule, None if actual is None or non_finite else float(actual),
                                   status, non_finite))
    failed = sum(1 for r in results if r["status"] == "fail")
    unavailable = sum(1 for r in results if r["status"] == "unavailable")
    skipped = sum(1 for r in results if r["status"] == "skipped")
    checked = sum(1 for r in results if r["status"] in ("pass", "fail"))
    return {
        "rules": rules_seen,
        "results": results,
        "counts": {"rules": len(rules_seen), "checked": checked, "passed": checked - failed,
                   "failed": failed, "unavailable": unavailable, "skipped": skipped},
        "allow_missing": bool(allow_missing),
        "passed": failed == 0 and unavailable == 0,
    }


def verdict_text(checks: Mapping[str, Any]) -> str:
    """One line: the outcome of the gate, with the numbers behind it."""
    c = checks["counts"]
    parts = []
    if c["failed"]:
        parts.append("%d of %d rule(s) failed" % (c["failed"], c["checked"]))
    if c["unavailable"]:
        parts.append("%d rule(s) could not be checked" % c["unavailable"])
    if parts:
        return ", ".join(parts)
    if not c["checked"]:
        return "no rule was checked (%d skipped)" % c["skipped"]
    if c["skipped"]:
        return "all %d checked rule(s) passed, %d skipped" % (c["checked"], c["skipped"])
    return "all %d rule(s) passed" % c["checked"]


def format_lines(checks: Mapping[str, Any]) -> List[str]:
    """Text summary of a checks block, one line per rule result."""
    c = checks["counts"]
    lines = ["checks: %s" % verdict_text(checks)]
    for r in checks["results"]:
        lines.append("  %-5s %s" % (r["status"], r["message"]))
    return lines
