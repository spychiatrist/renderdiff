"""Build a static comparison site: index.html, data, images, error maps, metrics.json.

Output layout (everything relative, so the folder can be opened from disk or hosted):

  index.html          the viewer (one file, no dependencies)
  data.js             the viewer's data as a script, so index.html works from file://
  data.json           the same data as plain JSON
  metrics.json        every number per comparison, with metric descriptions
  images/<id>/a.*     image A, copied (PNG/JPEG) or converted to PNG
  images/<id>/b.*     image B, as compared (resized to A's size if it differed)
  maps/<id>/diff.png  absolute difference map (always)
  maps/<id>/ssim.png  SSIM map
  maps/<id>/flip.png  FLIP map (when flip-evaluator is installed)
"""
from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from . import gate as _gate
from . import maps as _maps
from . import metrics as _metrics

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".tga")
VIEWER_HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer", "index.html")


class ManifestError(ValueError):
    """The manifest is missing something or has a value of the wrong shape."""


@dataclass
class Spec:
    """One comparison to run: two image files plus what to show next to them."""
    a_path: str
    b_path: str
    id: str = ""
    title: str = ""
    group: str = ""
    notes: str = ""
    a_label: str = "A"
    b_label: str = "B"
    a_source: str = ""  # the path as the caller wrote it, for display
    b_source: str = ""
    regions: Dict[str, Sequence[float]] = field(default_factory=dict)
    stats: List[Dict[str, Any]] = field(default_factory=list)
    checks: List[_gate.Rule] = field(default_factory=list)  # pass/fail rules for this comparison


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(text)).strip("-.") or "comparison"


def normalize_stats(stats: Any, where: str = "stats") -> List[Dict[str, Any]]:
    """Turn the free-form ``stats`` mapping into rows for the A vs B table.

    Accepted values per key: a scalar (shown once, applies to both sides),
    ``[a, b]``, or ``{"a": ..., "b": ..., "unit": "ms", "better": "lower"}``.
    """
    if stats is None:
        return []
    if not isinstance(stats, Mapping):
        raise ManifestError("%s must be an object of name: value pairs" % where)
    rows: List[Dict[str, Any]] = []
    for name, v in stats.items():
        row: Dict[str, Any] = {"name": str(name)}
        if isinstance(v, Mapping):
            unknown = set(v) - {"a", "b", "unit", "better", "value"}
            if unknown:
                raise ManifestError("%s[%r]: unknown keys %s" % (where, name, sorted(unknown)))
            if v.get("better") not in (None, "lower", "higher"):
                raise ManifestError('%s[%r]: "better" must be "lower" or "higher"' % (where, name))
            row.update({k: v[k] for k in ("a", "b", "value", "unit", "better") if v.get(k) is not None})
        elif isinstance(v, (list, tuple)):
            if len(v) != 2:
                raise ManifestError("%s[%r]: a list must be [a, b]" % (where, name))
            row.update(a=v[0], b=v[1])
        else:
            row["value"] = v
        rows.append(row)
    return rows


def _side(value: Any, default_label: str, base_dir: str, where: str) -> Tuple[str, str, str]:
    if isinstance(value, str):
        path, label = value, default_label
    elif isinstance(value, Mapping) and isinstance(value.get("path"), str):
        path, label = value["path"], str(value.get("label") or default_label)
    else:
        raise ManifestError('%s must be a path or {"path": ..., "label": ...}' % where)
    return os.path.normpath(os.path.join(base_dir, os.path.expanduser(path))), label, path


def load_manifest(path: str) -> Tuple[Dict[str, Any], List[Spec]]:
    """Read a manifest file. Returns (meta, specs). Image paths are relative to the manifest."""
    with open(path, encoding="utf-8") as f:
        try:
            doc = json.load(f)
        except json.JSONDecodeError as e:
            raise ManifestError("%s is not valid JSON: %s" % (path, e))
    return parse_manifest(doc, os.path.dirname(os.path.abspath(path)))


def _rule_list(value: Any, where: str) -> List[_gate.Rule]:
    """Parse a ``checks`` list, reporting bad rules against the key that holds them."""
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ManifestError('%s must be a list of rules, for example ["flip>0.03"]' % where)
    try:
        return _gate.parse_rules(value, where)
    except _gate.RuleError as e:
        raise ManifestError(str(e))


def parse_manifest(doc: Any, base_dir: str = ".") -> Tuple[Dict[str, Any], List[Spec]]:
    if isinstance(doc, list):
        doc = {"comparisons": doc}
    if not isinstance(doc, Mapping) or not isinstance(doc.get("comparisons"), list):
        raise ManifestError('the manifest must be a list of comparisons or an object with a "comparisons" list')
    labels = doc.get("labels") or {}
    try:
        default_regions = _metrics.normalize_regions(doc.get("regions"))
    except (ValueError, TypeError, AttributeError) as e:
        raise ManifestError("regions: %s" % e)
    default_checks = _rule_list(doc.get("checks"), "checks")
    meta = {"title": str(doc.get("title") or "renderdiff"), "description": str(doc.get("description") or "")}
    specs: List[Spec] = []
    for i, c in enumerate(doc["comparisons"]):
        where = "comparisons[%d]" % i
        if not isinstance(c, Mapping):
            raise ManifestError("%s must be an object" % where)
        if c.get("id") or c.get("title"):
            where += " (%s)" % (c.get("id") or c.get("title"))
        for key in ("a", "b"):
            if key not in c:
                raise ManifestError('%s: missing "%s"' % (where, key))
        a_path, a_label, a_src = _side(c["a"], str(labels.get("a") or "A"), base_dir, where + ".a")
        b_path, b_label, b_src = _side(c["b"], str(labels.get("b") or "B"), base_dir, where + ".b")
        regions = dict(default_regions)
        try:
            regions.update(_metrics.normalize_regions(c.get("regions")))
        except (ValueError, TypeError, AttributeError) as e:
            raise ManifestError("%s.regions: %s" % (where, e))
        title = str(c.get("title") or c.get("id") or os.path.splitext(os.path.basename(a_path))[0])
        specs.append(Spec(a_path=a_path, b_path=b_path, id=str(c.get("id") or ""), title=title,
                          group=str(c.get("group") or ""), notes=str(c.get("notes") or ""),
                          a_label=a_label, b_label=b_label, a_source=a_src, b_source=b_src,
                          regions=regions, stats=normalize_stats(c.get("stats"), where + ".stats"),
                          checks=list(default_checks) + _rule_list(c.get("checks"), where + ".checks")))
    return meta, specs


# ---------------------------------------------------------------------------
# Two directories
# ---------------------------------------------------------------------------

def _scan(root: str) -> Dict[str, str]:
    found: Dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            stem, ext = os.path.splitext(name)
            if ext.lower() in IMAGE_EXTENSIONS and not name.startswith("."):
                rel = os.path.relpath(os.path.join(dirpath, name), root)
                found.setdefault(os.path.splitext(rel)[0].replace(os.sep, "/"), rel)
    return found


def pair_dirs(a_dir: str, b_dir: str, a_label: str = "A", b_label: str = "B",
              regions: Optional[Mapping[str, Sequence[float]]] = None) -> Tuple[List[Spec], List[str]]:
    """Pair image files with the same relative name (extension ignored) in two folders.

    Returns (specs, warnings). Sub-folders become groups. Files present on one
    side only are reported in warnings.
    """
    fa, fb = _scan(a_dir), _scan(b_dir)
    specs = []
    for key in sorted(set(fa) & set(fb)):
        group, _, stem = key.rpartition("/")
        specs.append(Spec(a_path=os.path.join(a_dir, fa[key]), b_path=os.path.join(b_dir, fb[key]),
                          id=slugify(key), title=stem, group=group, a_label=a_label, b_label=b_label,
                          a_source=fa[key].replace(os.sep, "/"), b_source=fb[key].replace(os.sep, "/"),
                          regions=dict(regions or {})))
    warnings = []
    only_a, only_b = sorted(set(fa) - set(fb)), sorted(set(fb) - set(fa))
    if only_a:
        warnings.append("%d file(s) only in A, skipped: %s" % (len(only_a), ", ".join(fa[k] for k in only_a)))
    if only_b:
        warnings.append("%d file(s) only in B, skipped: %s" % (len(only_b), ", ".join(fb[k] for k in only_b)))
    return specs, warnings


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def _to_uint8(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _put_image(src: str, arr: np.ndarray, info: Mapping[str, Any], dst_base: str, as_compared: bool) -> str:
    """Copy a browser-friendly original, or write the compared pixels as PNG. Returns the file name."""
    ext = {"PNG": ".png", "JPEG": ".jpg"}.get(info.get("format") or "")
    if ext and not as_compared:
        shutil.copyfile(src, dst_base + ext)
        return os.path.basename(dst_base + ext)
    Image.fromarray(_to_uint8(arr)).save(dst_base + ".png")
    return os.path.basename(dst_base + ".png")


def _assign_ids(specs: Sequence[Spec]) -> List[str]:
    """A unique, file-system and URL friendly id per comparison."""
    used: set = set()
    ids = []
    for s in specs:
        base = slugify(s.id or s.title or os.path.splitext(os.path.basename(s.a_path))[0])
        cid, n = base, 1
        while cid in used:
            n += 1
            cid = "%s-%d" % (base, n)
        used.add(cid)
        ids.append(cid)
    return ids


def summary_of(entry: Mapping[str, Any]) -> Dict[str, Any]:
    """The whole-image numbers of one built comparison, flat, plus the verdict."""
    m = entry["metrics"]
    out: Dict[str, Any] = dict(_metrics.headline_values(m))
    out["verdict"] = m["verdict"]["text"]
    out["verdict_metric"] = m["verdict"]["metric"]
    out["identical"] = m["identical"]
    return out


def build_site(specs: Sequence[Spec], out_dir: str, title: str = "renderdiff", description: str = "",
               use_flip: bool = True, warnings: Optional[Sequence[str]] = None,
               log: Optional[Callable[[str], None]] = None,
               allow_missing: bool = False) -> Dict[str, Any]:
    """Run every comparison and write the static site into out_dir. Returns the metrics.json content.

    With ``checks`` rules on the specs, the returned report also carries a
    ``checks`` block: every rule result, and whether the run passed.
    """
    from . import __version__

    if not specs:
        raise ValueError("nothing to compare")
    say = log or (lambda s: None)
    for s in specs:
        for p in (s.a_path, s.b_path):
            if not os.path.isfile(p):
                raise FileNotFoundError("image not found: %s" % p)
    os.makedirs(out_dir, exist_ok=True)
    ids = _assign_ids(specs)
    entries: List[Dict[str, Any]] = []
    for n, (cid, s) in enumerate(zip(ids, specs), 1):
        say("[%d/%d] %s" % (n, len(specs), s.title or cid))
        r = _metrics.compare_files(s.a_path, s.b_path, s.regions, use_flip)
        img_dir = os.path.join(out_dir, "images", cid)
        os.makedirs(img_dir, exist_ok=True)
        a_file = _put_image(s.a_path, r["a"], r["a_info"], os.path.join(img_dir, "a"), False)
        b_file = _put_image(s.b_path, r["b"], r["b_info"], os.path.join(img_dir, "b"),
                            r["metrics"]["resized_b_from"] is not None)
        written = _maps.write_maps(r["maps"], os.path.join(out_dir, "maps", cid))
        entries.append({
            "id": cid,
            "title": s.title or cid,
            "group": s.group,
            "notes": s.notes,
            "a": {"src": "images/%s/%s" % (cid, a_file), "label": s.a_label,
                  "source": s.a_source or os.path.basename(s.a_path), "size": r["a_info"]["size"]},
            "b": {"src": "images/%s/%s" % (cid, b_file), "label": s.b_label,
                  "source": s.b_source or os.path.basename(s.b_path), "size": r["b_info"]["size"]},
            "maps": {k: {"src": "maps/%s/%s" % (cid, v["file"]), "legend": v["legend"]} for k, v in written.items()},
            "warnings": r["notes"],
            "stats": s.stats,
            "metrics": r["metrics"],
        })

    flip_ok = all(e["metrics"]["flip_available"] for e in entries)
    head = {
        "tool": "renderdiff",
        "version": __version__,
        "generated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "title": title,
        "description": description,
        "flip_available": flip_ok,
        "flip_note": None if flip_ok else next(e["metrics"]["flip_note"] for e in entries
                                               if not e["metrics"]["flip_available"]),
        "warnings": list(warnings or []),
    }
    data = dict(head, metric_info=_metrics.METRIC_INFO, level_text=_metrics.LEVEL_TEXT, comparisons=entries)
    report = dict(head)
    report["how_to_read"] = {
        "metrics": _metrics.METRIC_INFO,
        "verdict": "Plain-language reading of FLIP when available, otherwise of PSNR. One of: "
                   + ", ".join(_metrics.LEVEL_TEXT) + ". A rule of thumb, not a pass/fail gate.",
        "a_and_b": "A is the reference (before), B is the test (after).",
    }
    report["comparisons"] = [{
        "id": e["id"], "title": e["title"], "group": e["group"], "notes": e["notes"],
        "a": {"label": e["a"]["label"], "source": e["a"]["source"], "size": e["a"]["size"]},
        "b": {"label": e["b"]["label"], "source": e["b"]["source"], "size": e["b"]["size"]},
        "warnings": e["warnings"],
        "stats": e["stats"],
        "summary": summary_of(e),
        "metrics": e["metrics"],
        "maps": {k: v["src"] for k, v in e["maps"].items()},
    } for e in entries]

    if any(s.checks for s in specs):
        report["checks"] = _gate.evaluate([(c, s.checks) for c, s in zip(report["comparisons"], specs)],
                                          allow_missing)

    data, report = _metrics.json_clean(data), _metrics.json_clean(report)
    _write_json(os.path.join(out_dir, "data.json"), data)
    with open(os.path.join(out_dir, "data.js"), "w", encoding="utf-8") as f:
        f.write("window.RENDERDIFF_DATA = ")
        json.dump(data, f, allow_nan=False)
        f.write(";\n")
    _write_json(os.path.join(out_dir, "metrics.json"), report, indent=1)
    shutil.copyfile(VIEWER_HTML, os.path.join(out_dir, "index.html"))
    return report


def _write_json(path: str, obj: Any, indent: Optional[int] = None) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def format_summary(report: Mapping[str, Any], stream=None) -> str:
    """Plain-text summary of a build report, one block per comparison."""
    info = _metrics.METRIC_INFO
    lines: List[str] = []
    for c in report["comparisons"]:
        m = c["metrics"]
        lines.append("%s  [%s]" % (c["title"], c["id"]))
        lines.append("  A: %s (%s, %dx%d)" % (c["a"]["label"], c["a"]["source"], c["a"]["size"][0], c["a"]["size"][1]))
        lines.append("  B: %s (%s, %dx%d)" % (c["b"]["label"], c["b"]["source"], c["b"]["size"][0], c["b"]["size"][1]))
        for w in c["warnings"]:
            lines.append("  note: %s" % w)
        lines.append("  verdict: %s (from %s)" % (c["summary"]["verdict"], info[c["summary"]["verdict_metric"]]["name"]))
        for key in _metrics.FORMATS:
            v = c["summary"].get(key)
            rd = (m["readings"].get(key) or {}).get("text", "")
            lines.append("  %-18s %-14s %-34s (%s is better)"
                         % (info[key]["name"], _metrics.format_value(key, v), rd, info[key]["better"]))
        for name, r in m["regions"].items():
            if name == _metrics.WHOLE:
                continue
            flip_txt = "n/a" if r["flip"] is None else "%.4f" % r["flip"]
            ssim_txt = "n/a" if r["ssim"] is None else "%.4f" % r["ssim"]
            lines.append("  region %-12s PSNR %.2f dB, SSIM %s, FLIP %s, mean diff %.2f /255"
                         % (name, r["psnr"], ssim_txt, flip_txt, r["mae_255"]))
        for row in c["stats"]:
            unit = (" " + row["unit"]) if row.get("unit") else ""
            if "a" in row or "b" in row:
                lines.append("  stat %-14s A %s%s, B %s%s" % (row["name"], row.get("a", "n/a"), unit, row.get("b", "n/a"), unit))
            else:
                lines.append("  stat %-14s %s%s" % (row["name"], row.get("value"), unit))
        lines.append("")
    if report.get("flip_note"):
        lines.append("note: %s" % report["flip_note"])
    for w in report.get("warnings") or []:
        lines.append("warning: %s" % w)
    if report.get("checks"):
        lines.extend(_gate.format_lines(report["checks"]))
    text = "\n".join(lines).rstrip() + "\n"
    if stream is not None:
        stream.write(text)
    return text


def default_log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)
