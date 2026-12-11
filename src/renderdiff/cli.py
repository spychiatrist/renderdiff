"""Command line interface: renderdiff compare | build | dirs.

Exit status: 0 the run passed, 1 a runtime error (missing file, bad manifest,
unreadable image), 2 a usage error (no command, a malformed threshold rule, a
rule naming a region the comparison does not have), 3 the threshold gate
failed, so at least one comparison is outside the limits given with --fail-if.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence

from . import __version__
from . import gate as _gate
from . import metrics as _metrics
from . import site as _site


def _regions(args: argparse.Namespace) -> Dict[str, Sequence[float]]:
    out: Dict[str, Sequence[float]] = {}
    for text in args.region or []:
        name, rect = _metrics.parse_region(text)
        out[name] = rect
    return out


def _add_common(p: argparse.ArgumentParser, out_required: bool) -> None:
    p.add_argument("-o", "--out", required=out_required, metavar="DIR",
                   help="folder to write the static site into (index.html, data.js, metrics.json, images, maps)")
    p.add_argument("--title", help="title shown at the top of the page")
    p.add_argument("--region", action="append", metavar="NAME=x0,y0,x1,y1",
                   help="also report metrics for a named rectangle, in fractions of width and height "
                        "from the top left; repeatable (example: --region sky=0,0,1,0.4)")
    p.add_argument("--no-flip", action="store_true", help="skip FLIP even if flip-evaluator is installed")
    p.add_argument("--fail-if", action="append", dest="fail_if", metavar="RULE",
                   help="exit with status 3 unless this threshold holds for every comparison, "
                        "written [region/]metric<op>value (examples: flip<0.03, psnr>35, "
                        "sky/flip>0.05); repeatable")
    p.add_argument("--allow-missing", action="store_true",
                   help="skip a rule instead of failing it when its metric was not computed "
                        "(FLIP without flip-evaluator, MS-SSIM on a small image)")
    p.add_argument("--json", action="store_true", help="print the full metrics as JSON on stdout instead of the text summary")
    p.add_argument("-q", "--quiet", action="store_true", help="no progress messages on stderr")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="renderdiff",
        description="Compare before/after renders: metrics (PSNR, SSIM, MS-SSIM, FLIP, frequency), "
                    "error maps and a static A/B viewer.")
    ap.add_argument("--version", action="version", version="renderdiff " + __version__)
    sub = ap.add_subparsers(dest="command", metavar="{compare,build,dirs}")

    c = sub.add_parser("compare", help="compare one pair of images",
                       description="Compare image A (reference, before) with image B (test, after). "
                                   "Prints the metrics; with -o also writes a viewable site.")
    c.add_argument("a", help="image A: the reference / before")
    c.add_argument("b", help="image B: the test / after")
    c.add_argument("--label", action="append", metavar="TEXT",
                   help="label for A, then for B (give it twice: --label before --label after)")
    c.add_argument("--notes", default="", help="free text shown with the comparison")
    _add_common(c, out_required=False)

    b = sub.add_parser("build", help="build a site from a manifest of many pairs",
                       description="Run every comparison in a JSON manifest and write a static site.")
    b.add_argument("manifest", help="manifest JSON file (see README: manifest format)")
    _add_common(b, out_required=True)

    d = sub.add_parser("dirs", help="compare two folders with matching file names",
                       description="Pair the images that have the same relative file name (extension "
                                   "ignored) in two folders and write a static site. Sub-folders become groups.")
    d.add_argument("a_dir", help="folder with the A images (reference / before)")
    d.add_argument("b_dir", help="folder with the B images (test / after)")
    d.add_argument("--label", action="append", metavar="TEXT", help="label for A, then for B")
    _add_common(d, out_required=True)
    return ap


def _labels(args: argparse.Namespace) -> List[str]:
    given = list(args.label or [])
    if len(given) > 2:
        raise ValueError("--label takes at most two values: A, then B")
    return [given[0] if len(given) > 0 else "A", given[1] if len(given) > 1 else "B"]


def _run(args: argparse.Namespace) -> int:
    log = (lambda s: None) if args.quiet else _site.default_log
    rules = _gate.parse_rules(args.fail_if, "--fail-if")
    regions = _regions(args)
    warnings: List[str] = []
    description = ""
    if args.command == "compare":
        la, lb = _labels(args)
        title = args.title or "%s vs %s" % (os.path.basename(args.a), os.path.basename(args.b))
        specs = [_site.Spec(a_path=args.a, b_path=args.b, title=title, notes=args.notes, a_label=la, b_label=lb,
                            a_source=os.path.basename(args.a), b_source=os.path.basename(args.b), regions=regions)]
    elif args.command == "build":
        meta, specs = _site.load_manifest(args.manifest)
        title, description = args.title or meta["title"], meta["description"]
        for s in specs:  # command-line regions are added to the manifest's
            merged = dict(regions)
            merged.update(s.regions)
            s.regions = merged
    else:
        la, lb = _labels(args)
        for d in (args.a_dir, args.b_dir):
            if not os.path.isdir(d):
                raise FileNotFoundError("not a folder: %s" % d)
        specs, warnings = _site.pair_dirs(args.a_dir, args.b_dir, la, lb, regions)
        if not specs:
            raise ValueError("no image file names in common between %s and %s" % (args.a_dir, args.b_dir))
        title = args.title or "%s vs %s" % (os.path.basename(os.path.normpath(args.a_dir)),
                                            os.path.basename(os.path.normpath(args.b_dir)))

    for s in specs:  # rules from the manifest stay, command-line rules apply to every comparison
        s.checks = list(s.checks) + rules
    _gate.validate(specs)  # a rule naming an unknown region fails before anything is measured

    if args.out:
        report = _site.build_site(specs, args.out, title, description, not args.no_flip, warnings, log,
                                  args.allow_missing)
    else:  # compare without -o: compute in a scratch folder, keep only the numbers
        with tempfile.TemporaryDirectory(prefix="renderdiff-") as tmp:
            report = _site.build_site(specs, tmp, title, description, not args.no_flip, warnings, log,
                                      args.allow_missing)
        for c in report["comparisons"]:
            c.pop("maps", None)

    if args.json:
        json.dump(report, sys.stdout, indent=1, allow_nan=False)
        sys.stdout.write("\n")
    else:
        _site.format_summary(report, sys.stdout)
    if args.out:
        out = os.path.abspath(args.out)
        print("wrote %s" % os.path.join(out, "index.html"), file=sys.stderr)
        print("wrote %s" % os.path.join(out, "metrics.json"), file=sys.stderr)
    checks: Optional[Dict[str, Any]] = report.get("checks")
    if checks and not checks["passed"]:
        if not checks["counts"]["failed"]:  # only rules whose metric was not computed
            print("renderdiff: error: %s (pass --allow-missing to skip them)"
                  % _gate.verdict_text(checks), file=sys.stderr)
            return 2
        print("renderdiff: gate failed: %s" % _gate.verdict_text(checks), file=sys.stderr)
        if checks["counts"]["unavailable"]:
            print("renderdiff: %d rule(s) were not checked at all; pass --allow-missing to skip them"
                  % checks["counts"]["unavailable"], file=sys.stderr)
        return 3
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if not args.command:
        ap.print_help()
        return 2
    try:
        return _run(args)
    except _gate.RuleError as e:  # bad --fail-if value or a rule naming a region that is not there
        print("renderdiff: error: %s" % e, file=sys.stderr)
        return 2
    except (ValueError, OSError) as e:  # bad manifest, missing file, unreadable image
        print("renderdiff: error: %s" % e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
