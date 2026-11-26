"""renderdiff: A/B render comparison with metrics, error maps and a static viewer."""

__version__ = "0.1.0"

from .metrics import METRIC_INFO, compare_arrays, compare_files, reading  # noqa: E402,F401
from .site import Spec, build_site, load_manifest, pair_dirs  # noqa: E402,F401

__all__ = ["METRIC_INFO", "Spec", "build_site", "compare_arrays", "compare_files",
           "load_manifest", "pair_dirs", "reading", "__version__"]
