"""GeoRAG shared library for advanced transformer LULC model training.

Every module here is deliberately *data-agnostic*: it reads paths, band names
and class ids from configuration, validates them against the real rasters on
disk, and raises a descriptive error when something does not match. Nothing in
this package fabricates bands, fills gaps with zeros, or assumes a file layout.
"""

from .paths import PROJECT_ROOT, ensure_dirs  # noqa: F401

__version__ = "1.0.0"
