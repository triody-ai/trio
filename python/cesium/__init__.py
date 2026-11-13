"""cesium: an inference engine for models that are graphs.

Four data structures: steps, pages, streams, pipelines.  The scheduler lives in
Rust (`cesium._core`); models, kernels and the server live here.
"""

from importlib.metadata import version as _version

__version__ = _version("cesium-engine")  # the one in core/Cargo.toml, which the package was built with
