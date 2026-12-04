"""trio: an inference engine for models that are graphs.

Four data structures: steps, pages, streams, pipelines.  The scheduler lives in
Rust (`trio_engine._core`); models, kernels and the server live here.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

try:
    __version__ = _version("trio-engine")  # the one in core/Cargo.toml, which the package was built with
except (
    PackageNotFoundError
):  # the source tree on the path, not installed: the bench's caller runs so, beside any server
    __version__ = "0+source"
