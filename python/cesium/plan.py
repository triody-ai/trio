"""`cesium.pipeline`, by the name it had: a plan was a pipeline."""

import warnings

from .pipeline import *  # noqa: F401,F403
from .pipeline import Pipeline

warnings.warn("cesium.plan is cesium.pipeline", DeprecationWarning, stacklevel=2)
Plan = Pipeline
