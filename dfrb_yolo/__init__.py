"""DFRB-YOLO11m: Dual Field Refinement Block detector and canopy-weighted plant profiling."""

from ultralytics.nn import tasks

from .block import DFRB

# Ultralytics resolves module names from model YAML files in this namespace, so importing
# this package is what makes "DFRB" usable in a YAML and in saved checkpoints.
tasks.DFRB = DFRB

__version__ = "0.1.0"
__all__ = ["DFRB"]
