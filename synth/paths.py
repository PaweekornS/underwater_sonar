"""Storage locations on LANTA.

SCRATCH holds large, re-creatable data: prepared images, synthetic sets, YOLO runs, logs, the HF cache.
ARTIFACTS holds the small trained models that take hours to rebuild (generators, judges). It lives on
/project because files under scratch were deleted outside our jobs on 2026-11-29.
"""
from pathlib import Path

SCRATCH = Path("/scratch/lt200304-dipmt/paweekorn")
ARTIFACTS = Path("/project/lt200304-dipmt/paweekorn/artifacts")
