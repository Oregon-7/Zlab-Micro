"""Optional GridNet v2 and YOLOv8n fusion for image grid localization."""

import sys
from pathlib import Path

_COMPUTE = str(Path(__file__).resolve().parents[1] / "Zlab-New-Modules" / "compute")
if _COMPUTE not in sys.path:
    sys.path.insert(0, _COMPUTE)

from .fusion import MODEL, locate

__all__ = ["MODEL", "locate"]
