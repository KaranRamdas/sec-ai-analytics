"""
Shared pytest fixtures.

Keep this minimal — per-file fixtures are easier to reason about.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make the project root importable when pytest is invoked from anywhere.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
