"""
MODULE 48
LEGACY CONFIGURATION COMPATIBILITY LAYER

The canonical configuration module is:
    src.core.config

This module maintains compatibility with older imports:
    from src.config import Settings
    from src.config import settings
    from src.config import get_settings_summary
"""

from src.core.config import (
    Settings,
    settings,
    get_settings_summary,
)


__all__ = [
    "Settings",
    "settings",
    "get_settings_summary",
]