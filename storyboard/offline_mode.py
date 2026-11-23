"""Credit-free dry runs: no paid model calls and no third-party network requests.

Set ``SCRIPTBOX_OFFLINE=1`` to run the full storyboard pipeline locally. Planner,
scene summaries, wardrobe planning, and vision verification fall back to their
deterministic paths; images come from a local placeholder renderer; image search
and YouTube capture refuse to run.
"""
from __future__ import annotations

import os


class OfflineModeError(RuntimeError):
    """Raised when a network-only feature is requested while offline."""


def offline_mode() -> bool:
    flag = (os.environ.get("SCRIPTBOX_OFFLINE") or "").strip().lower()
    return flag in ("1", "true", "yes", "on")


def require_online(feature: str) -> None:
    if offline_mode():
        raise OfflineModeError(f"{feature} is disabled while SCRIPTBOX_OFFLINE=1.")
