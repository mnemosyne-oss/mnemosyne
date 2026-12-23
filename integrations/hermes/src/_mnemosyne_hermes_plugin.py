"""Lightweight plugins-group entry point for the Mnemosyne memory provider.

Hermes recognizes the ``register_memory_provider`` source marker here and
keeps activation under memory-provider discovery. Plugin managers that call
``register(ctx)`` directly import the provider package at that point.
"""
from __future__ import annotations

import sys


def _unsupported_platform() -> str | None:
    if sys.platform in {"android", "emscripten"} or (
        sys.platform == "linux" and hasattr(sys, "getandroidapilevel")
    ):
        return "android" if sys.platform == "linux" else sys.platform
    return None


def register(ctx):
    """Register the provider, tools, and CLI command. Imports the package only now."""
    platform = _unsupported_platform()
    if platform is not None:
        raise RuntimeError(
            f"Mnemosyne native Hermes integration is unsupported on {platform}; "
            "no provider or tools were activated."
        )
    from mnemosyne_hermes import register as register_provider

    return register_provider(ctx)
