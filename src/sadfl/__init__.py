"""Support-Anchored Dual-Flow Learning."""
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .runner import build_sadfl_config

__all__ = ["build_sadfl_config"]


def __getattr__(name):
    if name == "build_sadfl_config":
        from .runner import build_sadfl_config
        return build_sadfl_config
    raise AttributeError(name)
