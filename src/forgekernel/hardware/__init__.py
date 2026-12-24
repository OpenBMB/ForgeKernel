"""Opt-in hardware support. Discovery is lazy, including on NVIDIA machines."""

from .api import HardwareError
from .manager import HardwareManager

__all__ = ["HardwareError", "HardwareManager"]
