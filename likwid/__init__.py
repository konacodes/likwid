"""
Likwid - Real-time fluid simulations rendered as ASCII art in your terminal.

This package provides two fluid simulation engines:
- fluid_ascii: Navier-Stokes smoke/fluid simulation
- water_ascii: Shallow Water Equations simulation with terrain support
"""

__version__ = "0.1.0"

from likwid.fluid_ascii import FluidSimulation, Config
from likwid.water_ascii import WaterSimulation, WaterConfig

__all__ = [
    "FluidSimulation",
    "Config",
    "WaterSimulation",
    "WaterConfig",
]
