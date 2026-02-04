#!/usr/bin/env python3
"""
Shallow Water Equations Simulator — ASCII Terminal Visualization

A real-time water simulation rendered as ASCII art in the terminal.
Uses NumPy for physics (Lax-Friedrichs scheme) and curses for display.
"""

import curses
import time
from dataclasses import dataclass
from typing import Tuple, Callable

import numpy as np


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class WaterConfig:
    """Water simulation configuration parameters."""
    g: float = 2.0                  # Gravity constant
    friction: float = 0.02          # Linear drag coefficient
    dx: float = 1.0                 # Grid spacing
    aspect_ratio: float = 2.0       # Terminal char height/width ratio
    initial_water: float = 0.3      # Starting water level
    terrain: str = 'bowl'           # Starting terrain preset
    shader_mode: str = 'combined'   # water_height | waves | flow | combined
    color_mode: bool = True         # ANSI color
    rain: bool = False              # Random drops
    drain: bool = False             # Open bottom boundary
    spout: bool = False             # Continuous spout from top-left
    drop_amount: float = 1.5        # Water added per click
    drop_radius: float = 3.0        # Click splat size
    auto_sources: bool = True       # Ambient sources (drips, currents)
    spout_strength: float = 0.8     # Water flow rate from spout


# =============================================================================
# ASCII Shader Character Ramps
# =============================================================================

WATER_RAMP = " .,~-=~:;o#@"
TERRAIN_RAMP = " .:-=#"
DEPTH_RAMP = " ..~~-~=##"
WAVE_RAMP = " .,-~=+*#@"

SHADER_MODES = ['water_height', 'waves', 'flow', 'combined']
TERRAIN_PRESETS = ['flat', 'bowl', 'slope', 'ridge', 'random']


# =============================================================================
# Terrain Generation
# =============================================================================

def terrain_flat(H: int, W: int) -> np.ndarray:
    """Flat terrain (no elevation)."""
    return np.zeros((H, W), dtype=np.float32)


def terrain_bowl(H: int, W: int, aspect: float = 2.0) -> np.ndarray:
    """Bowl-shaped terrain (water pools in center)."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W / 2, H / 2
    return 0.3 * ((x - cx)**2 / (cx**2 + 1e-6) + ((y - cy) * aspect)**2 / (cy**2 + 1e-6))


def terrain_slope(H: int, W: int) -> np.ndarray:
    """Slope from left (high) to right (low)."""
    return np.linspace(0.5, 0, W).reshape(1, -1).repeat(H, axis=0).astype(np.float32)


def terrain_ridge(H: int, W: int) -> np.ndarray:
    """Central ridge running vertically."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    return (0.4 * np.exp(-((x - W/2)**2) / (W * 2))).astype(np.float32)


def terrain_random(H: int, W: int) -> np.ndarray:
    """Random smooth terrain."""
    # Simple smoothing without scipy
    t = np.random.randn(H, W).astype(np.float32)
    # Manual Gaussian blur approximation using multiple box blurs
    for _ in range(5):
        t = 0.25 * (np.roll(t, 1, 0) + np.roll(t, -1, 0) +
                    np.roll(t, 1, 1) + np.roll(t, -1, 1))
    return t * 0.3


def get_terrain(name: str, H: int, W: int, aspect: float = 2.0) -> np.ndarray:
    """Get terrain by name."""
    terrains = {
        'flat': lambda: terrain_flat(H, W),
        'bowl': lambda: terrain_bowl(H, W, aspect),
        'slope': lambda: terrain_slope(H, W),
        'ridge': lambda: terrain_ridge(H, W),
        'random': lambda: terrain_random(H, W),
    }
    return terrains.get(name, terrains['flat'])()


# =============================================================================
# Shallow Water Physics
# =============================================================================

def step_shallow_water(h: np.ndarray, hu: np.ndarray, hv: np.ndarray,
                       b: np.ndarray, dt: float, dx: float,
                       g: float = 2.0, friction: float = 0.02,
                       drain: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    One timestep of 2D shallow water equations using Lax-Friedrichs.

    Args:
        h: Water depth (H, W)
        hu: x-momentum (H, W)
        hv: y-momentum (H, W)
        b: Bottom topography (H, W), static
        dt: Timestep
        dx: Grid spacing
        g: Gravity constant
        friction: Linear friction coefficient
        drain: If True, open bottom boundary

    Returns:
        Tuple of (h_new, hu_new, hv_new)
    """
    # Prevent division by zero in dry cells
    eps = 1e-6
    h_safe = np.maximum(h, eps)

    # Recover velocities with clamping for stability
    u = hu / h_safe
    v = hv / h_safe

    # Clamp velocities to prevent instability
    max_vel = 50.0
    u = np.clip(u, -max_vel, max_vel)
    v = np.clip(v, -max_vel, max_vel)

    # Zero out momentum in dry cells
    dry = h < eps
    hu = hu.copy()
    hv = hv.copy()
    hu[dry] = 0.0
    hv[dry] = 0.0
    u[dry] = 0.0
    v[dry] = 0.0

    # --- Fluxes ---
    # F (x-direction): [hu, hu² + ½gh², huv]
    F0 = hu
    F1 = hu * u + 0.5 * g * h * h
    F2 = hu * v

    # G (y-direction): [hv, huv, hv² + ½gh²]
    G0 = hv
    G1 = hv * u
    G2 = hv * v + 0.5 * g * h * h

    # --- Lax-Friedrichs update ---
    def lax_step(Q: np.ndarray, F: np.ndarray, G: np.ndarray) -> np.ndarray:
        Q_avg = 0.25 * (np.roll(Q, 1, 1) + np.roll(Q, -1, 1) +
                        np.roll(Q, 1, 0) + np.roll(Q, -1, 0))
        dFdx = (np.roll(F, -1, 1) - np.roll(F, 1, 1)) / (2.0 * dx)
        dGdy = (np.roll(G, -1, 0) - np.roll(G, 1, 0)) / (2.0 * dx)
        return Q_avg - dt * (dFdx + dGdy)

    h_new = lax_step(h, F0, G0)
    hu_new = lax_step(hu, F1, G1)
    hv_new = lax_step(hv, F2, G2)

    # --- Source terms ---
    # Bed slope: -gh * ∂b/∂x, -gh * ∂b/∂y
    dbdx = (np.roll(b, -1, 1) - np.roll(b, 1, 1)) / (2.0 * dx)
    dbdy = (np.roll(b, -1, 0) - np.roll(b, 1, 0)) / (2.0 * dx)
    hu_new -= dt * g * h * dbdx
    hv_new -= dt * g * h * dbdy

    # Friction (linear drag)
    hu_new /= (1.0 + dt * friction)
    hv_new /= (1.0 + dt * friction)

    # Enforce non-negative depth
    h_new = np.maximum(h_new, 0.0)

    # Clamp momentum for stability
    max_momentum = 100.0
    hu_new = np.clip(hu_new, -max_momentum, max_momentum)
    hv_new = np.clip(hv_new, -max_momentum, max_momentum)

    # Handle NaN values (reset to zero if simulation becomes unstable)
    nan_mask = np.isnan(h_new) | np.isnan(hu_new) | np.isnan(hv_new)
    if np.any(nan_mask):
        h_new[nan_mask] = 0.0
        hu_new[nan_mask] = 0.0
        hv_new[nan_mask] = 0.0

    # Boundary conditions
    if drain:
        # Open bottom boundary (water flows out)
        h_new[-1, :] = 0.0
        hu_new[-1, :] = 0.0
        hv_new[-1, :] = 0.0
    else:
        # Solid wall (reflective)
        hv_new[-1, :] = 0.0
        h_new[-1, :] = h_new[-2, :]

    # Other boundaries: solid walls
    hu_new[:, 0] = 0.0
    hu_new[:, -1] = 0.0
    hv_new[0, :] = 0.0

    h_new[:, 0] = h_new[:, 1]
    h_new[:, -1] = h_new[:, -2]
    h_new[0, :] = h_new[1, :]

    return h_new, hu_new, hv_new


def compute_dt(h: np.ndarray, hu: np.ndarray, hv: np.ndarray,
               dx: float, g: float, max_dt: float = 0.2) -> float:
    """
    Compute stable timestep via CFL condition.

    Wave speed for shallow water: c = sqrt(g * h)
    """
    eps = 1e-6
    h_safe = np.maximum(h, eps)
    u = hu / h_safe
    v = hv / h_safe

    c_max = np.sqrt(g * np.max(h_safe)) + np.max(np.abs(u)) + np.max(np.abs(v))
    dt = 0.4 * dx / max(c_max, eps)  # CFL < 0.5 for stability
    return min(dt, max_dt)


# =============================================================================
# Water Interaction
# =============================================================================

def drop_water(h: np.ndarray, pos_x: float, pos_y: float,
               amount: float = 1.5, radius: float = 3.0,
               aspect: float = 2.0) -> np.ndarray:
    """
    Add a Gaussian mound of water at the interaction point.

    Args:
        h: Water height field
        pos_x: X coordinate (column)
        pos_y: Y coordinate (row)
        amount: Amount of water to add
        radius: Gaussian radius
        aspect: Aspect ratio correction

    Returns:
        Modified water height field
    """
    H, W = h.shape
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = x - pos_x
    dy = (y - pos_y) * aspect
    dist_sq = dx * dx + dy * dy
    blob = amount * np.exp(-dist_sq / (2.0 * radius * radius))
    return h + blob


def push_momentum(hu: np.ndarray, hv: np.ndarray, h: np.ndarray,
                  pos_x: float, pos_y: float, force_x: float, force_y: float,
                  radius: float = 3.0, aspect: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Add momentum push at the interaction point.

    Args:
        hu, hv: Momentum fields
        h: Water height (to scale force by depth)
        pos_x, pos_y: Position
        force_x, force_y: Force direction
        radius: Effect radius
        aspect: Aspect ratio correction

    Returns:
        Tuple of (modified hu, modified hv)
    """
    H, W = hu.shape
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = x - pos_x
    dy = (y - pos_y) * aspect
    dist_sq = dx * dx + dy * dy
    strength = np.exp(-dist_sq / (2.0 * radius * radius))

    # Scale force by water depth (can't push what's not there)
    depth_factor = np.clip(h, 0, 1)

    hu_new = hu + force_x * strength * depth_factor
    hv_new = hv + force_y * strength * depth_factor
    return hu_new, hv_new


def add_wave(h: np.ndarray, hu: np.ndarray, side: str = 'left',
             strength: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Add a wave from one side of the domain.

    Args:
        h: Water height
        hu: x-momentum
        side: 'left', 'right', 'top', 'bottom'
        strength: Wave strength

    Returns:
        Tuple of (h, hu) or (h, hv) modified
    """
    H, W = h.shape

    if side == 'left':
        h[:, :3] += strength
        hu[:, :3] += strength * 2
    elif side == 'right':
        h[:, -3:] += strength
        hu[:, -3:] -= strength * 2
    elif side == 'top':
        h[:3, :] += strength
    elif side == 'bottom':
        h[-3:, :] += strength

    return h, hu


# =============================================================================
# ASCII Water Shaders
# =============================================================================

def shader_water_height(h: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Render based on water depth. Dry cells show terrain.

    Args:
        h: Water height
        b: Bottom topography

    Returns:
        2D array of characters
    """
    # Normalize depth to [0, 1]
    depth_norm = np.clip(h / 1.5, 0, 1)

    ramp = WATER_RAMP
    n = len(ramp)
    idx = np.clip(depth_norm * (n - 1), 0, n - 1).astype(np.int32)
    ramp_arr = np.array(list(ramp))

    result = ramp_arr[idx]

    # Dry cells: show terrain
    t_ramp = TERRAIN_RAMP
    t_n = len(t_ramp)
    b_max = np.max(b) + 1e-6
    t_idx = np.clip(b / b_max * (t_n - 1), 0, t_n - 1).astype(np.int32)
    t_arr = np.array(list(t_ramp))

    dry = h < 0.01
    result[dry] = t_arr[t_idx[dry]]

    return result


def shader_waves(h: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Show wave structure. Crests get bright chars, troughs get dark.
    Uses the Laplacian of surface height to detect curvature.

    Args:
        h: Water height
        b: Bottom topography

    Returns:
        2D array of characters
    """
    surface = h + b

    # Laplacian detects peaks (negative) and troughs (positive)
    lap = (np.roll(surface, 1, 1) + np.roll(surface, -1, 1) +
           np.roll(surface, 1, 0) + np.roll(surface, -1, 0) -
           4.0 * surface)

    # Map: negative laplacian (peaks) → bright, positive (troughs) → dark
    val = np.clip(-lap * 20.0 + 0.5, 0, 1)

    ramp = WAVE_RAMP
    n = len(ramp)
    idx = np.clip(val * (n - 1), 0, n - 1).astype(np.int32)
    ramp_arr = np.array(list(ramp))

    result = ramp_arr[idx]
    result[h < 0.01] = ' '  # dry = empty
    return result


def shader_water_flow(h: np.ndarray, hu: np.ndarray, hv: np.ndarray) -> np.ndarray:
    """
    Show flow direction where there's water.

    Args:
        h: Water height
        hu: x-momentum
        hv: y-momentum

    Returns:
        2D array of characters
    """
    eps = 1e-6
    u = hu / np.maximum(h, eps)
    v = hv / np.maximum(h, eps)
    speed = np.sqrt(u**2 + v**2)
    angle = np.arctan2(-v, u)

    bin_idx = np.round(angle / (np.pi / 4)).astype(np.int32) % 8
    dir_chars = np.array(list("-/|\\-/|\\"))

    result = dir_chars[bin_idx]
    result[speed < 0.05] = '~'   # still water = calm surface
    result[h < 0.01] = ' '       # dry = empty
    return result


def shader_water_combined(h: np.ndarray, hu: np.ndarray, hv: np.ndarray,
                          b: np.ndarray) -> np.ndarray:
    """
    Composite water shader combining depth, flow, and wave crests.

    Args:
        h: Water height
        hu: x-momentum
        hv: y-momentum
        b: Bottom topography

    Returns:
        2D array of characters
    """
    eps = 1e-6
    u = hu / np.maximum(h, eps)
    v = hv / np.maximum(h, eps)
    speed = np.sqrt(u**2 + v**2)
    depth = np.clip(h / 1.5, 0, 1)

    surface = h + b
    lap = (np.roll(surface, 1, 1) + np.roll(surface, -1, 1) +
           np.roll(surface, 1, 0) + np.roll(surface, -1, 0) - 4.0 * surface)
    curvature = -lap * 15.0

    wet = h >= 0.01
    angle = np.arctan2(-v, u)
    dir_idx = np.round(angle / (np.pi / 4)).astype(np.int32) % 8
    dir_chars = np.array(list("-/|\\-/|\\"))

    # Start with depth-based rendering
    depth_ramp = DEPTH_RAMP
    n = len(depth_ramp)
    idx = np.clip(depth * (n - 1), 0, n - 1).astype(np.int32)
    result = np.array(list(depth_ramp))[idx]

    # Overwrite: fast flow → directional
    fast = wet & (speed > 0.3)
    result[fast] = dir_chars[dir_idx[fast]]

    # Overwrite: wave crests → bright
    crests = wet & (curvature > 3.0) & (~fast)
    result[crests] = '*'

    # Overwrite: dry → terrain or empty
    t_ramp = TERRAIN_RAMP
    t_n = len(t_ramp)
    b_max = max(np.max(b), 0.01)
    b_norm = b / b_max
    t_idx = np.clip(b_norm * (t_n - 1), 0, t_n - 1).astype(np.int32)
    result[~wet] = np.array(list(t_ramp))[t_idx[~wet]]

    return result


def render_water(h: np.ndarray, hu: np.ndarray, hv: np.ndarray,
                 b: np.ndarray, mode: str) -> np.ndarray:
    """
    Dispatch to appropriate shader based on mode.

    Args:
        h, hu, hv, b: Simulation fields
        mode: Shader mode name

    Returns:
        2D array of characters
    """
    if mode == 'water_height':
        return shader_water_height(h, b)
    elif mode == 'waves':
        return shader_waves(h, b)
    elif mode == 'flow':
        return shader_water_flow(h, hu, hv)
    elif mode == 'combined':
        return shader_water_combined(h, hu, hv, b)
    else:
        return shader_water_combined(h, hu, hv, b)


# =============================================================================
# Color Support
# =============================================================================

def init_water_colors():
    """Initialize curses color pairs for water visualization."""
    if not curses.has_colors():
        return False

    curses.start_color()
    curses.use_default_colors()

    # Water colors: shallow cyan to deep blue
    colors = [
        (curses.COLOR_WHITE, -1),     # 1: foam/crest
        (curses.COLOR_CYAN, -1),      # 2: shallow
        (curses.COLOR_BLUE, -1),      # 3: medium
        (curses.COLOR_BLUE, -1),      # 4: deep (could use bold)
        (curses.COLOR_YELLOW, -1),    # 5: terrain
        (curses.COLOR_GREEN, -1),     # 6: terrain grass
    ]

    for i, (fg, bg) in enumerate(colors, start=1):
        curses.init_pair(i, fg, bg)

    return True


def get_water_color(h_val: float, curvature_val: float, is_dry: bool) -> int:
    """
    Map water state to a curses color pair.

    Args:
        h_val: Water height at cell
        curvature_val: Surface curvature (for crest detection)
        is_dry: Whether cell is dry

    Returns:
        Curses color pair number
    """
    if is_dry:
        return 5  # Terrain color

    if curvature_val > 3.0:
        return 1  # White foam/crest

    depth = h_val / 1.5
    if depth < 0.2:
        return 2  # Shallow cyan
    elif depth < 0.5:
        return 3  # Medium blue
    else:
        return 4  # Deep blue


# =============================================================================
# Auto-Sources
# =============================================================================

def auto_water_sources(h: np.ndarray, hu: np.ndarray, hv: np.ndarray,
                       t: float, config: WaterConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply ambient water sources: dripping, waves, rain.

    Args:
        h, hu, hv: Simulation fields
        t: Current time
        config: Configuration

    Returns:
        Tuple of (h, hu, hv) with sources applied
    """
    H, W = h.shape

    # Periodic drip from top-center
    if int(t * 3) % 4 == 0:
        h = drop_water(h, W // 2, 2, amount=0.6, radius=2.0, aspect=config.aspect_ratio)

    # Gentle side current
    hu[:, 1] += 0.03 * np.sin(t * 0.5)

    # Optional: random rain
    if config.rain and np.random.random() < 0.15:
        rx = np.random.randint(5, max(6, W - 5))
        ry = np.random.randint(2, max(3, H - 2))
        h = drop_water(h, rx, ry, amount=0.3, radius=1.5, aspect=config.aspect_ratio)

    return h, hu, hv


def apply_spout(h: np.ndarray, hu: np.ndarray, hv: np.ndarray,
                config: WaterConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply continuous water spout from top-left corner.
    Water falls down and flows right, interacting with walls.

    Args:
        h, hu, hv: Simulation fields
        config: Configuration

    Returns:
        Tuple of (h, hu, hv) with spout applied
    """
    H, W = h.shape
    strength = config.spout_strength

    # Spout position: top-left corner (a few cells from edge)
    spout_x = 5
    spout_y = 2

    # Add water at spout location
    h = drop_water(h, spout_x, spout_y, amount=strength, radius=2.0,
                   aspect=config.aspect_ratio)

    # Add downward and rightward momentum (water falls and flows)
    # Positive hv = downward (terminal y increases downward)
    hv[spout_y:spout_y+3, spout_x-1:spout_x+2] += strength * 1.5
    hu[spout_y:spout_y+3, spout_x-1:spout_x+2] += strength * 0.5

    return h, hu, hv


# =============================================================================
# Main Simulation Class
# =============================================================================

class WaterSimulation:
    """Main water simulation class."""

    def __init__(self, height: int, width: int):
        """Initialize simulation fields."""
        self.height = height
        self.width = width
        self.config = WaterConfig()

        # Terrain
        self.terrain_idx = 1  # Start with bowl
        self.b = get_terrain(TERRAIN_PRESETS[self.terrain_idx], height, width,
                             self.config.aspect_ratio)

        # Water fields
        self.h = np.zeros((height, width), dtype=np.float32)
        self.hu = np.zeros((height, width), dtype=np.float32)
        self.hv = np.zeros((height, width), dtype=np.float32)

        # Add initial water
        self._fill_initial_water()

        # State
        self.current_shader = 3  # combined
        self.paused = False
        self.time = 0.0
        self.dt = 0.1

        # Mouse state
        self.prev_mx = -1
        self.prev_my = -1

    def _fill_initial_water(self):
        """Fill with initial water level."""
        # Water fills up to a certain level, accounting for terrain
        water_level = self.config.initial_water + np.mean(self.b)
        self.h = np.maximum(water_level - self.b, 0.0)

    def reset(self):
        """Reset simulation to initial state."""
        self.h.fill(0)
        self.hu.fill(0)
        self.hv.fill(0)
        self._fill_initial_water()
        self.time = 0.0

    def cycle_terrain(self):
        """Cycle to next terrain preset."""
        self.terrain_idx = (self.terrain_idx + 1) % len(TERRAIN_PRESETS)
        self.b = get_terrain(TERRAIN_PRESETS[self.terrain_idx], self.height, self.width,
                             self.config.aspect_ratio)
        self.reset()

    def cycle_shader(self):
        """Cycle to next visualization shader."""
        self.current_shader = (self.current_shader + 1) % len(SHADER_MODES)

    def toggle_pause(self):
        """Toggle pause state."""
        self.paused = not self.paused

    def toggle_drain(self):
        """Toggle drain mode."""
        self.config.drain = not self.config.drain

    def toggle_rain(self):
        """Toggle rain mode."""
        self.config.rain = not self.config.rain

    def toggle_spout(self):
        """Toggle spout mode (continuous water from top-left)."""
        self.config.spout = not self.config.spout

    def add_wave_left(self):
        """Add a wave from the left side."""
        self.h, self.hu = add_wave(self.h, self.hu, 'left', strength=1.5)

    def handle_mouse(self, mx: int, my: int):
        """Handle mouse interaction for water dropping."""
        # Always drop water on click/drag
        self.h = drop_water(self.h, mx, my, self.config.drop_amount,
                            self.config.drop_radius, self.config.aspect_ratio)

        # If dragging, also push momentum
        if self.prev_mx >= 0 and self.prev_my >= 0:
            dx = (mx - self.prev_mx) * 5.0
            dy = (my - self.prev_my) * 5.0
            if abs(dx) > 0.1 or abs(dy) > 0.1:
                self.hu, self.hv = push_momentum(
                    self.hu, self.hv, self.h, mx, my, dx, dy,
                    self.config.drop_radius, self.config.aspect_ratio
                )

        self.prev_mx = mx
        self.prev_my = my

    def release_mouse(self):
        """Release mouse tracking."""
        self.prev_mx = -1
        self.prev_my = -1

    def step(self):
        """Perform one simulation step."""
        if self.paused:
            return

        # Apply auto sources
        if self.config.auto_sources:
            self.h, self.hu, self.hv = auto_water_sources(
                self.h, self.hu, self.hv, self.time, self.config
            )

        # Apply spout if enabled
        if self.config.spout:
            self.h, self.hu, self.hv = apply_spout(
                self.h, self.hu, self.hv, self.config
            )

        # Compute adaptive timestep
        self.dt = compute_dt(self.h, self.hu, self.hv, self.config.dx, self.config.g)

        # Physics step
        self.h, self.hu, self.hv = step_shallow_water(
            self.h, self.hu, self.hv, self.b,
            self.dt, self.config.dx, self.config.g, self.config.friction,
            self.config.drain
        )

        self.time += self.dt

    def render(self) -> np.ndarray:
        """Render current state to character grid."""
        mode = SHADER_MODES[self.current_shader]
        return render_water(self.h, self.hu, self.hv, self.b, mode)

    def get_curvature(self) -> np.ndarray:
        """Compute surface curvature for coloring."""
        surface = self.h + self.b
        lap = (np.roll(surface, 1, 1) + np.roll(surface, -1, 1) +
               np.roll(surface, 1, 0) + np.roll(surface, -1, 0) - 4.0 * surface)
        return -lap * 15.0


# =============================================================================
# Main Loop
# =============================================================================

def main(stdscr):
    """Main curses application loop."""
    # Setup curses
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.timeout(0)

    # Enable mouse
    curses.mousemask(curses.ALL_MOUSE_EVENTS | curses.REPORT_MOUSE_POSITION)

    # Enable mouse motion tracking
    print('\033[?1003h', end='', flush=True)

    # Initialize colors
    has_colors = init_water_colors()

    # Get terminal size
    max_y, max_x = stdscr.getmaxyx()
    sim_h = max_y - 2  # Leave room for status bar
    sim_w = max_x

    # Initialize simulation
    sim = WaterSimulation(sim_h, sim_w)

    # FPS tracking
    frame_times = []
    fps = 0.0
    t_prev = time.monotonic()

    try:
        while True:
            # --- INPUT ---
            key = stdscr.getch()

            if key == ord('q') or key == ord('Q'):
                break
            elif key == ord('v') or key == ord('V'):
                sim.cycle_shader()
            elif key == ord('r') or key == ord('R'):
                sim.reset()
            elif key == ord(' '):
                sim.toggle_pause()
            elif key == ord('s') or key == ord('S'):
                # Single step when paused
                if sim.paused:
                    sim.paused = False
                    sim.step()
                    sim.paused = True
            elif key == ord('t') or key == ord('T'):
                sim.cycle_terrain()
            elif key == ord('d') or key == ord('D'):
                sim.toggle_drain()
            elif key == ord('w') or key == ord('W'):
                sim.add_wave_left()
            elif key == ord('f') or key == ord('F'):
                sim.toggle_rain()
            elif key == ord('p') or key == ord('P'):
                sim.toggle_spout()
            elif key == ord('a') or key == ord('A'):
                sim.config.auto_sources = not sim.config.auto_sources
            elif key == ord('+') or key == ord('='):
                sim.config.g = min(10.0, sim.config.g + 0.5)
            elif key == ord('-') or key == ord('_'):
                sim.config.g = max(0.5, sim.config.g - 0.5)
            elif key == curses.KEY_MOUSE:
                try:
                    _, mx, my, _, bstate = curses.getmouse()
                    if 0 <= mx < sim_w and 0 <= my < sim_h:
                        if bstate & (curses.BUTTON1_PRESSED | curses.BUTTON1_CLICKED |
                                     curses.REPORT_MOUSE_POSITION):
                            sim.handle_mouse(mx, my)
                        else:
                            sim.release_mouse()
                except curses.error:
                    pass
            elif key == curses.KEY_RESIZE:
                # Handle terminal resize
                max_y, max_x = stdscr.getmaxyx()
                new_h = max_y - 2
                new_w = max_x
                if new_h != sim_h or new_w != sim_w:
                    sim_h, sim_w = new_h, new_w
                    sim = WaterSimulation(sim_h, sim_w)

            # --- SIMULATE ---
            sim.step()

            # --- RENDER ---
            char_grid = sim.render()
            curvature = sim.get_curvature() if has_colors and sim.config.color_mode else None

            # --- DISPLAY ---
            for row in range(min(sim_h, char_grid.shape[0])):
                try:
                    if has_colors and sim.config.color_mode:
                        for col in range(min(sim_w, char_grid.shape[1])):
                            ch = char_grid[row, col]
                            h_val = sim.h[row, col]
                            curv_val = curvature[row, col] if curvature is not None else 0
                            is_dry = h_val < 0.01
                            color = get_water_color(h_val, curv_val, is_dry)
                            try:
                                stdscr.addch(row, col, ch, curses.color_pair(color))
                            except curses.error:
                                pass
                    else:
                        line = ''.join(char_grid[row])
                        stdscr.addstr(row, 0, line[:sim_w])
                except curses.error:
                    pass

            # Status bar
            mode_name = SHADER_MODES[sim.current_shader]
            terrain_name = TERRAIN_PRESETS[sim.terrain_idx]
            pause_str = "[PAUSED] " if sim.paused else ""
            drain_str = "Drain " if sim.config.drain else ""
            rain_str = "Rain " if sim.config.rain else ""
            spout_str = "Spout " if sim.config.spout else ""
            auto_str = "Auto " if sim.config.auto_sources else ""

            status = (f" {pause_str}FPS:{fps:5.1f} | {mode_name:12s} | "
                      f"Terrain:{terrain_name:6s} | g:{sim.config.g:.1f} | "
                      f"{drain_str}{rain_str}{spout_str}{auto_str}| "
                      f"[T]errain [D]rain [W]ave [F]rain [P]our [V]iz [R]eset [Q]uit ")

            try:
                stdscr.attron(curses.A_REVERSE)
                stdscr.addstr(sim_h, 0, status.ljust(sim_w)[:sim_w])
                stdscr.attroff(curses.A_REVERSE)
            except curses.error:
                pass

            stdscr.refresh()

            # --- TIMING ---
            t_now = time.monotonic()
            dt_real = t_now - t_prev
            t_prev = t_now

            frame_times.append(dt_real)
            if len(frame_times) > 30:
                frame_times.pop(0)

            if frame_times:
                avg_dt = sum(frame_times) / len(frame_times)
                fps = 1.0 / max(avg_dt, 1e-6)

            # Cap frame rate to ~60 FPS
            target_dt = 1.0 / 60.0
            if dt_real < target_dt:
                time.sleep(target_dt - dt_real)

    finally:
        # Disable mouse motion tracking
        print('\033[?1003l', end='', flush=True)


def run():
    """Entry point for the water simulation."""
    curses.wrapper(main)


if __name__ == '__main__':
    run()
