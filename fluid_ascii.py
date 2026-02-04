#!/usr/bin/env python3
"""
Advanced 2D Eulerian Fluid Simulator — ASCII Terminal Visualization

A real-time fluid simulation rendered as ASCII art in the terminal.
Uses NumPy for physics computation and curses for display.
"""

import curses
import shutil
import sys
import time
from dataclasses import dataclass
from typing import Tuple

import numpy as np


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class Config:
    """Simulation configuration parameters."""
    dt: float = 0.1
    pressure_iterations: int = 50
    vorticity_strength: float = 8.0
    dye_dissipation: float = 0.985
    velocity_dissipation: float = 0.999
    splat_radius: float = 4.0
    force_multiplier: float = 15.0
    gravity: float = 0.0
    aspect_ratio: float = 2.0  # Terminal char height/width ratio
    auto_sources: bool = True
    color_mode: bool = True
    shader_mode: str = 'composite'


# =============================================================================
# ASCII Shader Character Ramps
# =============================================================================

DENSITY_RAMP_FULL = " .`'^\",:;Il!i><~+_-?][}{1)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
DENSITY_RAMP_SHORT = " .:-=+*#%@"
DENSITY_RAMP_MINIMAL = " .+*#@"

SHADER_MODES = ['density', 'flow', 'vorticity', 'composite', 'pressure']


# =============================================================================
# Bilinear Interpolation
# =============================================================================

def bilinear_sample(field: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    Sample a 2D field at fractional coordinates using bilinear interpolation.

    Args:
        field: 2D array to sample from
        y: Array of y coordinates (row indices)
        x: Array of x coordinates (column indices)

    Returns:
        Interpolated values at the given coordinates
    """
    H, W = field.shape

    # Clamp coordinates to valid range [0, W-1] and [0, H-1]
    x_clamped = np.clip(x, 0.0, W - 1.0)
    y_clamped = np.clip(y, 0.0, H - 1.0)

    x0 = np.floor(x_clamped).astype(np.int32)
    y0 = np.floor(y_clamped).astype(np.int32)

    # Ensure x0, y0 don't exceed the second-to-last index
    # (so x1, y1 are always valid)
    x0 = np.clip(x0, 0, W - 2) if W > 1 else x0
    y0 = np.clip(y0, 0, H - 2) if H > 1 else y0

    x1 = x0 + 1
    y1 = y0 + 1

    # Handle edge case for single-cell dimensions
    x1 = np.minimum(x1, W - 1)
    y1 = np.minimum(y1, H - 1)

    # Fractional parts
    fx = x_clamped - x0.astype(np.float32)
    fy = y_clamped - y0.astype(np.float32)

    # Clamp fx, fy to [0, 1] for numerical stability
    fx = np.clip(fx, 0.0, 1.0)
    fy = np.clip(fy, 0.0, 1.0)

    # Four corners
    f00 = field[y0, x0]
    f10 = field[y0, x1]
    f01 = field[y1, x0]
    f11 = field[y1, x1]

    # Bilinear blend
    return (f00 * (1 - fx) * (1 - fy) +
            f10 * fx * (1 - fy) +
            f01 * (1 - fx) * fy +
            f11 * fx * fy)


# =============================================================================
# Semi-Lagrangian Advection
# =============================================================================

def advect(field: np.ndarray, u: np.ndarray, v: np.ndarray,
           dt: float, aspect: float, dissipation: float = 1.0) -> np.ndarray:
    """
    Semi-Lagrangian advection. For each cell, trace backwards through
    the velocity field and sample the source value via interpolation.

    Args:
        field: Field to advect
        u: Horizontal velocity field
        v: Vertical velocity field
        dt: Time step
        aspect: Aspect ratio correction for terminal characters
        dissipation: Decay factor (1.0 = no decay)

    Returns:
        Advected field
    """
    H, W = field.shape

    # Grid of cell-center coordinates
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)

    # Trace backwards (aspect correction on vertical)
    x_back = x - dt * u
    y_back = y - dt * v / aspect

    # Clamp to grid bounds
    x_back = np.clip(x_back, 0, W - 1.001)
    y_back = np.clip(y_back, 0, H - 1.001)

    # Bilinear interpolation
    result = bilinear_sample(field, y_back, x_back)
    return result * dissipation


def advect_maccormack(field: np.ndarray, u: np.ndarray, v: np.ndarray,
                      dt: float, aspect: float, dissipation: float = 1.0) -> np.ndarray:
    """
    MacCormack advection for improved accuracy.
    Uses forward-backward error correction with clamping.

    Args:
        field: Field to advect
        u: Horizontal velocity field
        v: Vertical velocity field
        dt: Time step
        aspect: Aspect ratio correction
        dissipation: Decay factor

    Returns:
        Advected field with MacCormack correction
    """
    # Forward advection
    phi_hat = advect(field, u, v, dt, aspect, dissipation=1.0)

    # Backward advection of the result
    phi_hat_hat = advect(phi_hat, u, v, -dt, aspect, dissipation=1.0)

    # Error correction
    corrected = phi_hat + 0.5 * (field - phi_hat_hat)

    # Clamp to prevent overshooting (use local min/max of source field)
    f_min = np.minimum(np.minimum(np.roll(field, 1, 0), np.roll(field, -1, 0)),
                       np.minimum(np.roll(field, 1, 1), np.roll(field, -1, 1)))
    f_max = np.maximum(np.maximum(np.roll(field, 1, 0), np.roll(field, -1, 0)),
                       np.maximum(np.roll(field, 1, 1), np.roll(field, -1, 1)))

    result = np.clip(corrected, f_min, f_max)
    return result * dissipation


# =============================================================================
# External Forces (Splat)
# =============================================================================

def splat(field: np.ndarray, pos_x: float, pos_y: float,
          value: float, radius: float, aspect: float) -> np.ndarray:
    """
    Add a Gaussian splat of value centered at (pos_x, pos_y).

    Args:
        field: Field to modify
        pos_x: X coordinate (column)
        pos_y: Y coordinate (row)
        value: Value to add at center
        radius: Gaussian radius in cells
        aspect: Aspect ratio correction

    Returns:
        Field with splat applied
    """
    H, W = field.shape
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)

    # Aspect-corrected distance
    dx = x - pos_x
    dy = (y - pos_y) * aspect

    dist_sq = dx * dx + dy * dy
    strength = np.exp(-dist_sq / (2.0 * radius * radius))

    return field + value * strength


# =============================================================================
# Divergence
# =============================================================================

def compute_divergence(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Compute divergence of velocity field using central differences.
    div(u) = du/dx + dv/dy

    Args:
        u: Horizontal velocity
        v: Vertical velocity

    Returns:
        Divergence field
    """
    dudx = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) * 0.5
    dvdy = (np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0)) * 0.5
    return dudx + dvdy


# =============================================================================
# Pressure Solve (Jacobi Iteration)
# =============================================================================

def pressure_jacobi(p: np.ndarray, div: np.ndarray, iterations: int = 50) -> np.ndarray:
    """
    Solve Poisson equation for pressure using Jacobi iteration.
    Laplacian(p) = divergence

    Args:
        p: Initial pressure field (modified in place conceptually)
        div: Divergence field
        iterations: Number of Jacobi iterations

    Returns:
        Solved pressure field
    """
    p = p.copy()

    for _ in range(iterations):
        p_left = np.roll(p, 1, axis=1)
        p_right = np.roll(p, -1, axis=1)
        p_up = np.roll(p, 1, axis=0)
        p_down = np.roll(p, -1, axis=0)

        p = (p_left + p_right + p_up + p_down - div) / 4.0

        # Neumann boundary conditions (zero gradient at edges)
        p[0, :] = p[1, :]
        p[-1, :] = p[-2, :]
        p[:, 0] = p[:, 1]
        p[:, -1] = p[:, -2]

    return p


# =============================================================================
# Pressure Projection
# =============================================================================

def project(u: np.ndarray, v: np.ndarray, p: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Subtract pressure gradient from velocity to enforce incompressibility.
    u -= grad(p)

    Args:
        u: Horizontal velocity
        v: Vertical velocity
        p: Pressure field

    Returns:
        Tuple of (projected u, projected v)
    """
    dpdx = (np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1)) * 0.5
    dpdy = (np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)) * 0.5

    u_new = u - dpdx
    v_new = v - dpdy

    # Zero normal velocity at boundaries
    u_new[:, 0] = 0.0
    u_new[:, -1] = 0.0
    v_new[0, :] = 0.0
    v_new[-1, :] = 0.0

    return u_new, v_new


# =============================================================================
# Vorticity
# =============================================================================

def compute_vorticity(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Compute vorticity (curl of velocity in 2D).
    omega = dv/dx - du/dy

    Args:
        u: Horizontal velocity
        v: Vertical velocity

    Returns:
        Vorticity field
    """
    dvdx = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) * 0.5
    dudy = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) * 0.5
    return dvdx - dudy


def apply_vorticity_confinement(u: np.ndarray, v: np.ndarray, vort: np.ndarray,
                                 strength: float, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Inject force to counteract numerical dissipation of vortices.

    Args:
        u: Horizontal velocity
        v: Vertical velocity
        vort: Vorticity field
        strength: Confinement strength
        dt: Time step

    Returns:
        Tuple of (modified u, modified v)
    """
    abs_vort = np.abs(vort)

    # Gradient of |omega|
    eta_x = (np.roll(abs_vort, -1, axis=1) - np.roll(abs_vort, 1, axis=1)) * 0.5
    eta_y = (np.roll(abs_vort, -1, axis=0) - np.roll(abs_vort, 1, axis=0)) * 0.5

    # Normalize
    mag = np.sqrt(eta_x**2 + eta_y**2) + 1e-5
    eta_x /= mag
    eta_y /= mag

    # 2D cross product: N x omega -> force
    fx = eta_y * vort * strength
    fy = -eta_x * vort * strength

    return u + dt * fx, v + dt * fy


# =============================================================================
# Complete Physics Step
# =============================================================================

def step(u: np.ndarray, v: np.ndarray, p: np.ndarray, dye: np.ndarray,
         config: Config) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform one complete simulation step.

    Args:
        u: Horizontal velocity
        v: Vertical velocity
        p: Pressure
        dye: Dye concentration
        config: Simulation configuration

    Returns:
        Tuple of (u, v, p, dye) after stepping
    """
    dt = config.dt
    aspect = config.aspect_ratio

    # 1. Advect velocity and dye
    u = advect_maccormack(u, u, v, dt, aspect, dissipation=config.velocity_dissipation)
    v = advect_maccormack(v, u, v, dt, aspect, dissipation=config.velocity_dissipation)
    dye = advect_maccormack(dye, u, v, dt, aspect, dissipation=config.dye_dissipation)

    # 2. Apply gravity
    if config.gravity != 0.0:
        v = v + config.gravity * dt

    # 3. Vorticity confinement
    vort = compute_vorticity(u, v)
    u, v = apply_vorticity_confinement(u, v, vort, config.vorticity_strength, dt)

    # 4. Compute divergence
    div = compute_divergence(u, v)

    # 5. Pressure solve
    p = pressure_jacobi(p, div, iterations=config.pressure_iterations)

    # 6. Projection
    u, v = project(u, v, p)

    return u, v, p, dye


# =============================================================================
# ASCII Shaders
# =============================================================================

def shader_density(field: np.ndarray, ramp: str = DENSITY_RAMP_SHORT) -> np.ndarray:
    """
    Map field values [0, 1] to ASCII characters by visual density.

    Args:
        field: Scalar field to visualize
        ramp: Character ramp from least to most dense

    Returns:
        2D array of characters
    """
    n = len(ramp)
    indices = np.clip(field * (n - 1), 0, n - 1).astype(np.int32)
    ramp_arr = np.array(list(ramp))
    return ramp_arr[indices]


def shader_flow(u: np.ndarray, v: np.ndarray, threshold: float = 0.1) -> np.ndarray:
    """
    Map velocity vectors to directional ASCII characters.

    Args:
        u: Horizontal velocity
        v: Vertical velocity
        threshold: Minimum speed to show direction

    Returns:
        2D array of directional characters
    """
    speed = np.sqrt(u**2 + v**2)
    angle = np.arctan2(-v, u)  # -v because terminal y is inverted

    # Bin into 8 directions (each 45 degrees)
    bin_idx = np.round(angle / (np.pi / 4)).astype(np.int32) % 8

    # Direction characters: E NE N NW W SW S SE
    dir_chars = np.array(list("-/|\\-/|\\"))

    result = dir_chars[bin_idx]
    result[speed < threshold] = ' '

    return result


def shader_vorticity(vort: np.ndarray) -> np.ndarray:
    """
    Visualize vorticity: positive (CCW) vs negative (CW) with intensity.

    Args:
        vort: Vorticity field

    Returns:
        2D array of characters
    """
    pos_ramp = " .oO@"
    neg_ramp = " ,xX#"

    intensity = np.clip(np.abs(vort) * 5.0, 0, 1)
    n = len(pos_ramp)
    idx = np.clip(intensity * (n - 1), 0, n - 1).astype(np.int32)

    pos_arr = np.array(list(pos_ramp))
    neg_arr = np.array(list(neg_ramp))

    result = np.where(vort >= 0, pos_arr[idx], neg_arr[idx])
    return result


def shader_composite(dye: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Combined shader: use flow-direction characters at dye-intensity brightness.

    Args:
        dye: Dye concentration field
        u: Horizontal velocity
        v: Vertical velocity

    Returns:
        2D array of characters
    """
    speed = np.sqrt(u**2 + v**2)
    angle = np.arctan2(-v, u)
    bin_idx = np.round(angle / (np.pi / 4)).astype(np.int32) % 8

    # Each direction has its own density ramp (ASCII-only)
    dir_ramps = [
        " .-==#",   # E/W horizontal
        " .,//%",   # NE/SW diagonal
        " .:|!#",   # N/S vertical
        " .,\\\\#", # NW/SE diagonal
    ]

    # Map 8 directions to 4 ramp categories
    ramp_map = [0, 1, 2, 3, 0, 1, 2, 3]

    intensity = np.clip(dye, 0, 1)
    result = np.full(dye.shape, ' ', dtype='U1')

    for direction in range(8):
        ramp = dir_ramps[ramp_map[direction]]
        n = len(ramp)
        idx = np.clip(intensity * (n - 1), 0, n - 1).astype(np.int32)
        ramp_arr = np.array(list(ramp))
        mask = (bin_idx == direction) & (speed > 0.05)
        result[mask] = ramp_arr[idx[mask]]

    # Where speed is very low, just use density
    still_ramp = " .+*#@"
    n = len(still_ramp)
    idx = np.clip(intensity * (n - 1), 0, n - 1).astype(np.int32)
    still_arr = np.array(list(still_ramp))
    result[speed <= 0.05] = still_arr[idx[speed <= 0.05]]

    return result


def render(u: np.ndarray, v: np.ndarray, p: np.ndarray, dye: np.ndarray,
           vort: np.ndarray, mode: str) -> np.ndarray:
    """
    Dispatch to appropriate shader based on mode.

    Args:
        u, v, p, dye, vort: Simulation fields
        mode: Shader mode name

    Returns:
        2D array of characters
    """
    if mode == 'density':
        return shader_density(np.clip(dye, 0, 1))
    elif mode == 'flow':
        return shader_flow(u, v)
    elif mode == 'vorticity':
        return shader_vorticity(vort)
    elif mode == 'composite':
        return shader_composite(dye, u, v)
    elif mode == 'pressure':
        return shader_density(np.clip((p + 1) * 0.5, 0, 1))
    else:
        return shader_density(np.clip(dye, 0, 1))


# =============================================================================
# Auto-Sources
# =============================================================================

def apply_auto_sources(u: np.ndarray, v: np.ndarray, dye: np.ndarray,
                        t: float, config: Config) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Add ambient fluid sources for visual interest.

    Args:
        u, v, dye: Simulation fields
        t: Current time
        config: Simulation configuration

    Returns:
        Tuple of (u, v, dye) with sources applied
    """
    H, W = dye.shape
    aspect = config.aspect_ratio
    radius = config.splat_radius * 0.7

    # Bottom-center rising plume (like smoke)
    cx = W // 2
    cy = H - 2
    v = splat(v, cx, cy, -2.0, radius, aspect)
    dye = splat(dye, cx, cy, 0.5 + 0.3 * np.sin(t * 3.0), radius * 0.8, aspect)

    # Side jets with oscillation
    phase = np.sin(t * 2.0) * 0.5
    u = splat(u, 2, H // 2, 2.0 + phase, radius, aspect)
    dye = splat(dye, 2, H // 2, 0.6, radius * 0.8, aspect)

    return u, v, dye


# =============================================================================
# Color Support
# =============================================================================

def init_colors():
    """Initialize curses color pairs for fluid visualization."""
    if not curses.has_colors():
        return False

    curses.start_color()
    curses.use_default_colors()

    # Color pairs: index -> (foreground, background)
    # We'll use these for dye intensity / vorticity visualization
    colors = [
        (curses.COLOR_BLUE, -1),
        (curses.COLOR_CYAN, -1),
        (curses.COLOR_GREEN, -1),
        (curses.COLOR_YELLOW, -1),
        (curses.COLOR_RED, -1),
        (curses.COLOR_MAGENTA, -1),
        (curses.COLOR_WHITE, -1),
    ]

    for i, (fg, bg) in enumerate(colors, start=1):
        curses.init_pair(i, fg, bg)

    return True


def get_color_pair(intensity: float, vort_val: float = 0.0) -> int:
    """
    Map intensity and vorticity to a curses color pair.

    Args:
        intensity: Dye intensity [0, 1]
        vort_val: Vorticity value (positive = warm, negative = cool)

    Returns:
        Curses color pair number
    """
    if intensity < 0.1:
        return 0  # Default colors

    # Map intensity to color index (1-7)
    idx = int(np.clip(intensity * 6, 0, 5)) + 1
    return idx


# =============================================================================
# Main Loop
# =============================================================================

class FluidSimulation:
    """Main fluid simulation class."""

    def __init__(self, height: int, width: int):
        """Initialize simulation fields."""
        self.height = height
        self.width = width
        self.config = Config()

        # Simulation fields
        self.u = np.zeros((height, width), dtype=np.float32)
        self.v = np.zeros((height, width), dtype=np.float32)
        self.p = np.zeros((height, width), dtype=np.float32)
        self.dye = np.zeros((height, width), dtype=np.float32)

        # State
        self.current_shader = 0
        self.paused = False
        self.time = 0.0

        # Mouse state
        self.prev_mx = -1
        self.prev_my = -1

    def reset(self):
        """Reset all fields to zero."""
        self.u.fill(0)
        self.v.fill(0)
        self.p.fill(0)
        self.dye.fill(0)
        self.time = 0.0

    def handle_mouse(self, mx: int, my: int):
        """Handle mouse interaction for force/dye injection."""
        if self.prev_mx >= 0 and self.prev_my >= 0:
            dx = (mx - self.prev_mx) * self.config.force_multiplier
            dy = (my - self.prev_my) * self.config.force_multiplier

            self.u = splat(self.u, mx, my, dx, self.config.splat_radius, self.config.aspect_ratio)
            self.v = splat(self.v, mx, my, dy, self.config.splat_radius, self.config.aspect_ratio)
            self.dye = splat(self.dye, mx, my, 1.0, self.config.splat_radius, self.config.aspect_ratio)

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
            self.u, self.v, self.dye = apply_auto_sources(
                self.u, self.v, self.dye, self.time, self.config
            )

        # Physics step
        self.u, self.v, self.p, self.dye = step(
            self.u, self.v, self.p, self.dye, self.config
        )

        self.time += self.config.dt

    def render(self) -> np.ndarray:
        """Render current state to character grid."""
        vort = compute_vorticity(self.u, self.v)
        mode = SHADER_MODES[self.current_shader]
        return render(self.u, self.v, self.p, self.dye, vort, mode)

    def cycle_shader(self):
        """Cycle to next visualization shader."""
        self.current_shader = (self.current_shader + 1) % len(SHADER_MODES)

    def toggle_pause(self):
        """Toggle pause state."""
        self.paused = not self.paused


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
    has_colors = init_colors()

    # Get terminal size
    max_y, max_x = stdscr.getmaxyx()
    sim_h = max_y - 2  # Leave room for status bar
    sim_w = max_x

    # Initialize simulation
    sim = FluidSimulation(sim_h, sim_w)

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
            elif key == ord('+') or key == ord('='):
                sim.config.vorticity_strength = min(20.0, sim.config.vorticity_strength + 1.0)
            elif key == ord('-') or key == ord('_'):
                sim.config.vorticity_strength = max(0.0, sim.config.vorticity_strength - 1.0)
            elif key == ord('['):
                sim.config.pressure_iterations = max(10, sim.config.pressure_iterations - 10)
            elif key == ord(']'):
                sim.config.pressure_iterations = min(100, sim.config.pressure_iterations + 10)
            elif key == ord('g') or key == ord('G'):
                sim.config.gravity = -1.0 if sim.config.gravity == 0.0 else 0.0
            elif key == ord('a') or key == ord('A'):
                sim.config.auto_sources = not sim.config.auto_sources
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
                    sim = FluidSimulation(sim_h, sim_w)

            # --- SIMULATE ---
            sim.step()

            # --- RENDER ---
            char_grid = sim.render()

            # --- DISPLAY ---
            for row in range(min(sim_h, char_grid.shape[0])):
                line = ''.join(char_grid[row])
                try:
                    if has_colors and sim.config.color_mode:
                        # Simple color mode based on dye intensity
                        for col, ch in enumerate(line):
                            if col < sim_w:
                                intensity = sim.dye[row, col]
                                color = get_color_pair(intensity)
                                try:
                                    stdscr.addch(row, col, ch, curses.color_pair(color))
                                except curses.error:
                                    pass
                    else:
                        stdscr.addstr(row, 0, line[:sim_w])
                except curses.error:
                    pass

            # Status bar
            mode_name = SHADER_MODES[sim.current_shader]
            pause_str = "[PAUSED] " if sim.paused else ""
            auto_str = "Auto " if sim.config.auto_sources else ""
            grav_str = "Grav " if sim.config.gravity != 0.0 else ""
            status = f" {pause_str}FPS:{fps:5.1f} | Mode:{mode_name:10s} | Vort:{sim.config.vorticity_strength:4.1f} | {auto_str}{grav_str}| [V]iz [R]eset [Space]Pause [Q]uit "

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

            # Cap frame rate to ~60 FPS to avoid burning CPU
            target_dt = 1.0 / 60.0
            if dt_real < target_dt:
                time.sleep(target_dt - dt_real)

    finally:
        # Disable mouse motion tracking
        print('\033[?1003l', end='', flush=True)


def run():
    """Entry point for the fluid simulation."""
    curses.wrapper(main)


if __name__ == '__main__':
    run()
