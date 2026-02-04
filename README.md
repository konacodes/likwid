# Likwid

**Real-time fluid simulations rendered as ASCII art in your terminal.**

```
                    .  ..~-~..  .
               . .~=##@@@@@@##=~. .
            . .=#@@@@@@@@@@@@@@@@#=. .
           .-#@@@@@@//||\\@@@@@@@@#-.
          .=@@@@@@/  ||  \@@@@@@@@@@=.
         .-@@@@@/    ||    \@@@@@@@@@-.
         .#@@@@|     ||     |@@@@@@@@#.
         -@@@@@\     ||     /@@@@@@@@@-
         .#@@@@@@\   ||   /@@@@@@@@@@#.
          =@@@@@@@@\ || /@@@@@@@@@@@@=
           -#@@@@@@@@||@@@@@@@@@@@@#-
            .=#@@@@@@@@@@@@@@@@@@#=.
               .~=#@@@@@@@@@@#=~.
                    ..~~~~..
```

Likwid provides two physically-accurate fluid simulation engines that render in real-time as ASCII art:

- **Navier-Stokes Smoke Simulation** - Watch swirling, rising smoke with vorticity confinement
- **Shallow Water Equations** - Simulate waves, ripples, and water flow over terrain

Both simulations are fully interactive, support mouse input for adding forces and fluid, and run entirely in your terminal with beautiful ASCII visualization.

## Features

- Real-time physics simulation using NumPy
- Multiple ASCII "shaders" for different visualizations (density, flow, vorticity, composite)
- Interactive mouse support - click and drag to add fluid and forces
- Configurable physics parameters
- Multiple terrain presets for water simulation (bowl, slope, ridge, random)
- Color support in terminals that support it
- Resizes dynamically with your terminal

## Installation

### Using uv (recommended)

```bash
uv tool install likwid
```

### Using pip

```bash
pip install likwid
```

### From source

```bash
git clone https://github.com/jace/likwid.git
cd likwid
uv sync
```

## Usage

### Smoke/Fluid Simulation (Navier-Stokes)

```bash
likwid-fluid
```

Or run directly:

```bash
uv run python -m likwid.fluid_ascii
```

**Controls:**

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `V` | Cycle visualization mode (density/flow/vorticity/composite/pressure) |
| `R` | Reset simulation |
| `Space` | Pause/unpause |
| `S` | Single step (when paused) |
| `A` | Toggle auto-sources |
| `G` | Toggle gravity |
| `+`/`-` | Adjust vorticity strength |
| `[`/`]` | Adjust pressure solver iterations |
| Mouse drag | Add fluid and forces |

### Water Simulation (Shallow Water Equations)

```bash
likwid-water
```

Or run directly:

```bash
uv run python -m likwid.water_ascii
```

**Controls:**

| Key | Action |
|-----|--------|
| `Q` | Quit |
| `V` | Cycle visualization mode (water_height/waves/flow/combined) |
| `T` | Cycle terrain preset |
| `R` | Reset simulation |
| `Space` | Pause/unpause |
| `S` | Single step (when paused) |
| `D` | Toggle drain (open bottom boundary) |
| `W` | Add wave from left |
| `F` | Toggle rain |
| `P` | Toggle water spout |
| `A` | Toggle auto-sources |
| `+`/`-` | Adjust gravity |
| Mouse click/drag | Add water and push momentum |

## Visualization Modes

### Smoke Simulation Shaders

- **density** - Classic density visualization using character brightness
- **flow** - Directional characters showing velocity vectors
- **vorticity** - Shows rotational motion (positive/negative curl)
- **composite** - Combines density with directional flow characters
- **pressure** - Visualize the pressure field

### Water Simulation Shaders

- **water_height** - Depth-based rendering, shows terrain when dry
- **waves** - Highlights wave crests and troughs using surface curvature
- **flow** - Directional characters showing water flow
- **combined** - Full visualization with depth, flow direction, and wave crests

## Physics

### Navier-Stokes (Smoke)

The smoke simulation implements the incompressible Navier-Stokes equations:

- Semi-Lagrangian advection with MacCormack correction
- Jacobi iteration pressure solver
- Vorticity confinement to preserve swirling motion
- Configurable dissipation and diffusion

### Shallow Water Equations (Water)

The water simulation uses the 2D shallow water equations:

- Lax-Friedrichs numerical scheme for stability
- Adaptive timestep via CFL condition
- Terrain interaction (bed slope source terms)
- Configurable friction and gravity
- Optional drain boundary and rain sources

## Requirements

- Python 3.9+
- NumPy
- A terminal with curses support (Linux, macOS, WSL)

## Development

```bash
# Clone and install with dev dependencies
git clone https://github.com/jace/likwid.git
cd likwid
uv sync --all-extras

# Run tests
uv run pytest

# Run a simulation
uv run python -m likwid.fluid_ascii
```

## License

MIT License - see [LICENSE](LICENSE) for details.
