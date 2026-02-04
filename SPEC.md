# Fluid Simulation — ASCII TUI Implementation Checklist

## Core Data Structures
- [x] Grid sizing from terminal dimensions
- [x] Velocity fields (u, v)
- [x] Pressure field (p)
- [x] Dye field
- [x] Divergence and vorticity scratch buffers
- [x] Aspect ratio correction constant

## Physics Pipeline
- [x] Bilinear interpolation
- [x] Semi-Lagrangian advection
- [x] MacCormack correction
- [x] Splat function (Gaussian force/dye injection)
- [x] Divergence computation
- [x] Pressure solve (Jacobi iteration)
- [x] Pressure projection
- [x] Vorticity computation
- [x] Vorticity confinement
- [x] Complete step() function

## ASCII Shaders
- [x] Density shader (dye visualization)
- [x] Flow shader (directional characters)
- [x] Vorticity shader (rotation visualization)
- [x] Composite shader (dye + flow combined)
- [x] Shader selection/cycling

## Terminal I/O
- [x] Curses setup (colors, mouse, non-blocking)
- [x] Optimized rendering (full-row writes)
- [x] Status bar display
- [x] FPS tracking

## Input Handling
- [x] Mouse drag for force/dye injection
- [x] Keyboard controls (quit, reset, viz mode, etc.)
- [x] Mouse motion tracking

## Enhancements
- [x] Auto-sources (ambient emitters)
- [x] Color support (ANSI/curses colors)
- [x] Configuration parameters

## Testing
- [x] Physics function tests
- [x] Shader tests
