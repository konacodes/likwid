# Technical Documentation: Fluid Simulation Framework

This document provides a rigorous mathematical and computational treatment of the two fluid simulation systems implemented in this codebase: (1) an incompressible Navier-Stokes solver for smoke/gas dynamics, and (2) a Shallow Water Equations (SWE) solver for free-surface water flow. Both simulators employ real-time numerical methods suitable for interactive visualization in terminal environments.

---

## Table of Contents

1. [Mathematical Foundations](#1-mathematical-foundations)
   - [1.1 Incompressible Navier-Stokes Equations](#11-incompressible-navier-stokes-equations)
   - [1.2 Shallow Water Equations](#12-shallow-water-equations)
2. [Numerical Methods](#2-numerical-methods)
   - [2.1 Semi-Lagrangian Advection](#21-semi-lagrangian-advection)
   - [2.2 MacCormack Correction](#22-maccormack-correction)
   - [2.3 Pressure Poisson Solver (Jacobi Iteration)](#23-pressure-poisson-solver-jacobi-iteration)
   - [2.4 Lax-Friedrichs Scheme for Hyperbolic Conservation Laws](#24-lax-friedrichs-scheme-for-hyperbolic-conservation-laws)
   - [2.5 CFL Stability Conditions](#25-cfl-stability-conditions)
3. [Implementation Details](#3-implementation-details)
   - [3.1 Grid Discretization](#31-grid-discretization)
   - [3.2 Boundary Conditions](#32-boundary-conditions)
   - [3.3 Aspect Ratio Correction](#33-aspect-ratio-correction)
   - [3.4 Vorticity Confinement](#34-vorticity-confinement)
4. [Comparative Analysis](#4-comparative-analysis)
   - [4.1 Physical Model Differences](#41-physical-model-differences)
   - [4.2 Appropriate Use Cases](#42-appropriate-use-cases)
   - [4.3 Numerical Stability Considerations](#43-numerical-stability-considerations)
5. [References](#5-references)

---

## 1. Mathematical Foundations

### 1.1 Incompressible Navier-Stokes Equations

The smoke simulation implements a solution to the incompressible Navier-Stokes equations, which govern the motion of viscous, constant-density fluids. In the inviscid limit (neglecting viscosity, which is appropriate for visual smoke simulation where numerical diffusion dominates), the equations reduce to the Euler equations.

#### Governing Equations

The momentum equation in Eulerian form:

$$\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u} \cdot \nabla)\mathbf{u} = -\frac{1}{\rho}\nabla p + \mathbf{f}$$

The incompressibility constraint (mass conservation for constant density):

$$\nabla \cdot \mathbf{u} = 0$$

Where:
- $\mathbf{u} = (u, v)$ is the velocity field
- $p$ is the pressure field
- $\rho$ is the (constant) fluid density
- $\mathbf{f}$ represents external body forces

#### Physical Interpretation of Terms

| Term | Physical Meaning |
|------|------------------|
| $\frac{\partial \mathbf{u}}{\partial t}$ | Local acceleration (rate of change of velocity at a fixed point) |
| $(\mathbf{u} \cdot \nabla)\mathbf{u}$ | Convective acceleration (material derivative contribution) |
| $-\frac{1}{\rho}\nabla p$ | Pressure gradient force (enforces incompressibility) |
| $\nabla \cdot \mathbf{u} = 0$ | Divergence-free condition (volume preservation) |

#### Scalar Transport

The dye concentration field $\phi$ satisfies a passive scalar transport equation:

$$\frac{\partial \phi}{\partial t} + \mathbf{u} \cdot \nabla \phi = -\lambda \phi$$

where $\lambda$ is a dissipation coefficient modeling diffusion and decay.

### 1.2 Shallow Water Equations

The water simulation solves the 2D Shallow Water Equations (SWE), also known as the Saint-Venant equations. These describe the flow of a thin layer of fluid under gravity where vertical accelerations are negligible compared to horizontal accelerations, and the pressure distribution is approximately hydrostatic.

#### Derivation Context

The SWE are derived from depth-averaging the 3D Navier-Stokes equations under the assumptions:
1. The horizontal length scale $L$ is much larger than the vertical scale $H$ (shallow water approximation: $H/L \ll 1$)
2. Vertical accelerations are negligible (hydrostatic pressure)
3. The flow is vertically uniform

#### Conservation Form

The SWE can be written as a hyperbolic system of conservation laws:

$$\frac{\partial \mathbf{U}}{\partial t} + \frac{\partial \mathbf{F}}{\partial x} + \frac{\partial \mathbf{G}}{\partial y} = \mathbf{S}$$

Where the conserved variables, fluxes, and source terms are:

$$\mathbf{U} = \begin{pmatrix} h \\ hu \\ hv \end{pmatrix}, \quad
\mathbf{F} = \begin{pmatrix} hu \\ hu^2 + \frac{1}{2}gh^2 \\ huv \end{pmatrix}, \quad
\mathbf{G} = \begin{pmatrix} hv \\ huv \\ hv^2 + \frac{1}{2}gh^2 \end{pmatrix}$$

$$\mathbf{S} = \begin{pmatrix} 0 \\ -gh\frac{\partial b}{\partial x} - \tau_x \\ -gh\frac{\partial b}{\partial y} - \tau_y \end{pmatrix}$$

#### Variable Definitions

| Variable | Definition | Units |
|----------|------------|-------|
| $h$ | Water depth (surface elevation minus bottom) | [L] |
| $u, v$ | Depth-averaged velocity components | [L/T] |
| $hu, hv$ | Momentum per unit area (discharge) | [L^2/T] |
| $g$ | Gravitational acceleration | [L/T^2] |
| $b$ | Bottom topography (bathymetry) | [L] |
| $\tau_x, \tau_y$ | Bottom friction terms | [L^2/T^2] |

#### Physical Interpretation

1. **Mass Conservation** (first equation): $\frac{\partial h}{\partial t} + \nabla \cdot (h\mathbf{u}) = 0$
   - Water volume is conserved; changes in depth equal net flux divergence

2. **Momentum Conservation** (second and third equations):
   - The $hu^2 + \frac{1}{2}gh^2$ term combines convective momentum flux with hydrostatic pressure
   - Bed slope terms $-gh\nabla b$ drive flow from high to low elevation
   - Friction terms $\tau$ dissipate energy

#### Wave Speed

The characteristic wave speed (gravity wave celerity) for the linearized SWE:

$$c = \sqrt{gh}$$

This determines the speed at which disturbances propagate and is critical for the CFL condition.

---

## 2. Numerical Methods

### 2.1 Semi-Lagrangian Advection

The smoke simulator employs semi-Lagrangian advection, a method introduced by Stam (1999) that unconditionally stable for arbitrarily large time steps.

#### Algorithm

For a field $\phi$ advected by velocity $\mathbf{u}$, the semi-Lagrangian update at grid point $\mathbf{x}$ is:

$$\phi^{n+1}(\mathbf{x}) = \phi^n(\mathbf{x} - \Delta t \cdot \mathbf{u}(\mathbf{x}))$$

**Procedure:**
1. For each grid cell center $\mathbf{x}_{i,j}$, trace backward along the velocity field by $-\Delta t \cdot \mathbf{u}_{i,j}$
2. The departure point $\mathbf{x}_d = \mathbf{x}_{i,j} - \Delta t \cdot \mathbf{u}_{i,j}$ typically falls between grid points
3. Interpolate the field value at $\mathbf{x}_d$ using bilinear interpolation
4. Assign this interpolated value to $\phi^{n+1}_{i,j}$

#### Bilinear Interpolation

For a point $(x, y)$ in cell with corners at $(x_0, y_0), (x_1, y_0), (x_0, y_1), (x_1, y_1)$:

$$\phi(x, y) = (1-s)(1-t)\phi_{00} + s(1-t)\phi_{10} + (1-s)t\phi_{01} + st\phi_{11}$$

where $s = x - x_0$ and $t = y - y_0$ (assuming unit grid spacing).

#### Implementation (from `fluid_ascii.py`)

```python
def advect(field, u, v, dt, aspect, dissipation=1.0):
    H, W = field.shape
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)

    # Trace backwards (aspect correction on vertical)
    x_back = x - dt * u
    y_back = y - dt * v / aspect

    # Bilinear interpolation at departure points
    result = bilinear_sample(field, y_back, x_back)
    return result * dissipation
```

### 2.2 MacCormack Correction

Pure semi-Lagrangian advection introduces significant numerical diffusion. The MacCormack predictor-corrector scheme reduces this diffusion while maintaining stability.

#### Theory

MacCormack (1969) proposed a two-step method:
1. **Predictor**: Forward advection $\hat{\phi} = A(\phi, \Delta t)$
2. **Corrector**: Backward advection of result $\hat{\hat{\phi}} = A(\hat{\phi}, -\Delta t)$
3. **Error estimation**: $e = \phi - \hat{\hat{\phi}}$
4. **Correction**: $\phi^{n+1} = \hat{\phi} + \frac{1}{2}e$

The corrected value:

$$\phi^{n+1} = \hat{\phi} + \frac{1}{2}(\phi^n - \hat{\hat{\phi}})$$

#### Clamping for Stability

MacCormack can introduce new extrema (overshoots). The implementation clamps the corrected value to the range of neighboring values in the original field:

```python
def advect_maccormack(field, u, v, dt, aspect, dissipation=1.0):
    # Forward advection
    phi_hat = advect(field, u, v, dt, aspect)

    # Backward advection
    phi_hat_hat = advect(phi_hat, u, v, -dt, aspect)

    # Error correction
    corrected = phi_hat + 0.5 * (field - phi_hat_hat)

    # Clamp to local min/max of source field
    f_min = minimum_of_neighbors(field)
    f_max = maximum_of_neighbors(field)
    result = np.clip(corrected, f_min, f_max)

    return result * dissipation
```

### 2.3 Pressure Poisson Solver (Jacobi Iteration)

To enforce the incompressibility constraint $\nabla \cdot \mathbf{u} = 0$, we solve a Poisson equation for pressure and then project the velocity field to be divergence-free.

#### Helmholtz-Hodge Decomposition

Any vector field $\mathbf{w}$ can be decomposed as:

$$\mathbf{w} = \mathbf{u} + \nabla p$$

where $\mathbf{u}$ is divergence-free ($\nabla \cdot \mathbf{u} = 0$) and $\nabla p$ is curl-free.

Taking the divergence:

$$\nabla \cdot \mathbf{w} = \nabla \cdot \mathbf{u} + \nabla^2 p = \nabla^2 p$$

#### Pressure Poisson Equation

$$\nabla^2 p = \nabla \cdot \mathbf{w}$$

Discretized using central differences on a uniform grid:

$$\frac{p_{i+1,j} + p_{i-1,j} + p_{i,j+1} + p_{i,j-1} - 4p_{i,j}}{\Delta x^2} = d_{i,j}$$

where $d_{i,j}$ is the discretized divergence.

#### Jacobi Iteration

Rearranging for $p_{i,j}$:

$$p_{i,j}^{k+1} = \frac{1}{4}\left(p_{i+1,j}^k + p_{i-1,j}^k + p_{i,j+1}^k + p_{i,j-1}^k - \Delta x^2 \cdot d_{i,j}\right)$$

For unit grid spacing ($\Delta x = 1$):

```python
def pressure_jacobi(p, div, iterations=50):
    for _ in range(iterations):
        p_new = (roll(p,1,x) + roll(p,-1,x) +
                 roll(p,1,y) + roll(p,-1,y) - div) / 4.0

        # Neumann boundary conditions
        p_new[0,:] = p_new[1,:]    # Top
        p_new[-1,:] = p_new[-2,:]  # Bottom
        p_new[:,0] = p_new[:,1]    # Left
        p_new[:,-1] = p_new[:,-2]  # Right

        p = p_new
    return p
```

#### Velocity Projection

After solving for pressure, project velocity to be divergence-free:

$$\mathbf{u}^{n+1} = \mathbf{w} - \nabla p$$

```python
def project(u, v, p):
    dpdx = (roll(p,-1,x) - roll(p,1,x)) * 0.5
    dpdy = (roll(p,-1,y) - roll(p,1,y)) * 0.5
    return u - dpdx, v - dpdy
```

### 2.4 Lax-Friedrichs Scheme for Hyperbolic Conservation Laws

The water simulation employs the Lax-Friedrichs scheme, a classical first-order method for hyperbolic PDEs. While more diffusive than higher-order schemes, it is robust and simple to implement.

#### General Form

For a 2D conservation law $\frac{\partial U}{\partial t} + \frac{\partial F}{\partial x} + \frac{\partial G}{\partial y} = S$:

$$U_{i,j}^{n+1} = \frac{1}{4}(U_{i+1,j}^n + U_{i-1,j}^n + U_{i,j+1}^n + U_{i,j-1}^n) - \frac{\Delta t}{2\Delta x}(F_{i+1,j} - F_{i-1,j}) - \frac{\Delta t}{2\Delta y}(G_{i,j+1} - G_{i,j-1}) + \Delta t \cdot S_{i,j}$$

#### Implementation for SWE

```python
def lax_step(Q, F, G):
    # Lax-Friedrichs averaging
    Q_avg = 0.25 * (roll(Q,1,x) + roll(Q,-1,x) + roll(Q,1,y) + roll(Q,-1,y))

    # Centered flux differences
    dFdx = (roll(F,-1,x) - roll(F,1,x)) / (2.0 * dx)
    dGdy = (roll(G,-1,y) - roll(G,1,y)) / (2.0 * dy)

    return Q_avg - dt * (dFdx + dGdy)

# Apply to each conserved variable
h_new = lax_step(h, F0, G0)
hu_new = lax_step(hu, F1, G1)
hv_new = lax_step(hv, F2, G2)
```

#### Source Term Treatment

Bed slope and friction source terms are added explicitly:

```python
# Bed slope forcing
dbdx = (roll(b,-1,x) - roll(b,1,x)) / (2.0 * dx)
dbdy = (roll(b,-1,y) - roll(b,1,y)) / (2.0 * dy)
hu_new -= dt * g * h * dbdx
hv_new -= dt * g * h * dbdy

# Linear friction (implicit treatment for stability)
hu_new /= (1.0 + dt * friction)
hv_new /= (1.0 + dt * friction)
```

### 2.5 CFL Stability Conditions

Both simulations require time step restrictions for numerical stability.

#### Navier-Stokes (Semi-Lagrangian)

Semi-Lagrangian advection is unconditionally stable, but accuracy degrades for large CFL numbers. The implementation uses a fixed time step with the understanding that:

$$\text{CFL} = \frac{|\mathbf{u}|_{\max} \Delta t}{\Delta x} \lesssim 1$$

provides good accuracy.

#### Shallow Water Equations

The Lax-Friedrichs scheme requires:

$$\Delta t \leq \frac{\Delta x}{|u| + |v| + \sqrt{gh}}$$

The wave speed $c = \sqrt{gh}$ often dominates. The implementation computes an adaptive time step:

```python
def compute_dt(h, hu, hv, dx, g, max_dt=0.2):
    h_safe = np.maximum(h, eps)
    u = hu / h_safe
    v = hv / h_safe

    # Maximum characteristic speed
    c_max = np.sqrt(g * np.max(h_safe)) + np.max(np.abs(u)) + np.max(np.abs(v))

    # CFL < 0.5 for safety margin
    dt = 0.4 * dx / max(c_max, eps)
    return min(dt, max_dt)
```

---

## 3. Implementation Details

### 3.1 Grid Discretization

Both simulations use a **collocated grid** where all variables (velocity components, pressure, scalar fields) are stored at cell centers. This differs from the staggered MAC (Marker-And-Cell) grid commonly used in production fluid solvers.

#### Collocated Grid

```
    j-1    j    j+1
     |     |     |
   --+-----+-----+--
     |     |     |
i-1  |  o  |  o  |      o = cell center (u, v, p, phi stored here)
     |     |     |
   --+-----+-----+--
     |     |     |
 i   |  o  |  o  |
     |     |     |
   --+-----+-----+--
```

**Advantages:**
- Simpler indexing and memory layout
- Easier interpolation for visualization
- Straightforward implementation

**Disadvantages:**
- Susceptible to pressure-velocity decoupling (checkerboard modes)
- Requires careful treatment of boundary conditions

The pressure solver's Jacobi iteration naturally suppresses checkerboard modes through its averaging operation.

### 3.2 Boundary Conditions

#### Navier-Stokes Simulation

**Pressure (Neumann):** Zero normal gradient at all boundaries

$$\frac{\partial p}{\partial n}\bigg|_{\partial\Omega} = 0$$

Implementation: Ghost cell mirroring

```python
p[0, :] = p[1, :]      # Top
p[-1, :] = p[-2, :]    # Bottom
p[:, 0] = p[:, 1]      # Left
p[:, -1] = p[:, -2]    # Right
```

**Velocity (Dirichlet):** No-penetration (zero normal velocity)

```python
u[:, 0] = 0.0    # Left wall: no horizontal flow
u[:, -1] = 0.0   # Right wall
v[0, :] = 0.0    # Top wall: no vertical flow
v[-1, :] = 0.0   # Bottom wall
```

#### Shallow Water Simulation

**Solid Walls (Reflective):** Zero normal momentum, depth copied from interior

```python
hu[:, 0] = 0.0   # Left: no x-momentum
hu[:, -1] = 0.0  # Right
hv[0, :] = 0.0   # Top: no y-momentum

h[:, 0] = h[:, 1]    # Copy depth
h[:, -1] = h[:, -2]
h[0, :] = h[1, :]
```

**Open Boundary (Drain):** Zero depth and momentum at bottom

```python
if drain:
    h[-1, :] = 0.0
    hu[-1, :] = 0.0
    hv[-1, :] = 0.0
```

### 3.3 Aspect Ratio Correction

Terminal characters are typically taller than they are wide (approximately 2:1 height:width ratio). Without correction, circular features would appear as vertical ellipses.

#### Correction Factor

Let $\alpha$ = character height / character width $\approx 2.0$.

For isotropic appearance, vertical distances must be scaled:

$$y_{\text{visual}} = y_{\text{grid}} \cdot \alpha$$

#### Application in Advection

```python
# Trace backwards with aspect correction
x_back = x - dt * u
y_back = y - dt * v / aspect  # Vertical velocity scaled down
```

#### Application in Gaussian Splat

```python
dx = x - pos_x
dy = (y - pos_y) * aspect  # Vertical distance scaled up

dist_sq = dx**2 + dy**2
strength = exp(-dist_sq / (2 * radius**2))
```

### 3.4 Vorticity Confinement

Numerical diffusion causes vortices to dissipate faster than they should physically. Vorticity confinement (Fedkiw et al., 2001) counteracts this by injecting energy back into rotational structures.

#### Vorticity Computation

In 2D, vorticity is a scalar (the z-component of the 3D curl):

$$\omega = \frac{\partial v}{\partial x} - \frac{\partial u}{\partial y}$$

```python
def compute_vorticity(u, v):
    dvdx = (roll(v,-1,x) - roll(v,1,x)) * 0.5
    dudy = (roll(u,-1,y) - roll(u,1,y)) * 0.5
    return dvdx - dudy
```

#### Confinement Force

The confinement force is constructed to:
1. Point toward vortex centers (down the gradient of $|\omega|$)
2. Have magnitude proportional to vorticity

$$\mathbf{N} = \frac{\nabla|\omega|}{|\nabla|\omega|| + \epsilon}$$

$$\mathbf{f}_{\text{conf}} = \epsilon_{\text{conf}} \cdot (\mathbf{N} \times \boldsymbol{\omega})$$

In 2D, this cross product gives:

$$f_x = N_y \cdot \omega, \quad f_y = -N_x \cdot \omega$$

```python
def apply_vorticity_confinement(u, v, vort, strength, dt):
    abs_vort = np.abs(vort)

    # Gradient of |omega|
    eta_x = (roll(abs_vort,-1,x) - roll(abs_vort,1,x)) * 0.5
    eta_y = (roll(abs_vort,-1,y) - roll(abs_vort,1,y)) * 0.5

    # Normalize
    mag = sqrt(eta_x**2 + eta_y**2) + 1e-5
    eta_x /= mag
    eta_y /= mag

    # Cross product: N x omega
    fx = eta_y * vort * strength
    fy = -eta_x * vort * strength

    return u + dt * fx, v + dt * fy
```

---

## 4. Comparative Analysis

### 4.1 Physical Model Differences

| Aspect | Navier-Stokes (Smoke) | Shallow Water (Water) |
|--------|----------------------|----------------------|
| **Dimensions** | Full 2D velocity field | Depth-averaged 2D |
| **Incompressibility** | Strictly enforced via projection | Not applicable (free surface) |
| **Wave behavior** | No surface waves | Gravity waves ($c = \sqrt{gh}$) |
| **Conservation** | Momentum (approximately) | Mass and momentum (hyperbolic) |
| **Pressure role** | Enforces $\nabla \cdot \mathbf{u} = 0$ | Hydrostatic, in flux term |
| **Typical phenomena** | Smoke, fog, gas mixing | Tsunamis, floods, shallow flows |

### 4.2 Appropriate Use Cases

#### Navier-Stokes (Smoke Simulation)

Best for:
- Smoke, steam, and gaseous phenomena
- Mixing and diffusion visualization
- Cases where incompressibility is key
- Scenarios without sharp interfaces

Not suitable for:
- Free surface flows
- Wave propagation
- Scenarios with significant depth variation

#### Shallow Water Equations

Best for:
- Open channel flow
- Dam breaks and flood simulation
- Tsunami and wave propagation
- Terrain-driven flows

Not suitable for:
- Deep water (violates shallow assumption)
- Vertical stratification
- 3D flow structures
- Scenarios where $H/L \sim 1$

### 4.3 Numerical Stability Considerations

#### Navier-Stokes Implementation

**Strengths:**
- Semi-Lagrangian advection is unconditionally stable
- MacCormack correction with clamping prevents oscillations
- Jacobi iteration converges smoothly

**Weaknesses:**
- Significant numerical diffusion (mitigated by MacCormack)
- Pressure solve may not fully converge with limited iterations
- Collocated grid can exhibit mild pressure-velocity decoupling

**Stability measures:**
- Dissipation factors for velocity (0.999) and dye (0.985)
- Clamping in MacCormack correction
- Fixed iteration count (50) balances accuracy vs. cost

#### Shallow Water Implementation

**Strengths:**
- Lax-Friedrichs is unconditionally stable for linear problems
- Adaptive time stepping respects CFL condition
- Implicit friction treatment prevents stiffness issues

**Weaknesses:**
- First-order accuracy (high numerical diffusion)
- Can produce spurious oscillations near discontinuities
- Wet/dry interface handling requires careful treatment

**Stability measures:**
- Adaptive CFL-based time stepping (CFL $\approx 0.4$)
- Velocity clamping ($|u|, |v| < 50$)
- Momentum clamping ($|hu|, |hv| < 100$)
- NaN detection and recovery
- Minimum depth threshold ($\epsilon = 10^{-6}$) for dry cells

---

## 5. References

1. Stam, J. (1999). "Stable Fluids." *Proceedings of SIGGRAPH 99*, pp. 121-128.
   - Foundational paper on semi-Lagrangian advection for real-time fluid simulation.

2. MacCormack, R.W. (1969). "The Effect of Viscosity in Hypervelocity Impact Cratering." *AIAA Paper 69-354*.
   - Original predictor-corrector scheme for improved advection accuracy.

3. Fedkiw, R., Stam, J., and Jensen, H.W. (2001). "Visual Simulation of Smoke." *Proceedings of SIGGRAPH 2001*, pp. 15-22.
   - Introduces vorticity confinement for visual smoke simulation.

4. Bridson, R. (2015). *Fluid Simulation for Computer Graphics*, 2nd Edition. CRC Press.
   - Comprehensive reference on fluid simulation methods.

5. LeVeque, R.J. (2002). *Finite Volume Methods for Hyperbolic Problems*. Cambridge University Press.
   - Mathematical foundation for conservation law numerics including Lax-Friedrichs.

6. Toro, E.F. (2009). *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd Edition. Springer.
   - Detailed treatment of shallow water equations and numerical methods.

7. Chorin, A.J. (1968). "Numerical Solution of the Navier-Stokes Equations." *Mathematics of Computation*, 22(104), pp. 745-762.
   - Projection method for incompressible flow.

8. Saint-Venant, A.J.C. (1871). "Theorie du mouvement non permanent des eaux." *Comptes Rendus de l'Academie des Sciences*, 73, pp. 147-154.
   - Original derivation of the shallow water equations.

---

## Appendix A: Complete Simulation Pipeline

### A.1 Navier-Stokes Time Step

```
function step(u, v, p, dye, config):
    // 1. Advection (MacCormack)
    u = advect_maccormack(u, u, v, dt)
    v = advect_maccormack(v, u, v, dt)
    dye = advect_maccormack(dye, u, v, dt)

    // 2. External forces
    v = v + gravity * dt

    // 3. Vorticity confinement
    vort = compute_vorticity(u, v)
    (u, v) = apply_vorticity_confinement(u, v, vort)

    // 4. Pressure projection
    div = compute_divergence(u, v)
    p = pressure_jacobi(p, div, iterations=50)
    (u, v) = project(u, v, p)

    return (u, v, p, dye)
```

### A.2 Shallow Water Time Step

```
function step_shallow_water(h, hu, hv, b, dt, dx, g, friction, drain):
    // Recover primitive variables
    u = hu / max(h, eps)
    v = hv / max(h, eps)

    // Compute fluxes
    F0 = hu
    F1 = hu*u + 0.5*g*h*h
    F2 = hu*v

    G0 = hv
    G1 = hv*u
    G2 = hv*v + 0.5*g*h*h

    // Lax-Friedrichs update
    h_new = lax_step(h, F0, G0)
    hu_new = lax_step(hu, F1, G1)
    hv_new = lax_step(hv, F2, G2)

    // Source terms
    hu_new -= dt * g * h * grad_x(b)
    hv_new -= dt * g * h * grad_y(b)

    // Friction (implicit)
    hu_new /= (1 + dt * friction)
    hv_new /= (1 + dt * friction)

    // Boundary conditions
    apply_boundary_conditions(h_new, hu_new, hv_new, drain)

    return (h_new, hu_new, hv_new)
```

---

*Document prepared for physics-minded readers. Mathematical notation follows standard conventions in computational fluid dynamics literature.*
