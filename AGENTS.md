# Working on this flucs system plugin

## Shared framework guidance

Before running, implementing, testing, or modifying a system, read
`AGENTS.md` and `src/flucs/solvers/fourier/fourier_system.md` in the compatible
core flucs checkout. These provide the shared workflows and numerical
contracts. Locate core through the active installation or workspace and match
the core checkout to the plugin's development state. Use the local versions
when working on development branches. [Core agent guide](https://github.com/flucs-code/flucs/blob/main/AGENTS.md) · [Fourier system guide](https://github.com/flucs-code/flucs/blob/main/src/flucs/solvers/fourier/fourier_system.md)

## System and governing equations

This plugin registers `IncompressibleNSFourier` for the `FourierSolver`.
It evolves a constant-density incompressible fluid in a triply periodic box
in a frame rotating at a constant angular velocity `Omega * rotation_axis`.
In physical units the equations are

```math
\frac{\partial \boldsymbol u}{\partial t}
 + (\boldsymbol u\cdot\nabla)\boldsymbol u
 + 2\boldsymbol\Omega\times\boldsymbol u
 = -\frac{1}{\rho}\nabla p
   + \nu\nabla^2\boldsymbol u + \boldsymbol f,
\qquad \nabla\cdot\boldsymbol u=0.
```

Here `nu` is the kinematic viscosity, `rho` is the constant density, and
`f` is any prescribed acceleration. The pressure includes the centrifugal
potential. Here `Omega` is the magnitude of the angular velocity.
The pseudospectral solver evaluates advection as the divergence of the
momentum flux and eliminates pressure through the Fourier projection.

Choose a reference length `L_ref` and speed `u_ref`. The units of time,
pressure, acceleration, and wavenumber are `L_ref/u_ref`,
`rho*u_ref**2`, `u_ref**2/L_ref`, and `1/L_ref`, respectively. The solver
takes dimensionless box lengths and fields. It uses

```math
\mathrm{Re}=\frac{u_{\mathrm{ref}}L_{\mathrm{ref}}}{\nu},
\qquad
\mathrm{Ro}=\frac{u_{\mathrm{ref}}}{2\Omega L_{\mathrm{ref}}}.
```

The dimensionless viscous coefficient is `1/Re`. The Coriolis term on the
left-hand side is `(1/Ro) * (rotation_axis × u)`. Set
`parameters.reynolds_number = inf` to disable ordinary viscosity and
`parameters.rossby_number = inf` to disable rotation. The system normalises
`parameters.rotation_axis`, which is entered in `[z, x, y]` order.
`[hyperdissipation]` and the forcing infrastructure come from core.

## Implementation conventions

- Use the Python, CUDA, and TOML files in
  [the system directory](src/flucs_neutral_fluids/incompressible_ns_fourier)
  together. The matching file stems are how core finds the CUDA source and
  defaults.
- Velocity components are ordered `[u_z, u_x, u_y]`. Fourier fields have
  shape `(3, nz, nx, half_ny)` with `half_ny = ny // 2 + 1`. The same three
  fields are allocated at `nz=1`. A strictly planar state also has
  `u_z=0` and uses zero rotation or rotation along z.
- Initialise and evolve a zero box-mean velocity. The initial fields are
  projected and the CUDA stage completion hook reapplies the constraint,
  including to the forcing contribution. The standalone projection helper
  preserves the zero mode. Mean removal belongs to the initialisation and
  stage hooks.
- Keep the CUDA linear matrix and the independent NumPy reference consistent
  with the left-hand-side convention. For nonzero `k`, the linear operator
  is `(k²/Re) I + P_k (rotation_axis × ·) P_k / Ro`, where `P_k` projects
  onto the plane perpendicular to `k`.
- The nonlinear path uses three inverse velocity transforms and five
  forward transforms of momentum flux components per real-space grid.
  Subtracting `u_z²` from each diagonal component makes the `zz` component
  zero. The pressure projection removes the gradient introduced by the
  subtraction. Keep the packed ordering documented where the kernels are
  registered. Load aliased inputs before storing the products and apply
  `DFT_FULLSIZE_FACTOR` to the projected divergence in the Fourier RHS hook.
  Use the shared dealiasing and FFT machinery.
- Keep changes in the style of the surrounding system. Use explicit field
  loads, short comments for each step, and small helpers for repeated Fourier
  operations such as projection and curl.

## Diagnostics and verification

- Keep the scalar `invariants`, spectral `invariants_1d`, and cumulative
  `fluxes` diagnostics separate. The default selection is energy. The
  available quantities are `W = <|u|²>/2`, `H = <u · omega>`, and
  `Z = <|omega|²>/2`, with box averages and dimensionless fields. Energy and
  helicity are inviscid 3D invariants. In strictly planar 2D, energy and
  enstrophy are conserved and helicity is zero. Full enstrophy can change
  through vortex stretching in 3D.
- Keep postprocessing scripts standalone and use the shared
  `FlucsPostProcessing` loaders and restart-boundary metadata.
- Follow the core test layout and shared pytest plugin. The existing
  [analytic tests](tests/incompressible_ns_fourier/regression)
  compare single- and double-precision results against inertial-wave
  evolution, 2D Taylor–Green and ABC decay, and the 3D Taylor–Green initial
  state. The expected fields are computed from formulas.
- Use `ruff check src tests` and `ruff format --check src tests` for local
  Python checks. Exercise the actual CUDA path for numerical changes and
  compare at the recorded physical time.
