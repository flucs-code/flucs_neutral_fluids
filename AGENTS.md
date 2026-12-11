# Working on flucs_neutral_fluids

## Shared framework guidance

Before running, implementing, testing, or modifying a system, read
`AGENTS.md` and `src/flucs/solvers/fourier/fourier_system.md` in the compatible
core flucs checkout. These provide the shared workflows and numerical
contracts. Locate core through the active installation or workspace and match
the core checkout to the plugin's development state. Use the local versions
when working on development branches. [Core agent guide](https://github.com/flucs-code/flucs/blob/main/AGENTS.md) · [Fourier system guide](https://github.com/flucs-code/flucs/blob/main/src/flucs/solvers/fourier/fourier_system.md)

Both systems use `FourierSolver`. Keep changes in the style of the
surrounding model, with explicit field loads, short comments for each step,
and small helpers for repeated Fourier operations.

When adding a system to this plugin, review the core Python, CUDA, and TOML
files first, then the forcing, diagnostics and postprocessing, and tests as
separate stages. Update this guide after those stages.

Use `ruff check src tests` and `ruff format --check src tests` for local
Python checks. Exercise the actual CUDA path for numerical changes and
compare at the recorded physical time. The shared pytest plugin supplies the
precision-dependent `tolerance` fixture and excludes `slow` tests by default.
Use `pytest -m slow` to select the statistical tests. Keep the committed
reference runs read-only during testing.

## Incompressible Navier-Stokes

`IncompressibleNSFourier` evolves a constant-density
incompressible fluid in a triply periodic box in a frame rotating at a
constant angular velocity `Omega * rotation_axis`. In physical units the
equations are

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

### Implementation conventions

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
- `helical_control` uses negative damping of the two curl eigenstates.
  Select the forced shell with `range_kmod` and keep it inside the solved
  grid. The signed `injection_imbalance` in `[-1, 1]` is the difference
  between the two branch powers divided by their sum. The target helicity
  input on a mode is twice its wavenumber magnitude times the modal energy
  input times this imbalance.

### Diagnostics and verification

- Keep the scalar `invariants`, spectral `invariants_1d`, and cumulative
  `fluxes` diagnostics separate. The default selection is energy. The
  available quantities are `W = <|u|²>/2`, `H = <u · omega>`, and
  `Z = <|omega|²>/2`, with box averages and dimensionless fields. Energy and
  helicity are inviscid 3D invariants. In strictly planar 2D, energy and
  enstrophy are conserved and helicity is zero. Full enstrophy can change
  through vortex stretching in 3D.
- Spectra and fluxes default to `kmod` and also support `kz`, `kx`, `ky`,
  and `kperp`. Use [the standalone postprocessing scripts](src/flucs_neutral_fluids/incompressible_ns_fourier/postprocessing)
  to check conservation and incompressibility and plot spectra and fluxes.
  Keep the shared `FlucsPostProcessing` loaders and restart-boundary metadata.
- The [regression tests](tests/incompressible_ns_fourier/regression) cover
  inertial-wave evolution, 2D Taylor–Green and ABC decay, the 3D Taylor–Green
  initial state, and a short restart of rotating helical turbulence in
  single and double precision.
- The [rotating turbulence statistical test](tests/incompressible_ns_fourier/statistics)
  uses a developed single-precision restart on a `128**3` grid with
  phase-shift dealiasing and polyhedral truncation. It compares energy
  budgets, the mean energy flux, and the body and dissipative tail of the
  energy spectrum.

## Reduced rotating hydrodynamics

`RRHDFourier` evolves the streamfunction `phi` and parallel velocity `upar`
in a triply periodic box with rotation along $z$. The perpendicular velocity
has components $u_x=-\partial_y\phi$ and $u_y=\partial_x\phi$. In physical
units, with forcing and hyperdissipation omitted, the equations are

```math
\begin{aligned}
\frac{\partial \nabla_\perp^2\phi}{\partial t}
 + \{\phi,\nabla_\perp^2\phi\}
 &= 2\Omega\frac{\partial u_\parallel}{\partial z}
    + \nu\nabla_\perp^4\phi,\\
\frac{\partial u_\parallel}{\partial t} + \{\phi,u_\parallel\}
 &= -2\Omega\frac{\partial \phi}{\partial z}
    + \nu\nabla_\perp^2 u_\parallel .
\end{aligned}
```

Here `nu` is the kinematic viscosity and `Omega` is the magnitude of the
angular velocity. The perpendicular Laplacian is
$\nabla_\perp^2=\partial_x^2+\partial_y^2$, and the Poisson bracket is
$\{f,g\}=(\partial_x f)(\partial_y g)-(\partial_y f)(\partial_x g)$.

The solver takes dimensionless box lengths and fields. The units of time,
`phi`, and `upar` are `L_ref/u_ref`, `L_ref*u_ref`, and `u_ref`,
respectively. The Reynolds and Rossby numbers have the same definitions
as in `IncompressibleNSFourier`, so the dimensionless coefficients of
viscosity and rotation are $1/\mathrm{Re}$ and $1/\mathrm{Ro}$, respectively.

### Implementation conventions

- Use the matching resources in the
  [RRHD system directory](src/flucs_neutral_fluids/rrhd_fourier).
  Store fields in `[phi, upar]` order, omitting `upar` in the planar path.
  Keep $k_\perp=0$ zero in both fields. The remaining $k_z=0$ modes
  evolve through the nonlinear terms.
- With `nz = 1` and infinite Rossby number, solve only for `phi` using
  two inverse and two forward transforms. With `upar` present, use
  three inverse and four forward transforms. At infinite Rossby number
  with `nz > 1`, the parallel velocity is passively advected. Perpendicular
  viscosity acts on each field. Core also provides perpendicular and
  parallel hyperdissipation.
- For `helical_control`, choose `range_kperp` and `range_kz` inside the
  solved grid and seed both polarisations for two-branch injection.
  `injection_imbalance` is the difference of the branch powers divided by
  their sum. The helicity injection per mode is $2k_\perp$ times that
  difference. The one-field planar path requires zero imbalance and a
  `range_kz` that includes zero.
- The planar `benavides` method uses fixed streamfunction forcing with
  random Fourier phases. Set `range_kmod` inside the solved grid and use
  `rms_acceleration` for the RMS horizontal acceleration. The force is
  regenerated from `rand_seed` on restart. The injected power depends on
  the flow. [Benavides and Bustamante](https://arxiv.org/abs/2605.03049)
- When the dynamics suggest a preference for one helicity, consider
  comparing the energy in the `u_plus` and `u_minus` polarisations, for
  example as a function of $k_\perp$ and $k_z$. These are linear
  polarisations, and a single branch can interact with itself. Add
  branch-resolved diagnostics when a specific physics question calls for them.

### Diagnostics and verification

- Keep `invariants`, `invariants_1d`, and `fluxes` separate. Energy is the
  default. The available quantities are $W=W_\phi+W_\parallel$,
  $H=2\langle u_\parallel\nabla_\perp^2\phi\rangle$, and
  $Z_\perp=\frac{1}{2}\langle(\nabla_\perp^2\phi)^2\rangle$.
  Energy and helicity are inviscid invariants. Perpendicular enstrophy is
  conserved in the planar limit and its rotating budget includes a linear
  term. The scalar `save_components` option saves `Wphi`, `Wupar`, and
  their equal and opposite linear exchange rates.
- Spectra and fluxes default to `kperp` and also support `kz`. The parallel
  spectra use signed `kz` and the parallel cumulative fluxes use `kz_abs`.
  Follow the [standalone postprocessing scripts](src/flucs_neutral_fluids/rrhd_fourier/postprocessing)
  for conservation, spectra, and fluxes, using the shared postprocessing
  loaders and restart-boundary metadata.
- The [regression tests](tests/rrhd_fourier/regression) cover inertial waves,
  Taylor–Green decay in the one- and two-field paths, passive parallel
  advection, and short forced restarts in single and double precision.
- The [statistical tests](tests/rrhd_fourier/statistics) continue developed
  single-precision states with the same physical parameters as the
  corresponding short regressions. The `1024**2` `benavides_turbulence`
  case uses the physical parameters of Fig. 1 in the paper above and
  compares the inverse energy and forward enstrophy ranges. The
  `128**3` `rotating_helical_turbulence` case uses finite Rossby number
  and phase-shift dealiasing with polyhedral truncation. It checks
  energy and helicity injection, the energy split, and perpendicular and
  parallel spectra and fluxes, with a separate comparison of the
  perpendicular dissipative tail. Both rotating regressions and the
  statistical test load the same saturated checkpoint.
