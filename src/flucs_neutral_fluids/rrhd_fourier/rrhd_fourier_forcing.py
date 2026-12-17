from math import isfinite

import numpy as np
from flucs.input import InvalidFlucsInputFileError
from flucs.solvers.fourier.fourier_system_forcing import FourierSystemForcing
from flucs.utilities.cupy import cupy_get_device_array


class RRHDFourierHelicalForcing(FourierSystemForcing):
    """
    Negative damping of the positive and negative RRHD wave polarisations.

    Parameters
    ----------
    energy_injection_rate : float
        Total target energy input to both eigenstates, summed over the
        forced Fourier modes.
    injection_imbalance : float
        Signed difference of the two powers divided by their sum, in [-1, 1].
        The target helicity input on each mode is 2 * kperp times the modal
        energy input times this imbalance.
    range_kperp, range_kz : list[float]
        Bounds on kperp and |kz|. Choose a band inside the solved modes.
    """

    explicit = True
    linear = False

    def setup_cuda_definitions(self) -> None:
        # Set the forcing range and count its modes.
        self.setup_forcing_range_kzkperp()

        # Validate energy injection rate and injection imbalance.
        energy_injection_rate = self.system.input[
            "forcing.energy_injection_rate"
        ]
        if not isfinite(energy_injection_rate) or energy_injection_rate < 0:
            raise InvalidFlucsInputFileError(
                "forcing.energy_injection_rate must be finite and nonnegative."
            )

        injection_imbalance = self.system.input["forcing.injection_imbalance"]
        if not -1 <= injection_imbalance <= 1:
            raise InvalidFlucsInputFileError(
                "forcing.injection_imbalance must be between -1 and 1."
            )

        # Get plus and minus injection.
        forcing_epsilon_plus = (
            energy_injection_rate * (1 + injection_imbalance) / 2
        )
        forcing_epsilon_minus = (
            energy_injection_rate * (1 - injection_imbalance) / 2
        )

        # Define the injection rates per forced Fourier mode.
        self.system.module_options.define_float(
            "FORCING_EPSILON_PLUS",
            forcing_epsilon_plus / self.forced_mode_count,
        )
        self.system.module_options.define_float(
            "FORCING_EPSILON_MINUS",
            forcing_epsilon_minus / self.forced_mode_count,
        )


class RRHDFourierBenavidesForcing(FourierSystemForcing):
    """
    Fixed streamfunction forcing for planar flow, following the simulation
    setup in Benavides and Bustamante, "Triad phase dynamics determine
    cascade direction in two-dimensional turbulence"
    (https://arxiv.org/abs/2605.03049).

    Give each mode in the forced annulus the same streamfunction forcing
    amplitude and a random phase, with conjugate symmetry for a real force.
    Normalise the force so that sqrt(<|grad_perp f_phi|^2>) equals the requested
    RMS acceleration. Add f_phi directly to dphi/dt. The force stays fixed
    in time and is regenerated from the same seed on restart. Its energy
    injection rate depends on the evolving flow.

    Parameters
    ----------
    rms_acceleration : float
        RMS of the horizontal acceleration.
    range_kmod : list[float]
        Wavenumber bounds of the annulus inside the solved grid.
        In planar flow, kmod = kperp, so we use setup_forcing_range_kmod() below
    rand_seed : int
        Seed for the fixed random phases.
    """

    explicit = True
    linear = False

    def setup_cuda_definitions(self) -> None:
        # This forcing was defined for the one-field planar system.
        if self.system.number_of_fields != 1:
            raise InvalidFlucsInputFileError(
                "benavides forcing requires nz = 1 and rossby_number = inf."
            )

        self.rms_acceleration = self.system.input["forcing.rms_acceleration"]
        if not isfinite(self.rms_acceleration) or self.rms_acceleration < 0:
            raise InvalidFlucsInputFileError(
                "forcing.rms_acceleration must be finite and nonnegative."
            )

        self.rand_seed = self.system.input["forcing.rand_seed"]
        if not isinstance(self.rand_seed, int) or self.rand_seed < 0:
            raise InvalidFlucsInputFileError(
                "forcing.rand_seed must be an unsigned integer."
            )

        self.setup_forcing_range_kmod()

    def ready(self) -> None:
        # Draw one phase per conjugate pair, taking kx > 0 on ky = 0.
        _, kx, ky = self.system.get_broadcast_wavenumbers()
        independent_modes = self.forcing_range_mask & ((ky > 0) | (kx > 0))

        rng = np.random.default_rng(self.rand_seed)
        phases = rng.uniform(-np.pi, np.pi, np.count_nonzero(independent_modes))

        # Each independent mode contributes twice to <|grad_perp f_phi|^2>.
        kperp2 = kx**2 + ky**2
        norm = np.sqrt(2 * np.sum(kperp2[independent_modes]))

        forcing = np.zeros(self.system.half_tuple, dtype=self.system.complex)
        forcing[independent_modes] = (
            self.rms_acceleration / norm * np.exp(1j * phases)
        )

        # Both members of the ky = 0 conjugate pairs are stored.
        ikx = np.flatnonzero(independent_modes[0, :, 0])
        forcing[0, -ikx, 0] = forcing[0, ikx, 0].conj()

        # Upload the fixed Fourier coefficients to the forcing hook.
        forcing_global = cupy_get_device_array(
            module=self.system.cupy_module,
            array_name="benavides_forcing_global",
            shape=self.system.half_tuple,
            dtype=self.system.complex,
        )
        forcing_global.set(forcing)
