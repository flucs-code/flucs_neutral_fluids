from math import isfinite

from flucs.input import InvalidFlucsInputFileError
from flucs.solvers.fourier.fourier_system_forcing import FourierSystemForcing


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
