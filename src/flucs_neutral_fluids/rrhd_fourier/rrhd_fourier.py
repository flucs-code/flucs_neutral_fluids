"""
Pseudospectral solver for reduced rotating hydrodynamics.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from flucs.diagnostic import FlucsDiagnostic
from flucs.input import InvalidFlucsInputFileError
from flucs.solvers.fourier.fourier_system import FourierSystem
from flucs.solvers.fourier.fourier_system_forcing import FourierSystemForcing
from flucs.utilities.cupy import KernelWrapper

from .rrhd_fourier_diagnostics import (
    InvariantsDiag,
    InvariantsDiag1D,
    InvariantsFluxesDiag,
)
from .rrhd_fourier_forcing import (
    RRHDFourierBenavidesForcing,
    RRHDFourierHelicalForcing,
)


class RRHDFourier(FourierSystem):
    """
    Evolve the two-field RRHD system with rotation aligned along z.
    """

    # General setup for the two-field system, ordered as [phi, upar]
    number_of_fields = 2
    number_of_dft_derivatives = 3
    number_of_dft_bits = 4

    # System-specific kernels
    find_derivatives_kernel: KernelWrapper
    find_nonlinear_bits_kernel: KernelWrapper

    # Diagnostics
    diags: ClassVar[set[type[FlucsDiagnostic]]] = {
        InvariantsDiag,
        InvariantsDiag1D,
        InvariantsFluxesDiag,
    }

    # Supported forcing
    system_forcing_methods: ClassVar[dict[str, type[FourierSystemForcing]]] = {
        "helical_control": RRHDFourierHelicalForcing,
        "benavides": RRHDFourierBenavidesForcing,
    }

    def register_kernels(self) -> None:
        # Transform horizontal velocity and, when present, upar to real space.
        # The nonlinear products are ordered as
        #
        # 0: u_x^2 - u_y^2
        # 1: u_x * u_y
        # 2: u_x * upar  (two-field solver only)
        # 3: u_y * upar  (two-field solver only)

        super().register_kernels()
        if self.input["setup.linear"]:
            return

        # Register kernels
        self.find_derivatives_kernel = KernelWrapper(
            system=self,
            cuda_kernel_name="find_derivatives",
            grid=(self.half_cuda_grid_size,),
            block=(self.cuda_block_size,),
        )
        self.find_nonlinear_bits_kernel = KernelWrapper(
            system=self,
            cuda_kernel_name="find_nonlinear_bits",
            grid=(self.full_cuda_grid_size,),
            block=(self.cuda_block_size,),
            shared_mem=self.cuda_block_size * self.float().nbytes,
        )

        # Register functions
        def find_derivatives(
            current_dt, current_time, current_step, fields, memory
        ):
            self.find_derivatives_kernel(
                fields, memory["first_intermediates_fourier"]
            )

        def find_nonlinear_bits(
            current_dt, current_time, current_step, cfl, memory
        ):
            self.find_nonlinear_bits_kernel(
                memory["first_intermediates_real"],
                memory["second_intermediates_real"],
                cfl,
                self.cfl_rate,
            )

        self.nonlinear_operation, self.dft_bits = (
            self.create_dealiased_operation(
                n_in=self.number_of_dft_derivatives,
                n_out=self.number_of_dft_bits,
                create_first_intermediates=find_derivatives,
                create_second_intermediates=find_nonlinear_bits,
                combine_first_and_second_intermediates=True,
            )
        )

    def _interpret_input(self) -> None:
        # Ensure dimensionless parameters are positive
        for name in ("reynolds_number", "rossby_number"):
            value = self.input[f"parameters.{name}"]
            if not value > 0 or 1.0 / value > np.finfo(self.float).max:
                raise InvalidFlucsInputFileError(
                    f"parameters.{name} must be positive or +inf."
                )

        # Take inverses
        self.inverse_reynolds = 1.0 / self.input["parameters.reynolds_number"]
        self.inverse_rossby = 1.0 / self.input["parameters.rossby_number"]

        # Let the solver resolve the grid before selecting the fields and FFTs.
        super()._interpret_input()

        # A 2D run with no rotation resolves only phi
        if self.nz == 1 and self.inverse_rossby == 0.0:
            # Override these to avoid allocating the second field and its FFTs.
            self.number_of_fields = 1
            self.number_of_dft_derivatives = 2
            self.number_of_dft_bits = 2

            if (
                self.input["forcing.method"] == "helical_control"
                and self.input["forcing.injection_imbalance"] != 0.0
            ):
                raise InvalidFlucsInputFileError(
                    "helical_control requires injection_imbalance = 0 in 2D."
                )

    def _set_initial_conditions(self) -> None:
        """
        Set the initial fields, keeping the inherited restart path.
        """
        if self.restart_manager.data is not None:
            super()._set_initial_conditions()
            return

        match self.input["init.method"]:
            case "inertial_wave":
                self._set_inertial_wave()
            case "taylor_green_2d":
                self._set_analytic_solutions()
            case _:
                super()._set_initial_conditions()

    def _set_analytic_solutions(self) -> None:
        """
        Set the planar Taylor-Green streamfunction and zero upar.
        """
        if self.input["dimensions.Lx"] != self.input["dimensions.Ly"]:
            raise InvalidFlucsInputFileError(
                "taylor_green_2d requires equal horizontal box lengths."
            )
        if (
            self.nx < 3
            or self.half_ny < 2
            or not self.get_solved_grid_mask()[0, 1, 1]
        ):
            raise InvalidFlucsInputFileError(
                "The grid does not retain the modes needed for taylor_green_2d."
            )

        # Only the positive ky modes are stored.
        amplitude = self.input["init.amplitude"]
        self.fields_initial = np.zeros(
            (self.number_of_fields, *self.half_tuple), dtype=self.complex
        )

        # phi = amplitude * sin(2 pi x / Lx) * sin(2 pi y / Ly).
        self.fields_initial[0, 0, 1, 1] = -0.25 * amplitude
        self.fields_initial[0, 0, -1, 1] = 0.25 * amplitude

    def _set_inertial_wave(self) -> None:
        """
        Set an inertial wave with the requested helicity sign.
        """

        # Check that the input is valid for an inertial wave.
        mode = self.input["init.wavevector"]
        if (
            len(mode) != 3
            or any(type(n) is not int for n in mode)
            or not mode[0]
            or not any(mode[1:])
            or not self.inverse_rossby
        ):
            raise InvalidFlucsInputFileError(
                "inertial_wave requires rotation and an integer mode "
                "[kz, kx, ky] with nonzero parallel and perpendicular parts."
            )

        # Use the stored member of the conjugate pair.
        ikz, ikx, iky = (-n for n in mode) if mode[2] < 0 else mode
        if (
            any(
                abs(n) > (size - 1) // 2
                for n, size in zip(mode, self.full_tuple)
            )
            or not self.get_solved_grid_mask()[ikz, ikx, iky]
        ):
            raise InvalidFlucsInputFileError(
                "init.wavevector is outside the solved Fourier grid."
            )

        # Check that the sign is bounded
        helicity_sign = self.input["init.helicity_sign"]
        if helicity_sign not in (-1, 1):
            raise InvalidFlucsInputFileError("init.helicity_sign must be ±1.")

        # Initialise fields
        kperp = np.hypot(self.kx[ikx], self.ky[iky])
        coefficient = 0.5 * self.input["init.amplitude"]
        self.fields_initial = np.zeros(
            (self.number_of_fields, *self.half_tuple), dtype=self.complex
        )

        # phi = amplitude * cos(k dot x), upar = -sign * kperp * phi.
        self.fields_initial[0, ikz, ikx, iky] = coefficient
        self.fields_initial[1, ikz, ikx, iky] = (
            -helicity_sign * kperp * coefficient
        )
        if iky == 0:
            self.fields_initial[:, -ikz, -ikx, 0] = self.fields_initial[
                :, ikz, ikx, 0
            ].conj()

    def setup_initial_conditions(self) -> None:
        super().setup_initial_conditions()

        # Set the streamfunction gauge and remove the horizontal mean of upar.
        self.fields_initial[:, :, 0, 0] = 0

    def setup_cuda_definitions(self) -> None:
        super().setup_cuda_definitions()

        # Reynolds number is the same for all perpendicular components
        self.module_options.define_float(
            "INVERSE_REYNOLDS", self.inverse_reynolds
        )

        # Rossby number is a constant due to alignment along z
        self.module_options.define_float("INVERSE_ROSSBY", self.inverse_rossby)

        # Define such that the solver knows to use this systems hook
        self.module_options.define_flag("COMPLETE_TIMESTEP_STAGE")

    def compute_nonlinear_terms(
        self, current_dt, current_time, current_step, fields, calculate_cfl
    ) -> None:
        """
        Computes the dealiased nonlinear terms for the supplied fields.
        """
        self.nonlinear_operation(
            current_dt,
            current_time,
            current_step,
            fields,
            calculate_cfl=calculate_cfl,
        )

    def compute_linear_matrix_reference(self) -> np.ndarray:
        """
        Compute the linear matrix

        For k_perp > 0,  the two-field matrix is

            L = [   k_perp^2 / Re       i k_z      / (Ro k_perp^2) ]
                [ i k_z      / Ro         k_perp^2 / Re            ]

        The diagonal is perpendicular viscous damping. The off-diagonal terms
        couple phi and upar through rotation. The phi equation includes the
        inverse perpendicular Laplacian.

        At k_perp = 0, the matrix is zero and the fields are held at zero.
        """

        # Construct wavenumbers
        kz, kx, ky = self.get_broadcast_wavenumbers()
        kperp2 = kx**2 + ky**2

        matrix = np.zeros(
            (self.number_of_fields, self.number_of_fields, *self.half_tuple),
            dtype=self.complex,
        )

        # Perpendicular viscosity in phi component
        matrix[0, 0] = self.inverse_reynolds * kperp2

        if self.number_of_fields == 2:
            # Also add perpendicular viscosity to upar component
            matrix[1, 1] = matrix[0, 0]

            # Rotation couples the fields. Invert the perpendicular Laplacian
            # in the phi equation only on modes with perpendicular structure.
            matrix[1, 0] = np.where(
                kperp2 > 0, 1j * kz * self.inverse_rossby, 0.0
            )
            np.divide(
                matrix[1, 0],
                kperp2,
                out=matrix[0, 1],
                where=kperp2 > 0,
            )

        return matrix
