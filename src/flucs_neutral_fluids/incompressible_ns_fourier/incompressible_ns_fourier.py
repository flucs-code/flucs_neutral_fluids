"""
Pseudospectral Fourier implementation of incompressible Navier-stokes equations
with rigid-body rotation.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from flucs import cupy as cp
from flucs.diagnostic import FlucsDiagnostic
from flucs.input import InvalidFlucsInputFileError
from flucs.solvers.fourier.fourier_system import FourierSystem
from flucs.solvers.fourier.fourier_system_forcing import FourierSystemForcing
from flucs.utilities.cupy import KernelWrapper

from .incompressible_ns_fourier_diagnostics import (
    InvariantsDiag,
    InvariantsDiag1D,
    InvariantsFluxesDiag,
)
from .incompressible_ns_fourier_forcing import (
    IncompressibleNSFourierHelicalForcing,
)


class IncompressibleNSFourier(FourierSystem):
    """
    Fourier solver for incompressible Navier-Stokes equations.
    """

    # General setup
    number_of_fields = 3  # ordered as u = (u_z, u_x, u_y)
    number_of_dft_derivatives = 3  # Velocity
    number_of_dft_bits = 5  # Momentum flux

    # System-specific kernels
    project_vector_field_kernel: KernelWrapper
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
        "helical_control": IncompressibleNSFourierHelicalForcing,
    }

    def register_kernels(self) -> None:
        # Velocity is transformed to real space in [z, x, y] order.
        # Nonlinear terms are of the form 
        # 
        #    - P( u dot grad u ) = - P div (u u^T) 
        #                        = - P div (u u^T - u_z^2 I)
        #                        = - P (ik (u u^T - u_z^2 I))
        #
        # The five required products are
        #
        # 0: T_xx = u_x^2 - u_z^2
        # 1: T_yy = u_y^2 - u_z^2
        # 2: T_xy = u_x * u_y
        # 3: T_xz = u_x * u_z
        # 4: T_yz = u_y * u_z
        #
        # The Fourier divergence of the momentum flux is then projected

        super().register_kernels()

        # Register the field projection kernel for Python-side calls.
        self.project_vector_field_kernel = KernelWrapper(
            system=self,
            cuda_kernel_name="project_vector_field",
            grid=(self.half_cuda_grid_size,),
            block=(self.cuda_block_size,),
        )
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
        super()._interpret_input()

        # Ensure dimensionless parameters are positive
        for name in ("reynolds_number", "rossby_number"):
            value = self.input[f"parameters.{name}"]
            if not value > 0 or 1.0 / value > np.finfo(self.float).max:
                raise InvalidFlucsInputFileError(
                    f"parameters.{name} must be positive or +inf, "
                )

        # Parse rotation axis
        try:
            axis = np.asarray(
                self.input["parameters.rotation_axis"], dtype=float
            )
        except (TypeError, ValueError) as error:
            raise InvalidFlucsInputFileError(
                "parameters.rotation_axis must contain three finite components."
            ) from error
        if (
            axis.shape != (3,)
            or not np.all(np.isfinite(axis))
            or not np.any(axis)
        ):
            raise InvalidFlucsInputFileError(
                "parameters.rotation_axis must be a finite nonzero vector."
            )

        # Make rotation axis into a unit vector
        axis /= np.max(np.abs(axis))
        self.rotation_axis = axis / np.linalg.norm(axis)

        # Compute inverses
        self.inverse_reynolds = 1.0 / self.input["parameters.reynolds_number"]
        self.inverse_rossby = 1.0 / self.input["parameters.rossby_number"]

    def _set_initial_conditions(self) -> None:
        """
        Set the initial velocity for the analytic benchmark flows.
        """

        # Use restart data when provided
        if self.restart_manager.data is not None:
            super()._set_initial_conditions()
            return

        # Handle known initialisation methods
        method = self.input["init.method"]
        match method:
            case "inertial_wave":
                self._set_inertial_wave()
            case "taylor_green_2d" | "taylor_green_3d" | "abc":
                self._set_analytic_solutions(method)
            case _:
                super()._set_initial_conditions()

    def _set_analytic_solutions(self, method: str) -> None:
        """
        Set the initial velocity for the Taylor-Green vortices and ABC flow.
        """

        # Check the box used by the analytic solution is compatible with input
        Lz = self.input["dimensions.Lz"]
        Lx = self.input["dimensions.Lx"]
        Ly = self.input["dimensions.Ly"]

        lengths = (Lx, Ly) if method == "taylor_green_2d" else (Lz, Lx, Ly)
        if any(length != Lx for length in lengths):
            raise InvalidFlucsInputFileError(
                f"{method} requires equal box lengths along its active axes."
            )

        # Get the modes needed for the analytic solution and validate
        match method:
            case "taylor_green_2d":
                modes = ((0, 1, 1),)
            case "taylor_green_3d":
                modes = ((1, 1, 1),)
            case "abc":
                modes = ((1, 0, 0), (0, 1, 0), (0, 0, 1))

        solved = self.get_solved_grid_mask()
        for mode in modes:
            if any(index >= size for index, size in zip(mode, self.half_tuple)):
                raise InvalidFlucsInputFileError(
                    f"The grid is too small to initialise {method}."
                )
            if not solved[mode]:
                raise InvalidFlucsInputFileError(
                    f"The grid does not retain the modes needed for {method}."
                )

        # Grid phases, in [z, x, y] order
        z = (2 * np.pi / self.nz) * np.arange(self.nz)[:, None, None]
        x = (2 * np.pi / self.nx) * np.arange(self.nx)[None, :, None]
        y = (2 * np.pi / self.ny) * np.arange(self.ny)[None, None, :]

        # Construct the velocity components on the real-space grid
        match method:
            case "taylor_green_2d":
                u_z = 0.0
                u_x = np.sin(x) * np.cos(y)
                u_y = -np.cos(x) * np.sin(y)

            case "taylor_green_3d":
                u_z = 0.0
                u_x = np.sin(x) * np.cos(y) * np.cos(z)
                u_y = -np.cos(x) * np.sin(y) * np.cos(z)

            case "abc":
                # Equal ABC coefficients give curl(u) = (2 pi / Lx) u
                u_z = np.sin(y) + np.cos(x)
                u_x = np.sin(z) + np.cos(y)
                u_y = np.sin(x) + np.cos(z)

        # Transform each component using the solver's Fourier normalisation
        amplitude = self.input["init.amplitude"]
        self.fields_initial = np.empty(
            (self.number_of_fields, *self.half_tuple), dtype=self.complex
        )
        for index, component in enumerate((u_z, u_x, u_y)):
            self.fields_initial[index] = amplitude * np.fft.rfftn(
                np.broadcast_to(component, self.full_tuple), norm="forward"
            )

    def _set_inertial_wave(self) -> None:
        """
        Set a positive-helicity wave from a Fourier mode in [z, x, y] order.
        """

        mode = tuple(self.input["init.wavevector"])
        if (
            len(mode) != 3
            or not any(mode)
            or any(type(n) is not int for n in mode)
        ):
            raise InvalidFlucsInputFileError(
                "init.wavevector must contain three integer mode numbers "
                "and be nonzero."
            )

        # Store the conjugate partner if the requested mode has negative ky
        conjugate = mode[2] < 0
        ikz, ikx, iky = (-n for n in mode) if conjugate else mode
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

        # Construct an orthonormal basis perpendicular to the wavevector
        wavevector = np.array([self.kz[ikz], self.kx[ikx], self.ky[iky]])
        if conjugate:
            wavevector = -wavevector

        k_unit_vector = wavevector / np.linalg.norm(wavevector)
        reference = np.eye(3)[np.argmin(np.abs(k_unit_vector))]

        basis_e1 = np.cross(reference, k_unit_vector)
        basis_e1 /= np.linalg.norm(basis_e1)
        basis_e2 = np.cross(k_unit_vector, basis_e1)

        # The real wave has peak speed init.amplitude
        coefficient = (
            0.5 * self.input["init.amplitude"] * (basis_e1 + 1j * basis_e2)
        )
        if conjugate:
            coefficient = coefficient.conj()

        # On ky = 0, both members of the conjugate pair are stored
        self.fields_initial = np.zeros(
            (self.number_of_fields, *self.half_tuple), dtype=self.complex
        )
        self.fields_initial[:, ikz, ikx, iky] = coefficient
        if iky == 0:
            self.fields_initial[:, -ikz, -ikx, 0] = coefficient.conj()

    def setup_initial_conditions(self) -> None:
        # Call to the solvers usual initial condition setup
        super().setup_initial_conditions()

        # Project the initial velocity field to be divergence-free
        self.project_vector_field(self.fields_initial, in_place=True)
        self.fields_initial[:, 0, 0, 0] = 0

    def setup_cuda_definitions(self) -> None:
        super().setup_cuda_definitions()

        # Reynolds number is the same for all components
        self.module_options.define_float(
            "INVERSE_REYNOLDS", self.inverse_reynolds
        )

        # Rossby number is projected along the rotation axis for each component
        for axis, component in zip("ZXY", self.rotation_axis):
            self.module_options.define_float(
                f"INVERSE_ROSSBY_{axis}", self.inverse_rossby * component
            )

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
        Compute the linear matrix for the incompressible Navier-Stokes equations
        For nonzero wavevectors, this linear matrix is

            L = (|k|^2 / Re) I + (k dot e_omega) / (Ro |k|^2) (k cross ...)

        where I is the identity matrix, and e_omega is the unit vector along the
        rotation axis.
        """

        # Create wavevector of shape (number_of_fields, nz, nx, half_ny)
        wavevectors = np.stack(self.get_broadcast_wavenumbers(), axis=0)

        # Compute unit wavevector
        k2 = np.sum(wavevectors**2, axis=0)
        k_unit_vector = np.zeros_like(wavevectors)
        np.divide(wavevectors, np.sqrt(k2), out=k_unit_vector, where=k2 != 0)

        # Need to project the Rossby cross-product into the perpendicular plane
        rotation_projection = np.einsum(
            "i,i...->...", self.rotation_axis, k_unit_vector
        )
        cross_axis = k_unit_vector * (self.inverse_rossby * rotation_projection)

        # The projector is the identity at k = 0 (by assumption)
        cross_axis[:, 0, 0, 0] = self.inverse_rossby * self.rotation_axis

        # Unpack and build the coriolis term
        cross_z, cross_x, cross_y = cross_axis

        linear_matrix = np.zeros(
            (self.number_of_fields, self.number_of_fields, *self.half_tuple),
            dtype=self.complex,
        )
        linear_matrix[0, 1] = -cross_y
        linear_matrix[0, 2] = +cross_x
        linear_matrix[1, 0] = +cross_y
        linear_matrix[1, 2] = -cross_z
        linear_matrix[2, 0] = -cross_x
        linear_matrix[2, 1] = +cross_z

        # Viscosity contributes equally to the three diagonal entries.
        diagonal = np.arange(self.number_of_fields)
        linear_matrix[diagonal, diagonal] = self.inverse_reynolds * k2

        return linear_matrix

    def project_vector_field(self, fields, *, in_place: bool = False):
        """
        Project a Fourier vector field onto the perpendicular plane.

        In-place projection requires a writable array. For CuPy arrays,
        in-place projection also requires C-contiguous storage.

        The k=0 mode is preserved.
        """
        # Make a copy if not operating in place
        if not in_place:
            fields = fields.copy(order="C")

        # Check whether the operation will be performed on the CPU or GPU
        if isinstance(fields, cp.ndarray):
            self.project_vector_field_kernel(fields)
        else:
            # Get wavenumbers
            kz, kx, ky = self.get_broadcast_wavenumbers()

            # Construct norm
            k2 = kz * kz + kx * kx + ky * ky

            # Parallel component of the vector field
            parallel = kz * fields[0] + kx * fields[1] + ky * fields[2]
            np.divide(parallel, k2, out=parallel, where=k2 != 0)

            # Project out the parallel component from each field
            for field, wavenumber in zip(fields, (kz, kx, ky)):
                field -= wavenumber * parallel

        # Return the result (either in place or as a copy)
        return fields
