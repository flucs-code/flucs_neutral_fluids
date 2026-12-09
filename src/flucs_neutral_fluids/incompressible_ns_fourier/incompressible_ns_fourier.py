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
from flucs.utilities.cupy import KernelWrapper, cupy_get_device_array

from .incompressible_ns_fourier_diagnostics import InvariantsDiag


class IncompressibleNSFourier(FourierSystem):
    """
    Fourier solver for incompressible Navier-Stokes equations. 
    """

    # General setup
    number_of_fields = 3 # ordered as u = (u_z, u_x, u_y)
    number_of_dft_derivatives = 6  # Velocity and vorticity
    number_of_dft_bits = 3  # Velocity cross vorticity

    # System-specific kernels
    project_vector_field_kernel: KernelWrapper
    find_derivatives_kernel: KernelWrapper
    find_nonlinear_bits_kernel: KernelWrapper

    # Diagnostics
    diags: ClassVar[set[type[FlucsDiagnostic]]] = {InvariantsDiag}

    def ready(self) -> None:
        super().ready()
        if self.input["forcing.method"] == "ornstein_uhlenbeck":
            # Use the same projected OU state in evolution and diagnostics.
            self.forcing_fields = cupy_get_device_array(
                self.cupy_module,
                "ornstein_uhlenbeck_forcing_global",
                (self.number_of_fields, *self.half_tuple),
                self.complex,
            )
            self.project_vector_field(self.forcing_fields, in_place=True)
            self.forcing_fields[:, 0, 0, 0] = 0

    def register_kernels(self) -> None:
        # Velocity and vorticity are transformed to real space together.
        # The first index of dft_derivatives is
        # 0: u_z
        # 1: u_x
        # 2: u_y
        # 3: omega_z
        # 4: omega_x
        # 5: omega_y

        # The nonlinear terms are the cross product (u x omega)
        # 0: u_x * omega_y - u_y * omega_x
        # 1: u_y * omega_z - u_z * omega_y
        # 2: u_z * omega_x - u_x * omega_z

        # The products are transformed back in [z, x, y] order and projected
        # onto divergence-free modes by the CUDA timestep hook.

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

    def prepare_forcing(self) -> None:
        # Call to the solvers usual forcing preparation
        super().prepare_forcing()

        # Project the Ornstein-Uhlenbeck forcing field to be divergence-free
        if self.input["forcing.method"] == "ornstein_uhlenbeck":
            self.project_vector_field(self.forcing_fields, in_place=True)
            self.forcing_fields[:, 0, 0, 0] = 0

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

        The mean mode is preserved.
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
