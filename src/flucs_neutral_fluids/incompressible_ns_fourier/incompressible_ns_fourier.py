"""Pseudospectral velocity formulation of rotating incompressible flow."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from flucs import cupy as cp
from flucs.diagnostic import FlucsDiagnostic
from flucs.input import InvalidFlucsInputFileError
from flucs.solvers.fourier.fourier_system import FourierSystem
from flucs.utilities.cupy import KernelWrapper, cupy_get_device_array

from .incompressible_ns_fourier_diagnostics import ScalarBudgetsDiag


class IncompressibleNSFourier(FourierSystem):
    """Evolve solenoidal velocity in [z, x, y] component order."""

    number_of_fields = 3
    number_of_dft_derivatives = 6  # Velocity and vorticity
    number_of_dft_bits = 3  # Velocity cross vorticity

    project_vector_field_kernel: KernelWrapper
    find_derivatives_kernel: KernelWrapper
    find_nonlinear_bits_kernel: KernelWrapper

    diags: ClassVar[set[type[FlucsDiagnostic]]] = {ScalarBudgetsDiag}

    def _interpret_input(self) -> None:
        super()._interpret_input()

        if min(self.nz_unpadded, self.nx_unpadded, self.ny_unpadded) <= 1:
            raise InvalidFlucsInputFileError(
                "IncompressibleNSFourier requires three active spatial axes."
            )

        for name in ("reynolds_number", "rossby_number"):
            value = self.input[f"parameters.{name}"]
            if not value > 0 or 1.0 / value > np.finfo(self.float).max:
                raise InvalidFlucsInputFileError(
                    f"parameters.{name} must be positive or +inf, "
                    "with a representable reciprocal."
                )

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

        # Rescale first to normalize large and small input components safely.
        axis /= np.max(np.abs(axis))
        self.rotation_axis = axis / np.linalg.norm(axis)
        self.viscosity = 1.0 / self.input["parameters.reynolds_number"]
        self.coriolis_rate = 1.0 / self.input["parameters.rossby_number"]

    def setup_cuda_definitions(self) -> None:
        super().setup_cuda_definitions()
        self.module_options.define_float("VISCOSITY", self.viscosity)
        for axis, component in zip("ZXY", self.rotation_axis):
            self.module_options.define_float(
                f"CORIOLIS_{axis}", self.coriolis_rate * component
            )
        self.module_options.define_flag("COMPLETE_TIMESTEP_STAGE")

    def register_kernels(self) -> None:
        super().register_kernels()

        self.project_vector_field_kernel = KernelWrapper(
            system=self,
            cuda_kernel_name="project_vector_field",
            grid=(self.half_cuda_grid_size,),
            block=(self.cuda_block_size,),
        )
        if self.input["setup.linear"]:
            return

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

    def compute_nonlinear_terms(
        self, current_dt, current_time, current_step, fields, calculate_cfl
    ) -> None:
        self.nonlinear_operation(
            current_dt,
            current_time,
            current_step,
            fields,
            calculate_cfl=calculate_cfl,
        )

    def project_vector_field(self, fields, *, in_place: bool = False):
        """Project a canonical [z, x, y] Fourier vector, preserving its mean."""
        if not isinstance(fields, (np.ndarray, cp.ndarray)):
            raise TypeError("Projection requires a NumPy or CuPy array.")
        if fields.shape != (self.number_of_fields, *self.half_tuple):
            raise ValueError("Projection requires a full Fourier vector field.")
        if fields.dtype != self.complex:
            raise TypeError("Projection requires the system's complex dtype.")

        if not in_place:
            fields = fields.copy(order="C")
        if isinstance(fields, cp.ndarray):
            if not fields.flags.c_contiguous:
                raise ValueError(
                    "In-place GPU projection requires a contiguous array."
                )
            self.project_vector_field_kernel(fields)
        else:
            kz, kx, ky = self.get_broadcast_wavenumbers()
            k2 = kz * kz + kx * kx + ky * ky
            parallel = kz * fields[0] + kx * fields[1] + ky * fields[2]
            np.divide(parallel, k2, out=parallel, where=k2 != 0)
            for field, wavenumber in zip(fields, (kz, kx, ky)):
                field -= wavenumber * parallel
        return fields

    def setup_initial_conditions(self) -> None:
        super().setup_initial_conditions()
        self.project_vector_field(self.fields_initial, in_place=True)
        self.fields_initial[:, 0, 0, 0] = 0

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

    def prepare_forcing(self) -> None:
        super().prepare_forcing()
        if self.input["forcing.method"] == "ornstein_uhlenbeck":
            self.project_vector_field(self.forcing_fields, in_place=True)
            self.forcing_fields[:, 0, 0, 0] = 0

    def compute_linear_matrix_reference(self) -> np.ndarray:
        # On the transverse plane, P C(axis) P = (axis · k̂) C(k̂).
        wavevectors = np.stack(self.get_broadcast_wavenumbers(), axis=-1)
        k2 = np.sum(wavevectors**2, axis=-1)
        unit_k = np.zeros_like(wavevectors)
        np.divide(
            wavevectors,
            np.sqrt(k2)[..., None],
            out=unit_k,
            where=k2[..., None] != 0,
        )
        coriolis = self.coriolis_rate * (unit_k @ self.rotation_axis)
        cross_axis = unit_k * coriolis[..., None]
        cross_axis[0, 0, 0] = self.coriolis_rate * self.rotation_axis
        matrix = np.zeros(
            (self.number_of_fields, self.number_of_fields, *self.half_tuple),
            dtype=self.complex,
        )
        for column, basis in enumerate(np.eye(self.number_of_fields)):
            matrix[:, column] = np.moveaxis(np.cross(cross_axis, basis), -1, 0)
            matrix[column, column] += self.viscosity * k2
        return matrix
