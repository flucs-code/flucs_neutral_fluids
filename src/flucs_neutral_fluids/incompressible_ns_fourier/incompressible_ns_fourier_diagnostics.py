from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np
from flucs.diagnostic import FlucsDiagnostic, FlucsDiagnosticVariable
from flucs.solvers.fourier.fourier_system_reductions import FourierReductions

if TYPE_CHECKING:
    from .incompressible_ns_fourier import IncompressibleNSFourier


class InvariantsDiag(FlucsDiagnostic):
    """
    Measure selected invariants and their budgets, and check incompressibility.

    Set the invariants option to a list of energy, helicity, and enstrophy.
    An empty list saves only the projection diagnostics.
    """

    name = "invariants"
    system: IncompressibleNSFourier
    available_invariants: ClassVar[dict[str, tuple[str, str]]] = {
        "energy": ("W", "Energy"),
        "helicity": ("H", "Helicity"),
        "enstrophy": ("Z", "Enstrophy"),
    }
    option_defaults: ClassVar[dict[str, object]] = {
        "invariants": "energy",
    }

    def init_vars(self) -> None:
        reductions = FourierReductions(self.system)

        # Parse the requested invariants
        invariants = tuple(dict.fromkeys(self.invariants))
        invalid_invariants = set(invariants) - self.available_invariants.keys()
        if invalid_invariants:
            raise ValueError(
                f"{self.name} only supports invariants "
                f"{tuple(self.available_invariants)}."
            )

        # Set up arguments for the reduction functors
        fields_arg = "const FLUCS_COMPLEX (*)[HALFSIZE]"
        explicit_args = (
            f"{fields_arg},{fields_arg},FLUCS_FLOAT,double,long long"
        )
        hyper_args = f"{fields_arg},FLUCS_FLOAT,int"

        # Initialise dictionaries to hold reduction functions for each invariant
        self.get_invariant = {}
        self.get_nonlinear_rate = {}
        self.get_forcing_rate = {}
        self.get_viscous_rate = {}
        self.get_hyperdissipation_rate = {}

        # Iterate over the selected invariants
        for invariant_name in invariants:
            symbol, invariant = self.available_invariants[invariant_name]

            # Define variable names for contributions to the budget
            rate = f"d{symbol}dt"
            names = [
                symbol,
                rate,
                f"{rate}_nonlinear",
                f"{rate}_forcing",
                f"{rate}_viscosity",
                f"{rate}_error",
            ]
            names.extend(
                f"{rate}_hyperdissipation_{component}"
                for component in self.system.hyperdissipation_components
            )

            # Add diagnostic variables for each name
            for name in names:
                self.add_var(
                    FlucsDiagnosticVariable(
                        name=name, shape=(), dimensions={}, is_complex=False
                    )
                )

            # Add reductions for each invariant
            self.get_invariant[symbol] = reductions.get_reduction(
                reduction_output="scalar",
                functor=f"Invariant_Functor<{invariant}>",
                input_args=fields_arg,
                complex_output=False,
            )
            self.get_viscous_rate[symbol] = reductions.get_reduction(
                reduction_output="scalar",
                functor=f"Viscosity_Functor<{invariant}>",
                input_args=fields_arg,
                complex_output=False,
            )
            self.get_nonlinear_rate[symbol] = reductions.get_reduction(
                reduction_output="scalar",
                functor=f"ExplicitRate_Functor<{invariant},true>",
                input_args=explicit_args,
                complex_output=False,
            )
            self.get_forcing_rate[symbol] = reductions.get_reduction(
                reduction_output="scalar",
                functor=f"ExplicitRate_Functor<{invariant},false>",
                input_args=explicit_args,
                complex_output=False,
            )
            self.get_hyperdissipation_rate[symbol] = reductions.get_reduction(
                reduction_output="scalar",
                functor=f"HyperdissipationRate_Functor<{invariant}>",
                input_args=hyper_args,
                complex_output=False,
            )

        # Add diagnostics to check that projection is working properly etc.
        for name in (
            "divergence_rms",
            "divergence_normalized",
            "mean_uz",
            "mean_ux",
            "mean_uy",
        ):
            self.add_var(
                FlucsDiagnosticVariable(
                    name=name, shape=(), dimensions={}, is_complex=False
                )
            )

        # Add reductions
        self.get_divergence_squared = reductions.get_reduction(
            reduction_output="scalar",
            functor="GradientNorm_Functor<true>",
            input_args=fields_arg,
            complex_output=False,
        )
        self.get_gradient_squared = reductions.get_reduction(
            reduction_output="scalar",
            functor="GradientNorm_Functor<false>",
            input_args=fields_arg,
            complex_output=False,
        )

    def ready(self) -> None:
        pass

    def execute(self) -> None:
        # Useful aliases
        current_dt = self.system.float(self.system.current_dt)
        current_time = self.system.time_float(self.system.current_time)
        current_step = self.system.int(self.system.current_step)
        adaptive_rate = self.system.float(self.system.adaptive_rate)

        fields = self.system.get_fields()

        # Recompute on the completed fields and share across budgets.
        if self.get_invariant and not self.system.input["setup.linear"]:
            self.system.compute_nonlinear_terms(
                current_dt, current_time, current_step, fields, False
            )
        explicit_args = (
            fields,
            self.system.dft_bits,
            current_dt,
            current_time,
            current_step,
        )

        # Iterate over invariants and compute diagnostics
        for symbol in self.get_invariant:

            # Invariant
            invariant = self.get_invariant[symbol](fields).get().item()
            self.save_data(symbol, invariant)

            # Time derivative
            rate = f"d{symbol}dt"
            time_derivative = np.nan

            if current_step > 0 and current_dt > 0:
                previous = self.get_invariant[symbol](self.system.get_fields(1)).get().item()
                time_derivative = (invariant - previous) / current_dt

            self.save_data(rate, time_derivative)

            # Nonlinear terms
            nonlinear = (
                self.get_nonlinear_rate[symbol](*explicit_args).get().item()
            )
            self.save_data(f"{rate}_nonlinear", nonlinear)

            # Forcing terms
            forcing = (
                self.get_forcing_rate[symbol](*explicit_args).get().item()
            )
            self.save_data(f"{rate}_forcing", forcing)

            # Viscous terms
            viscous = self.get_viscous_rate[symbol](fields).get().item()
            self.save_data(f"{rate}_viscosity", viscous)

            # Hyperdissipation terms
            hyperdissipation = 0.0
            for index, component in enumerate(
                self.system.hyperdissipation_components
            ):
                hyper_rate = (
                    self.get_hyperdissipation_rate[symbol](
                        fields, adaptive_rate, self.system.int(index)
                    )
                    .get()
                    .item()
                )
                self.save_data(
                    f"{rate}_hyperdissipation_{component}", hyper_rate
                )
                hyperdissipation += hyper_rate

            # Instantaneous budget error
            self.save_data(
                f"{rate}_error",
                time_derivative - nonlinear - forcing - viscous - hyperdissipation,
            )

        # Projection diagnostics
        divergence = np.sqrt(self.get_divergence_squared(fields).get().item())
        gradient = np.sqrt(self.get_gradient_squared(fields).get().item())
        
        self.save_data("divergence_rms", divergence)
        self.save_data(
            "divergence_normalized", divergence / gradient if gradient else 0.0
        )
        for axis, mean in zip("zxy", fields[:, 0, 0, 0].get().real):
            self.save_data(f"mean_u{axis}", mean)
