"""Scalar invariant budgets and velocity constraints."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np
from flucs.diagnostic import FlucsDiagnostic, FlucsDiagnosticVariable
from flucs.solvers.fourier.fourier_system_reductions import FourierReductions

if TYPE_CHECKING:
    from .incompressible_ns_fourier import IncompressibleNSFourier


class ScalarBudgetsDiag(FlucsDiagnostic):
    """Measure energy, helicity, enstrophy, and their signed budget terms."""

    name = "scalar_budgets"
    system: IncompressibleNSFourier
    invariants: ClassVar[dict[str, str]] = {
        "W": "Energy",
        "H": "Helicity",
        "Z": "Enstrophy",
    }

    def init_vars(self) -> None:
        reductions = FourierReductions(self.system)
        fields_arg = "const FLUCS_COMPLEX (*)[HALFSIZE]"
        explicit_args = (
            f"{fields_arg},{fields_arg},FLUCS_FLOAT,double,long long"
        )
        hyper_args = f"{fields_arg},FLUCS_FLOAT,int"

        def scalar_reduction(functor, input_args=fields_arg):
            return reductions.get_reduction(
                reduction_output="scalar",
                functor=functor,
                input_args=input_args,
                complex_output=False,
            )

        self.get_invariant = {}
        self.get_nonlinear_rate = {}
        self.get_forcing_rate = {}
        self.get_viscous_rate = {}
        self.get_hyperdissipation_rate = {}
        for symbol, invariant in self.invariants.items():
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
            for name in names:
                self.add_var(
                    FlucsDiagnosticVariable(
                        name=name, shape=(), dimensions={}, is_complex=False
                    )
                )

            self.get_invariant[symbol] = scalar_reduction(
                f"Invariant_Functor<{invariant}>"
            )
            self.get_viscous_rate[symbol] = scalar_reduction(
                f"Viscosity_Functor<{invariant}>"
            )
            if not self.system.input["setup.linear"]:
                self.get_nonlinear_rate[symbol] = scalar_reduction(
                    f"ExplicitRate_Functor<{invariant},true>", explicit_args
                )
            if self.system.input["forcing.method"]:
                self.get_forcing_rate[symbol] = scalar_reduction(
                    f"ExplicitRate_Functor<{invariant},false>", explicit_args
                )
            if self.system.hyperdissipation_components:
                self.get_hyperdissipation_rate[symbol] = scalar_reduction(
                    f"HyperdissipationRate_Functor<{invariant}>", hyper_args
                )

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
        self.get_divergence_squared = scalar_reduction(
            "GradientNorm_Functor<true>"
        )
        self.get_gradient_squared = scalar_reduction(
            "GradientNorm_Functor<false>"
        )

    def ready(self) -> None:
        pass

    def execute(self) -> None:
        system = self.system
        fields = system.get_fields()
        dt = system.float(system.current_dt)
        time = system.time_float(system.current_time)
        step = system.int(system.current_step)
        adaptive_rate = system.float(system.adaptive_rate)

        # Recompute on the completed fields and share across budgets.
        if self.get_nonlinear_rate:
            system.compute_nonlinear_terms(dt, time, step, fields, False)
        explicit_args = (fields, system.dft_bits, dt, time, step)

        for symbol in self.invariants:
            rate = f"d{symbol}dt"
            get_value = self.get_invariant[symbol]
            value = get_value(fields).get().item()
            derivative = np.nan
            if step > 0 and dt > 0:
                previous = get_value(system.get_fields(1)).get().item()
                derivative = (value - previous) / dt

            nonlinear = forcing = 0.0
            if symbol in self.get_nonlinear_rate:
                nonlinear = (
                    self.get_nonlinear_rate[symbol](*explicit_args).get().item()
                )
            if symbol in self.get_forcing_rate:
                forcing = (
                    self.get_forcing_rate[symbol](*explicit_args).get().item()
                )
            viscous = self.get_viscous_rate[symbol](fields).get().item()

            self.save_data(symbol, value)
            self.save_data(rate, derivative)
            self.save_data(f"{rate}_nonlinear", nonlinear)
            self.save_data(f"{rate}_forcing", forcing)
            self.save_data(f"{rate}_viscosity", viscous)

            hyperdissipation = 0.0
            for index, component in enumerate(
                system.hyperdissipation_components
            ):
                signed_rate = (
                    self.get_hyperdissipation_rate[symbol](
                        fields, adaptive_rate, system.int(index)
                    )
                    .get()
                    .item()
                )
                self.save_data(
                    f"{rate}_hyperdissipation_{component}", signed_rate
                )
                hyperdissipation += signed_rate

            self.save_data(
                f"{rate}_error",
                derivative - nonlinear - forcing - viscous - hyperdissipation,
            )

        divergence = np.sqrt(self.get_divergence_squared(fields).get().item())
        gradient = np.sqrt(self.get_gradient_squared(fields).get().item())
        self.save_data("divergence_rms", divergence)
        self.save_data(
            "divergence_normalized", divergence / gradient if gradient else 0.0
        )
        for axis, mean in zip("zxy", fields[:, 0, 0, 0].get().real):
            self.save_data(f"mean_u{axis}", mean)
