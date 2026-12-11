from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np
from flucs.diagnostic import FlucsDiagnostic, FlucsDiagnosticVariable
from flucs.solvers.fourier.fourier_system_reductions import FourierReductions

if TYPE_CHECKING:
    from .rrhd_fourier import RRHDFourier


class InvariantsDiag(FlucsDiagnostic):
    """
    Measure selected invariants and their budgets.

    Set the invariants option to a list of energy, helicity, and enstrophy.
    Set save_components to save the energy in phi and upar and their exchange.
    """

    name = "invariants"
    system: RRHDFourier
    available_invariants: ClassVar[dict[str, tuple[str, str]]] = {
        "energy": ("W", "Energy"),
        "helicity": ("H", "Helicity"),
        "enstrophy": ("Z_perp", "Enstrophy"),
    }
    option_defaults: ClassVar[dict[str, object]] = {
        "invariants": ["energy"],
        "save_components": False,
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
        self.get_linear_rate = {}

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

            # Linear rotation is a source of perpendicular enstrophy.
            if invariant_name == "enstrophy":
                self.add_var(
                    FlucsDiagnosticVariable(
                        name=f"{rate}_linear",
                        shape=(),
                        dimensions={},
                        is_complex=False,
                    )
                )
                self.get_linear_rate[symbol] = reductions.get_reduction(
                    reduction_output="scalar",
                    functor="EnstrophyLinearRate_Functor",
                    input_args=fields_arg,
                    complex_output=False,
                )

        # Save the two energy components and their exchange on request.
        if self.save_components and "energy" in invariants:
            for name in (
                "Wphi",
                "Wupar",
                "dWphidt_exchange",
                "dWupardt_exchange",
            ):
                self.add_var(
                    FlucsDiagnosticVariable(
                        name=name, shape=(), dimensions={}, is_complex=False
                    )
                )

            # Add reductions
            self.get_Wphi = reductions.get_reduction(
                reduction_output="scalar",
                functor="Invariant_Functor<EnergyPhi>",
                input_args=fields_arg,
                complex_output=False,
            )
            self.get_Wupar = reductions.get_reduction(
                reduction_output="scalar",
                functor="Invariant_Functor<EnergyUpar>",
                input_args=fields_arg,
                complex_output=False,
            )
            self.get_energy_exchange = reductions.get_reduction(
                reduction_output="scalar",
                functor="EnergyExchange_Functor",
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
        fields_prev = self.system.get_fields(1)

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
                previous = self.get_invariant[symbol](fields_prev).get().item()
                time_derivative = (invariant - previous) / current_dt

            self.save_data(rate, time_derivative)

            # Nonlinear terms
            nonlinear = (
                self.get_nonlinear_rate[symbol](*explicit_args).get().item()
            )
            self.save_data(f"{rate}_nonlinear", nonlinear)

            # Forcing terms
            forcing = self.get_forcing_rate[symbol](*explicit_args).get().item()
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

            # Linear rotation
            linear = 0.0
            if symbol in self.get_linear_rate:
                linear = self.get_linear_rate[symbol](fields).get().item()
                self.save_data(f"{rate}_linear", linear)

            # Instantaneous budget error
            self.save_data(
                f"{rate}_error",
                time_derivative
                - nonlinear
                - forcing
                - viscous
                - hyperdissipation
                - linear,
            )

        # The linear transfer into phi is the transfer out of upar.
        if self.save_components and "W" in self.get_invariant:
            self.save_data("Wphi", self.get_Wphi(fields).get().item())
            self.save_data("Wupar", self.get_Wupar(fields).get().item())
            exchange = self.get_energy_exchange(fields).get().item()
            self.save_data("dWphidt_exchange", exchange)
            self.save_data("dWupardt_exchange", -exchange)


class InvariantsDiag1D(FlucsDiagnostic):
    """
    Measure 1D spectra of selected invariants and their forcing and sinks.
    """

    name = "invariants_1d"
    system: RRHDFourier
    option_defaults: ClassVar[dict[str, object]] = {
        "invariants": ["energy"],
        "spectra": ["kperp"],
    }

    def init_vars(self) -> None:
        reductions = FourierReductions(self.system)

        # Parse the selected invariants and spectra.
        available_invariants = InvariantsDiag.available_invariants
        invariants = tuple(dict.fromkeys(self.invariants))
        if set(invariants) - available_invariants.keys():
            raise ValueError(
                f"{self.name} only supports invariants "
                f"{tuple(available_invariants)}."
            )

        valid_spectra = ("kperp", "kz")
        spectra = tuple(dict.fromkeys(self.spectra))
        if set(spectra) - set(valid_spectra):
            raise ValueError(
                f"{self.name} only supports 1D spectra {valid_spectra}."
            )

        # Set up arguments for the reduction functors.
        fields_arg = "const FLUCS_COMPLEX (*)[HALFSIZE]"
        explicit_args = (
            f"{fields_arg},{fields_arg},FLUCS_FLOAT,double,long long"
        )
        hyper_args = f"{fields_arg},FLUCS_FLOAT,int"

        # Initialise dictionaries to hold the reductions.
        self.get_invariant = {}
        self.get_forcing_rate = {}
        self.get_viscous_rate = {}
        self.get_hyperdissipation_rate = {}
        self.get_linear_rate = {}

        # Iterate over spectra and invariants to add variables and reductions.
        for spectrum in spectra:
            dimensions = reductions.get_dimensions(spectrum)
            shape = tuple(dimensions)

            for invariant_name in invariants:
                symbol, invariant = available_invariants[invariant_name]
                key = (spectrum, symbol)

                # Define variable names for contributions to the budget, and
                # register them as diagnostic variables.
                rate = f"d{symbol}dt"

                for name in (
                    symbol,
                    f"{rate}_forcing",
                    f"{rate}_viscosity",
                    f"{rate}_hyperdissipation",
                ):
                    self.add_var(
                        FlucsDiagnosticVariable(
                            name=f"{spectrum}_spectra/{name}",
                            shape=shape,
                            dimensions=dimensions,
                            is_complex=False,
                        )
                    )

                # Add reductions for each spectra
                self.get_invariant[key] = reductions.get_reduction(
                    reduction_output=spectrum,
                    functor=f"Invariant_Functor<{invariant}>",
                    input_args=fields_arg,
                    complex_output=False,
                )
                self.get_forcing_rate[key] = reductions.get_reduction(
                    reduction_output=spectrum,
                    functor=f"ExplicitRate_Functor<{invariant},false>",
                    input_args=explicit_args,
                    complex_output=False,
                )
                self.get_viscous_rate[key] = reductions.get_reduction(
                    reduction_output=spectrum,
                    functor=f"Viscosity_Functor<{invariant}>",
                    input_args=fields_arg,
                    complex_output=False,
                )
                self.get_hyperdissipation_rate[key] = reductions.get_reduction(
                    reduction_output=spectrum,
                    functor=f"HyperdissipationRate_Functor<{invariant}>",
                    input_args=hyper_args,
                    complex_output=False,
                )

                # Linear rotation is a source of perpendicular enstrophy.
                if invariant_name == "enstrophy":
                    self.add_var(
                        FlucsDiagnosticVariable(
                            name=f"{spectrum}_spectra/{rate}_linear",
                            shape=shape,
                            dimensions=dimensions,
                            is_complex=False,
                        )
                    )
                    self.get_linear_rate[key] = reductions.get_reduction(
                        reduction_output=spectrum,
                        functor="EnstrophyLinearRate_Functor",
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

        # Iterate over spectra and invariants to save.
        for key in self.get_invariant:
            spectrum, symbol = key
            group = f"{spectrum}_spectra"
            rate = f"d{symbol}dt"

            # Invariant spectrum
            invariant = self.get_invariant[key](fields).get()
            self.save_data(f"{group}/{symbol}", invariant)

            # Forcing
            forcing = self.get_forcing_rate[key](
                fields,
                self.system.dft_bits,
                current_dt,
                current_time,
                current_step,
            ).get()
            self.save_data(f"{group}/{rate}_forcing", forcing)

            # Viscosity
            viscous = self.get_viscous_rate[key](fields).get()
            self.save_data(f"{group}/{rate}_viscosity", viscous)

            # Total hyperdissipation
            hyperdissipation = np.zeros_like(invariant)
            for index, _ in enumerate(self.system.hyperdissipation_components):
                hyperdissipation += self.get_hyperdissipation_rate[key](
                    fields, adaptive_rate, self.system.int(index)
                ).get()
            self.save_data(f"{group}/{rate}_hyperdissipation", hyperdissipation)

            # Linear rotation
            if key in self.get_linear_rate:
                linear = self.get_linear_rate[key](fields).get()
                self.save_data(f"{group}/{rate}_linear", linear)


class InvariantsFluxesDiag(FlucsDiagnostic):
    """
    Measure cumulative 1D budgets for selected invariants.
    """

    name = "fluxes"
    system: RRHDFourier
    option_defaults: ClassVar[dict[str, object]] = {
        "invariants": ["energy"],
        "fluxes": ["kperp"],
    }

    def init_vars(self) -> None:
        reductions = FourierReductions(self.system)

        # Parse the selected invariants and fluxes.
        available_invariants = InvariantsDiag.available_invariants
        invariants = tuple(dict.fromkeys(self.invariants))
        if set(invariants) - available_invariants.keys():
            raise ValueError(
                f"{self.name} only supports invariants "
                f"{tuple(available_invariants)}."
            )

        valid_fluxes = ("kperp", "kz")
        fluxes = tuple(dict.fromkeys(self.fluxes))
        if set(fluxes) - set(valid_fluxes):
            raise ValueError(
                f"{self.name} only supports 1D fluxes {valid_fluxes}."
            )

        # Set up arguments for the reduction functors.
        fields_arg = "const FLUCS_COMPLEX (*)[HALFSIZE]"
        explicit_args = (
            f"{fields_arg},{fields_arg},FLUCS_FLOAT,double,long long"
        )
        hyper_args = f"{fields_arg},FLUCS_FLOAT,int"

        # Initialise dictionaries to hold the reductions.
        self.get_invariant = {}
        self.get_nonlinear_rate = {}
        self.get_forcing_rate = {}
        self.get_viscous_rate = {}
        self.get_hyperdissipation_rate = {}
        self.get_linear_rate = {}

        # Iterate over fluxes and invariants to add variables and reductions.
        for flux in fluxes:
            reduction_output = f"{flux}_cumulative"
            dimensions = reductions.get_dimensions(reduction_output)
            shape = tuple(dimensions)

            for invariant_name in invariants:
                symbol, invariant = available_invariants[invariant_name]
                key = (flux, symbol)

                # Define variable names for contributions to the budget, and
                # register them as diagnostic variables.
                rate = f"d{symbol}dt"

                for name in (
                    rate,
                    f"{rate}_nonlinear",
                    f"{rate}_forcing",
                    f"{rate}_viscosity",
                    f"{rate}_hyperdissipation",
                    f"{rate}_error",
                ):
                    self.add_var(
                        FlucsDiagnosticVariable(
                            name=f"{flux}_fluxes/{name}",
                            shape=shape,
                            dimensions=dimensions,
                            is_complex=False,
                        )
                    )

                # Add reductions for each flux
                self.get_invariant[key] = reductions.get_reduction(
                    reduction_output=reduction_output,
                    functor=f"Invariant_Functor<{invariant}>",
                    input_args=fields_arg,
                    complex_output=False,
                )
                self.get_nonlinear_rate[key] = reductions.get_reduction(
                    reduction_output=reduction_output,
                    functor=f"ExplicitRate_Functor<{invariant},true>",
                    input_args=explicit_args,
                    complex_output=False,
                )
                self.get_forcing_rate[key] = reductions.get_reduction(
                    reduction_output=reduction_output,
                    functor=f"ExplicitRate_Functor<{invariant},false>",
                    input_args=explicit_args,
                    complex_output=False,
                )
                self.get_viscous_rate[key] = reductions.get_reduction(
                    reduction_output=reduction_output,
                    functor=f"Viscosity_Functor<{invariant}>",
                    input_args=fields_arg,
                    complex_output=False,
                )
                self.get_hyperdissipation_rate[key] = reductions.get_reduction(
                    reduction_output=reduction_output,
                    functor=f"HyperdissipationRate_Functor<{invariant}>",
                    input_args=hyper_args,
                    complex_output=False,
                )

                # Linear rotation is a source of perpendicular enstrophy.
                if invariant_name == "enstrophy":
                    self.add_var(
                        FlucsDiagnosticVariable(
                            name=f"{flux}_fluxes/{rate}_linear",
                            shape=shape,
                            dimensions=dimensions,
                            is_complex=False,
                        )
                    )
                    self.get_linear_rate[key] = reductions.get_reduction(
                        reduction_output=reduction_output,
                        functor="EnstrophyLinearRate_Functor",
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
        fields_prev = self.system.get_fields(1)

        # Calculate nonlinear terms for the current fields.
        if self.get_nonlinear_rate and not self.system.input["setup.linear"]:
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

        # Iterate over fluxes and invariants to save.
        for key in self.get_invariant:
            flux, symbol = key
            group = f"{flux}_fluxes"
            rate = f"d{symbol}dt"

            # Time derivative of the cumulative invariant
            invariant = self.get_invariant[key](fields).get()
            time_derivative = np.full_like(invariant, np.nan)
            if current_step > 0 and current_dt > 0:
                previous = self.get_invariant[key](fields_prev).get()
                time_derivative = (invariant - previous) / current_dt
            self.save_data(f"{group}/{rate}", time_derivative)

            # Nonlinear terms
            nonlinear = self.get_nonlinear_rate[key](*explicit_args).get()
            self.save_data(f"{group}/{rate}_nonlinear", nonlinear)

            # Forcing
            forcing = self.get_forcing_rate[key](*explicit_args).get()
            self.save_data(f"{group}/{rate}_forcing", forcing)

            # Viscosity
            viscous = self.get_viscous_rate[key](fields).get()
            self.save_data(f"{group}/{rate}_viscosity", viscous)

            # Total hyperdissipation
            hyperdissipation = np.zeros_like(invariant)
            for index, _ in enumerate(self.system.hyperdissipation_components):
                hyperdissipation += self.get_hyperdissipation_rate[key](
                    fields, adaptive_rate, self.system.int(index)
                ).get()
            self.save_data(f"{group}/{rate}_hyperdissipation", hyperdissipation)

            # Linear rotation
            linear = 0.0
            if key in self.get_linear_rate:
                linear = self.get_linear_rate[key](fields).get()
                self.save_data(f"{group}/{rate}_linear", linear)

            # Instantaneous budget error
            self.save_data(
                f"{group}/{rate}_error",
                time_derivative
                - nonlinear
                - forcing
                - viscous
                - hyperdissipation
                - linear,
            )
