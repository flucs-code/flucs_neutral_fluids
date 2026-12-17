"""
Regression tests for reduced rotating hydrodynamics.
"""

import pathlib as pl
import shutil

import numpy as np
import numpy.testing as npt
import pytest
from flucs.postprocessing import FlucsPostProcessing
from flucs.testing import create_test_system
from flucs.utilities.log_handler import FlucsLogHandler
from netCDF4 import Dataset

################################################################################
# Helpers
################################################################################


def check_fields(fields, expected_velocity, rtol):
    """
    Compare a Fourier field with a real-space analytical velocity.
    """

    # Compute expected Fourier coefficients from the real-space velocity.
    expected_fields = np.fft.rfftn(
        expected_velocity, axes=(1, 2, 3), norm="forward"
    )
    assert fields.shape == expected_fields.shape

    # Compute the relative error of the Fourier coefficients.
    relative_error = np.linalg.norm(fields - expected_fields) / np.linalg.norm(
        expected_fields
    )

    # Check that it is below tolerance.
    assert relative_error < rtol, f"Relative field error: {relative_error:.3e}"
    npt.assert_array_equal(fields[:, 0, 0, 0], 0)  # Check the zero mode


################################################################################
# Tests
################################################################################


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ("single", "double"))
@pytest.mark.parametrize(
    ("helicity_sign", "mode"), ((1, (1, 2, -1)), (-1, (1, 2, 0)))
)
def test_inertial_wave(tmp_path, precision, helicity_sign, mode, tolerance):
    """
    Check the wave frequency, polarisation, and perpendicular viscous decay.
    """

    # Get input path
    input_path = pl.Path(__file__).parent / "analytic_flows" / "input.toml"

    # Set tolerances
    rtol = 100 * tolerance
    atol = 100 * tolerance

    # Use an elongated box and check both the ky=0 and ky>0 storage paths.
    length_z = 8 * np.pi

    rossby_number = 0.4
    override = {
        "setup.precision": precision,
        "dimensions.Lz": length_z,
        "parameters.rossby_number": rossby_number,
        "init.method": "inertial_wave",
        "init.wavevector": list(mode),
        "init.helicity_sign": helicity_sign,
    }

    with create_test_system(input_path, tmp_path, override=override) as (
        flucs_input,
        solver,
        system,
    ):
        # Run the solver
        solver.run()

        # Check that the final time is correct.
        time = float(system.current_time)
        assert time == flucs_input["time.tfinal"]

        # Compute the wave independently on the real-space grid.
        z, x, y = np.meshgrid(
            *(2 * np.pi * np.arange(size) / size for size in system.full_tuple),
            indexing="ij",
        )

        # Wavenumbers
        kz = mode[0] * 2 * np.pi / length_z
        kperp_squared = mode[1] ** 2 + mode[2] ** 2
        kperp = np.sqrt(kperp_squared)

        # Define decay rate
        phase = mode[0] * z + mode[1] * x + mode[2] * y
        frequency = -helicity_sign * kz / (rossby_number * kperp)
        decay_rate = kperp_squared / flucs_input["parameters.reynolds_number"]

        # Calculate expected decay of the fields and compare
        amplitude = flucs_input["init.amplitude"]
        phi = (
            amplitude
            * np.exp(-decay_rate * time)
            * np.cos(phase - frequency * time)
        )
        upar = -helicity_sign * kperp * phi
        check_fields(system.get_fields().get(), np.stack((phi, upar)), rtol)

    # All three quadratic quantities decay at twice the field decay rate.
    energy = 0.5 * kperp_squared * amplitude**2
    helicity = 2 * helicity_sign * kperp * energy
    enstrophy = 0.5 * kperp_squared * energy

    with Dataset(tmp_path / "output.0d.nc") as output:
        # Define decay rate
        invariants = output["0/invariants"]
        decay = np.exp(-2 * decay_rate * output["0/time"][:])

        # Check expected decay
        for name, initial_value in (
            ("W", energy),
            ("H", helicity),
            ("Z_perp", enstrophy),
        ):
            npt.assert_allclose(
                invariants[name][:], initial_value * decay, rtol=rtol, atol=atol
            )

        # Check that the exchange terms are equal and opposite.
        npt.assert_array_equal(
            invariants["dWphidt_exchange"][:],
            -invariants["dWupardt_exchange"][:],
        )


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ("single", "double"))
@pytest.mark.parametrize(
    ("rossby_number", "number_of_fields"), ((np.inf, 1), (0.4, 2))
)
def test_taylor_green(
    tmp_path, precision, rossby_number, number_of_fields, tolerance
):
    """
    Check that the kz=0 vortex decays independently of rotation.
    """

    # Get input path
    input_path = pl.Path(__file__).parent / "analytic_flows" / "input.toml"

    # Set input parameters
    override = {
        "setup.precision": precision,
        "dimensions.nz": 1,
        "parameters.rossby_number": rossby_number,
        "init.method": "taylor_green_2d",
    }
    with create_test_system(input_path, tmp_path, override=override) as (
        flucs_input,
        solver,
        system,
    ):
        # Run the solver
        solver.run()

        # Check that the final time is correct.
        time = float(system.current_time)
        assert time == flucs_input["time.tfinal"]

        # Check that the code is using the correct number of fields
        assert system.number_of_fields == number_of_fields
        assert system.number_of_dft_derivatives == number_of_fields + 1
        assert system.number_of_dft_bits == 2 * number_of_fields

        # Realspace grids
        x = 2 * np.pi * np.arange(system.nx)[None, :, None] / system.nx
        y = 2 * np.pi * np.arange(system.ny)[None, None, :] / system.ny

        # Define decaying solution
        decay_rate = 2 / flucs_input["parameters.reynolds_number"]
        expected = np.zeros((number_of_fields, *system.full_tuple))
        expected[0] = (
            flucs_input["init.amplitude"]
            * np.exp(-decay_rate * time)
            * np.sin(x)
            * np.sin(y)
        )

        # Check against expected solution
        check_fields(system.get_fields().get(), expected, 100 * tolerance)

    with Dataset(tmp_path / "output.0d.nc") as output:
        invariants = output["0/invariants"]

        # Check that the only contribution to the energy is from phi
        npt.assert_array_equal(invariants["Wphi"][:], invariants["W"][:])

        # Check that upar is not excited and that the exchange terms are zero.
        for name in ("Wupar", "dWphidt_exchange", "dWupardt_exchange"):
            npt.assert_array_equal(invariants[name][:], 0)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ("single", "double"))
def test_passive_advection(tmp_path, precision, tolerance, monkeypatch):
    """
    Check upar advection by a stationary horizontal shear with rotation off.
    """

    # Get input path
    input_path = pl.Path(__file__).parent / "analytic_flows" / "input.toml"

    # Set input parameters
    override = {
        "setup.precision": precision,
        "parameters.reynolds_number": np.inf,
        "time.dt_max": 0.0009765625,
        "time.tfinal": 0.125,
    }

    # Create the test system
    with create_test_system(input_path, tmp_path, override=override) as (
        flucs_input,
        solver,
        system,
    ):
        # Realspace grids
        z, x, y = np.meshgrid(
            *(2 * np.pi * np.arange(size) / size for size in system.full_tuple),
            indexing="ij",
        )

        # Set the initial conditions
        amplitude = flucs_input["init.amplitude"]
        phi = amplitude * np.cos(x)

        def set_initial_conditions():
            initial = np.stack((phi, np.sin(y + z)))
            system.fields_initial = np.fft.rfftn(
                initial, axes=(1, 2, 3), norm="forward"
            ).astype(system.complex)

        monkeypatch.setattr(
            system, "_set_initial_conditions", set_initial_conditions
        )

        # Run the solver
        solver.run()

        # Check that the final time is correct.
        time = float(system.current_time)
        assert time == flucs_input["time.tfinal"]

        # Check that the passively advected field is correct.
        upar = np.sin(y + z + time * amplitude * np.sin(x))
        check_fields(
            system.get_fields().get(), np.stack((phi, upar)), 100 * tolerance
        )


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ("single", "double"))
@pytest.mark.parametrize(
    ("case_name", "field_names"),
    (
        ("benavides_turbulence", ("phi",)),
        ("rotating_helical_turbulence", ("phi", "upar")),
    ),
)
def test_turbulence_regression(
    tmp_path, precision, tolerance, case_name, field_names
):
    """
    Reproduce short restarts of planar and rotating RRHD turbulence.

    The planar case uses the physical parameters from Fig. 1 of
    https://arxiv.org/abs/2605.03049 at 1024**2 instead of 512**2.
    """

    # Get input path
    reference_dir = pl.Path(__file__).parent / case_name / precision

    # Set numerical tolerances
    rtol = 100 * tolerance
    atol = 100 * tolerance

    # Copy the developed restart and run the reference input.
    initial_restart = tmp_path / "restart.initial.nc"
    shutil.copy2(reference_dir / initial_restart.name, initial_restart)

    # Run the solver
    with (
        (tmp_path / "output.log").open("x", encoding="utf-8") as log_file,
        FlucsLogHandler(log_file, keep_stdout=True),
        create_test_system(reference_dir / "input.toml", tmp_path) as (
            _,
            solver,
            _,
        ),
    ):
        solver.run()

    with (
        Dataset(tmp_path / "restart.nc") as actual,
        Dataset(reference_dir / "restart.final.nc") as expected,
    ):
        # Check the simulation ended as expected
        for name in ("current_time", "current_dt"):
            npt.assert_array_equal(actual[name][...], expected[name][...])

        # Check each field component.
        for index, field_name in enumerate(field_names):
            actual_field = np.array(
                np.ma.filled(actual["fields_real"][index], np.nan),
                dtype=np.complex128,
            )
            actual_field += 1j * np.ma.filled(
                actual["fields_imag"][index], np.nan
            )
            expected_field = np.array(
                np.ma.filled(expected["fields_real"][index], np.nan),
                dtype=np.complex128,
            )
            expected_field += 1j * np.ma.filled(
                expected["fields_imag"][index], np.nan
            )
            assert actual_field.shape == expected_field.shape

            # Check relative error.
            relative_error = np.linalg.norm(
                actual_field - expected_field
            ) / np.linalg.norm(expected_field)
            assert relative_error < rtol, (
                f"{field_name}: relative field error {relative_error:.3e}"
            )

    # Finite differences amplify invariant roundoff by 1/dt.
    with Dataset(reference_dir / "output.0d.nc") as reference:
        invariants = reference["0/invariants"]
        derivative_scales = {
            rate: np.max(np.abs(invariants[invariant][:]))
            for rate, invariant in (
                ("dWdt", "W"),
                ("dHdt", "H"),
                ("dZ_perpdt", "Z_perp"),
            )
            if invariant in invariants.variables
        }

    # Compare diagnostics at matching times, including the radial coordinates.
    for filename in ("output.0d.nc", "output.1d.nc", "output.fluxes.nc"):
        # Get output variables
        variables = FlucsPostProcessing.get_netcdf_variables(
            reference_dir / filename, ignore=("time", "dt", "input_file")
        )
        with (
            Dataset(tmp_path / filename) as actual,
            Dataset(reference_dir / filename) as expected,
        ):
            # Only a single output group is expected
            actual_output = actual.groups["0"]
            expected_output = expected.groups["0"]

            # Check that both the time and timestep arrays match exactly.
            for name in ("time", "dt"):
                npt.assert_array_equal(
                    actual_output[name][:], expected_output[name][:]
                )

            dt = np.min(expected_output["dt"][:])
            for path in variables:
                variable = expected_output[path]
                expected_values = np.ma.filled(variable[:], np.nan)
                actual_values = np.ma.filled(actual_output[path][:], np.nan)
                if variable.dimensions == (variable.name,):
                    npt.assert_array_equal(
                        actual_values, expected_values, err_msg=path
                    )
                    continue

                # Check the diagnostic values against the expected values.
                diagnostic_atol = atol
                rate = variable.name.removesuffix("_error")

                if rate in derivative_scales:
                    # The initial sample has no finite-difference estimate.
                    assert np.all(np.isnan(actual_values[0])), path
                    assert np.all(np.isnan(expected_values[0])), path

                    # Need to scale finite-difference diagnostics by timestep
                    actual_values = actual_values[1:]
                    expected_values = expected_values[1:]
                    diagnostic_atol *= derivative_scales[rate] / dt

                # Cumulative enstrophy transfer can cancel at the scale of
                # the peak flux. Allow a few rounding units at that scale.
                if path.endswith("/dZ_perpdt_nonlinear"):
                    peak_flux = np.max(np.abs(expected_values))
                    diagnostic_atol += 4 * tolerance * peak_flux

                npt.assert_allclose(
                    actual_values,
                    expected_values,
                    rtol=rtol,
                    atol=diagnostic_atol,
                    equal_nan=False,
                    err_msg=path,
                )

    # Match the time, step count and timestep in the text output.
    actual_time = np.loadtxt(tmp_path / "output.time.txt", skiprows=1)
    expected_time = np.loadtxt(reference_dir / "output.time.txt", skiprows=1)
    npt.assert_array_equal(actual_time[:, :3], expected_time[:, :3])
