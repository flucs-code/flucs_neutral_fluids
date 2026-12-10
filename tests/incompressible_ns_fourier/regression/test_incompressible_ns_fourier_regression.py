"""
Regression tests of incompressible Navier-Stokes initial states and evolution.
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


def check_invariants(io_path, time, initial_invariants, decay_rate, rtol, atol):
    """
    Compare the initial invariants and their expected quadratic decay.
    """

    with Dataset(io_path / "output.0d.nc") as output:
        # Only a single output group is expected
        group = output.groups["0"]
        saved_time = np.ma.filled(group["time"][:], np.nan)
        npt.assert_array_equal(saved_time[[0, -1]], [0, time])

        # Loop over computed invariants and check their decay
        invariants = group.groups["invariants"]
        for name, initial_value in initial_invariants.items():
            # Exponential decay of quadratic invariants
            final_value = initial_value * np.exp(-2 * decay_rate * time)
            values = np.ma.filled(invariants[name][[0, -1]], np.nan)

            # Check that the final values are those expected.
            npt.assert_allclose(
                values,
                [initial_value, final_value],
                rtol=rtol,
                atol=atol,
                equal_nan=False,
                err_msg=name,
            )


################################################################################
# Tests
################################################################################


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ("single", "double"))
def test_inertial_wave(tmp_path, precision, tolerance):
    """
    Check the phase, helicity, and viscous decay of a rotating Fourier mode.
    """

    # Get input path
    input_path = pl.Path(__file__).parent / "analytic_flows" / "input.toml"

    # Set numerical tolerances
    rtol = 100 * tolerance
    atol = 100 * tolerance

    # Define parameters for the inertial wave test
    lengths = (4 * np.pi, 2 * np.pi, 3 * np.pi)
    mode = (1, 2, -1)
    rotation_axis = np.array([1.0, 2.0, 3.0])  # off axis rotation
    rossby_number = 0.4

    override = {
        "setup.precision": precision,
        "dimensions.Lz": lengths[0],
        "dimensions.Lx": lengths[1],
        "dimensions.Ly": lengths[2],
        "parameters.rossby_number": rossby_number,
        "parameters.rotation_axis": rotation_axis.tolist(),
        "init.method": "inertial_wave",
        "init.wavevector": list(mode),
    }

    with create_test_system(input_path, tmp_path, override=override) as (
        flucs_input,
        solver,
        system,
    ):
        # Run the solver
        solver.run()

        # Check that we actually reached the final time
        time = float(system.current_time)
        assert time == flucs_input["time.tfinal"]

        # Wave phase on the real-space grid, in [z, x, y] order.
        z, x, y = np.meshgrid(
            *(2 * np.pi * np.arange(size) / size for size in system.full_tuple),
            indexing="ij",
        )
        phase = z + 2 * x - y

        # Project onto the basis vectors in the direction perpendicular to k
        wavevector = 2 * np.pi * np.asarray(mode) / lengths
        kmod = np.linalg.norm(wavevector)

        basis_e1 = np.array([0.0, 1.0, 3.0]) / np.sqrt(10.0)
        basis_e2 = np.cross(wavevector / kmod, basis_e1)
        basis_e1 = basis_e1[:, None, None, None]
        basis_e2 = basis_e2[:, None, None, None]

        # Frequency of pertrubation
        frequency = np.dot(rotation_axis, wavevector) / (
            rossby_number * np.linalg.norm(rotation_axis) * kmod
        )

        # Define decay rate
        reynolds_number = flucs_input["parameters.reynolds_number"]
        decay_rate = kmod**2 / reynolds_number

        # Check initial and final fields
        initial = basis_e1 * np.cos(phase) - basis_e2 * np.sin(phase)
        final_phase = phase + frequency * time
        final = np.exp(-decay_rate * time) * (
            basis_e1 * np.cos(final_phase) - basis_e2 * np.sin(final_phase)
        )

        check_fields(system.fields_initial, initial, rtol)
        check_fields(system.get_fields().get(), final, rtol)

    # Check invariants
    initial_invariants = {"W": 0.5, "H": kmod, "Z": 0.5 * kmod**2}
    check_invariants(tmp_path, time, initial_invariants, decay_rate, rtol, atol)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ("single", "double"))
@pytest.mark.parametrize(
    ("method", "initial_invariants", "k_squared"),
    (
        ("taylor_green_2d", {"W": 0.25, "H": 0.0, "Z": 0.5}, 2),
        ("taylor_green_3d", {"W": 0.125, "H": 0.0, "Z": 0.375}, 3),
        ("abc", {"W": 1.5, "H": 3.0, "Z": 1.5}, 1),
    ),
)
def test_analytic_vortex(
    tmp_path, precision, method, initial_invariants, k_squared, tolerance
):
    """
    Check against analytic solutions for Taylor-Green and ABC flows.
    """
    # Get input path
    input_path = pl.Path(__file__).parent / "analytic_flows" / "input.toml"

    # Set numerical tolerances
    rtol = 100 * tolerance
    atol = 100 * tolerance

    # Set up simulation parameters
    override = {
        "setup.precision": precision,
        "init.method": method,
    }
    if method == "taylor_green_2d":
        override["dimensions.nz"] = 1  # Enforce 2D flow
    if method == "taylor_green_3d":
        override["time.tfinal"] = 0.0  # Only check the initial state

    with create_test_system(input_path, tmp_path, override=override) as (
        flucs_input,
        solver,
        system,
    ):
        # Run the solver
        solver.run()

        # Check that we actually reached the final time
        time = float(system.current_time)
        assert time == flucs_input["time.tfinal"]

        # Construct the analytic velocity in [z, x, y] order.
        z, x, y = np.meshgrid(
            *(2 * np.pi * np.arange(size) / size for size in system.full_tuple),
            indexing="ij",
        )
        if method == "abc":
            velocity = (
                np.sin(y) + np.cos(x),
                np.sin(z) + np.cos(y),
                np.sin(x) + np.cos(z),
            )
        else:
            u_x = +np.sin(x) * np.cos(y)
            u_y = -np.cos(x) * np.sin(y)

            if method == "taylor_green_3d":
                u_x *= np.cos(z)
                u_y *= np.cos(z)
            velocity = (np.zeros_like(x), u_x, u_y)

        velocity = np.stack(velocity)

        # Construct decay rate
        reynolds_number = flucs_input["parameters.reynolds_number"]
        decay_rate = k_squared / reynolds_number

        # Check initial and final fields
        final_velocity = np.exp(-decay_rate * time) * velocity
        check_fields(system.fields_initial, velocity, rtol)
        check_fields(system.get_fields().get(), final_velocity, rtol)

    # Check the decay of the invariants
    check_invariants(tmp_path, time, initial_invariants, decay_rate, rtol, atol)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ("single", "double"))
def test_rotating_helical_turbulence_regression(tmp_path, precision, tolerance):
    """
    Reproduce the final velocity and diagnostic histories of a short restart.
    """

    # Get input path
    reference_dir = (
        pl.Path(__file__).parent / "rotating_helical_turbulence" / precision
    )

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

        # Check each field component
        for index, component in enumerate(("u_z", "u_x", "u_y")):
            # Read the complex Fourier coefficients from the restart files.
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

            # Check relative error
            relative_error = np.linalg.norm(
                actual_field - expected_field
            ) / np.linalg.norm(expected_field)
            assert relative_error < rtol, (
                f"{component}: relative field error {relative_error:.3e}"
            )

    # Finite differences amplify invariant roundoff by 1/dt.
    with Dataset(reference_dir / "output.0d.nc") as reference:
        invariants = reference["0/invariants"]
        derivative_scales = {
            rate: np.max(np.abs(invariants[invariant][:]))
            for rate, invariant in (("dWdt", "W"), ("dHdt", "H"), ("dZdt", "Z"))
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
