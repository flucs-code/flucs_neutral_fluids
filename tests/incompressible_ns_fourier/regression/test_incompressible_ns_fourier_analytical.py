"""
Analytical checks of incompressible Navier-Stokes initial states and evolution.
"""

import pathlib as pl

import numpy as np
import numpy.testing as npt
import pytest
from flucs.testing import create_test_system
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
