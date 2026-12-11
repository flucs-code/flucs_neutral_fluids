"""
Analytic regression tests for reduced rotating hydrodynamics.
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
