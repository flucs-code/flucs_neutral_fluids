"""
Mean energy, radial spectrum and flux in rotating Navier-Stokes turbulence.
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

# The three 20-unit calibration windows differed by less than 2%.
STATISTICAL_RTOL = 0.05

################################################################################
# Helpers
################################################################################


def read_values(output, name):
    """
    Read finite values in double precision for reductions.
    """
    values = np.asarray(np.ma.filled(output[name][:], np.nan), dtype=np.float64)
    assert np.all(np.isfinite(values)), name
    return values


################################################################################
# Tests
################################################################################


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("precision", ("single",))
def test_rotating_helical_turbulence_statistics(tmp_path, precision, tolerance):
    """
    Check the invariant budgets and time averages from the developed restart.
    """

    # Get input path
    reference_dir = pl.Path(__file__).parent / "rotating_helical_turbulence"

    # Set tolerances
    rtol = 100 * tolerance
    atol = 100 * tolerance

    # Start from the saturated checkpoint and average the full continuation.
    initial_restart = tmp_path / "restart.initial.nc"
    shutil.copy2(reference_dir / initial_restart.name, initial_restart)

    with (
        (tmp_path / "output.log").open("x", encoding="utf-8") as log_file,
        FlucsLogHandler(log_file, keep_stdout=True),
        create_test_system(reference_dir / "input.toml", tmp_path) as (
            flucs_input,
            solver,
            _,
        ),
    ):
        # Extract input values for comparison
        duration = flucs_input["time.tfinal"]
        energy_input = flucs_input["forcing.energy_injection_rate"]
        imbalance = flucs_input["forcing.injection_imbalance"]

        # Run the solver
        solver.run()

    # The forcing shell has six axis modes and twelve face-diagonal modes.
    mean_forced_wavenumber = (6 + 12 * np.sqrt(2)) / 18
    helicity_input = 2 * mean_forced_wavenumber * energy_input * imbalance

    # Check the new run's shell sums, forcing and global nonlinear transfer.
    with (
        Dataset(tmp_path / "output.0d.nc") as scalars,
        Dataset(tmp_path / "output.1d.nc") as spectra,
        Dataset(tmp_path / "output.fluxes.nc") as fluxes,
    ):
        # Only a single output group is expected
        scalars = scalars.groups["0"]
        spectra = spectra.groups["0"]
        fluxes = fluxes.groups["0"]

        time = read_values(scalars, "time")

        npt.assert_array_equal(time, read_values(spectra, "time"))
        npt.assert_array_equal(time, read_values(fluxes, "time"))
        npt.assert_array_equal(time[[0, -1]], [0, duration])
        assert np.all(np.diff(time) > 0)

        # Check the invariant budgets and forcing rates against the input values
        for invariant, rate, target_input in (
            ("W", "dWdt", energy_input),
            ("H", "dHdt", helicity_input),
        ):
            total = read_values(scalars, f"invariants/{invariant}")

            # Check spectral shell sums against the total invariant
            shells = read_values(
                spectra, f"invariants_1d/kmod_spectra/{invariant}"
            )
            npt.assert_allclose(
                shells.sum(axis=1),
                total,
                rtol=rtol,
                atol=atol,
                err_msg=invariant,
            )

            # Check the forcing rate against the input value
            forcing = read_values(scalars, f"invariants/{rate}_forcing")
            npt.assert_allclose(
                FlucsPostProcessing.avg(forcing, time),
                target_input,
                rtol=0.005,
                err_msg=f"{invariant} injection rate",
            )

            # Check the total nonlinear transfer is zero
            transfer = read_values(
                fluxes, f"fluxes/kmod_fluxes/{rate}_nonlinear"
            )
            npt.assert_allclose(
                transfer[:, -1],
                0,
                atol=atol,
                err_msg=f"{invariant} total transfer",
            )

            # The initial sample has no finite-difference budget estimate.
            residual = np.ma.filled(
                scalars[f"invariants/{rate}_error"][1:], np.nan
            )
            assert np.all(np.isfinite(residual)), rate
            assert np.mean(np.abs(residual)) < 0.01 * target_input, rate

    # Compare means over the same 60-unit window and radial bins.
    # Check the dissipative tail separately, where the energy is much smaller.
    for filename, name, band in (
        ("output.0d.nc", "invariants/W", slice(None)),
        ("output.0d.nc", "invariants/dWdt_viscosity", slice(None)),
        ("output.1d.nc", "invariants_1d/kmod_spectra/W", slice(2, 30)),
        ("output.1d.nc", "invariants_1d/kmod_spectra/W", slice(30, 60)),
        ("output.fluxes.nc", "fluxes/kmod_fluxes/dWdt_nonlinear", slice(1, 60)),
    ):
        with (
            Dataset(tmp_path / filename) as actual,
            Dataset(reference_dir / filename) as expected,
        ):
            # Only a single output group is expected
            actual_output = actual.groups["0"]
            expected_output = expected.groups["0"]

            actual_time = read_values(actual_output, "time")
            expected_time = read_values(expected_output, "time")

            npt.assert_array_equal(actual_time, expected_time)

            # Compute the averages
            actual_avg = FlucsPostProcessing.avg(
                read_values(actual_output, name), actual_time
            )
            expected_avg = FlucsPostProcessing.avg(
                read_values(expected_output, name), expected_time
            )

            # Calculate relative error
            difference = np.atleast_1d(actual_avg - expected_avg)[band]
            reference = np.atleast_1d(expected_avg)[band]
            relative_error = np.linalg.norm(difference) / np.linalg.norm(
                reference
            )
            assert relative_error < STATISTICAL_RTOL, (
                f"{name} {band}: relative mean error {relative_error:.3e}"
            )
