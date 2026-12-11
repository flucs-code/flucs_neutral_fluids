"""
Mean energy, enstrophy, spectra and fluxes in RRHD turbulence.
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

# Three 20-unit windows differed by less than 6% in the quantities below.
STATISTICAL_RTOL = 0.10
# The 20-unit blocks differed from the 60-unit rotating means by at most 15%.
ROTATING_STATISTICAL_RTOL = 0.20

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


def check_time_average(tmp_path, reference_dir, filename, name, band, rtol):
    """
    Compare the time-averaged diagnostic over the selected bins.
    """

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
        relative_error = np.linalg.norm(difference) / np.linalg.norm(reference)

        assert relative_error < rtol, (
            f"{name} {band}: relative mean error {relative_error:.3e}"
        )


################################################################################
# Tests
################################################################################


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("precision", ("single",))
def test_benavides_turbulence_statistics(tmp_path, precision, tolerance):
    """
    Check the invariant budgets and time averages from the developed restart.

    The physical parameters match Fig. 1 of https://arxiv.org/abs/2605.03049
    at a higher resolution (1024**2 vs. 512**2).
    """

    # Get input path
    reference_dir = pl.Path(__file__).parent / "benavides_turbulence"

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

        # Run the solver
        solver.run()

    # Check the new run's shell sums, budgets and global nonlinear transfer.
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

        # Check the invariant budgets
        for invariant, rate in (("W", "dWdt"), ("Z_perp", "dZ_perpdt")):
            total = read_values(scalars, f"invariants/{invariant}")

            # Check spectral shell sums against the total invariant
            shells = read_values(
                spectra, f"invariants_1d/kperp_spectra/{invariant}"
            )
            npt.assert_allclose(
                shells.sum(axis=1),
                total,
                rtol=rtol,
                atol=atol,
                err_msg=invariant,
            )

            # The power from fixed acceleration depends on the flow.
            forcing = read_values(scalars, f"invariants/{rate}_forcing")
            mean_forcing = FlucsPostProcessing.avg(forcing, time)
            assert mean_forcing > 0, rate

            # Check the total nonlinear transfer is zero
            transfer = read_values(
                fluxes, f"fluxes/kperp_fluxes/{rate}_nonlinear"
            )
            npt.assert_allclose(
                transfer[:, -1],
                0,
                atol=atol * mean_forcing,
                err_msg=f"{invariant} total transfer",
            )

            # The initial sample has no finite-difference budget estimate.
            residual = np.ma.filled(
                scalars[f"invariants/{rate}_error"][1:], np.nan
            )
            assert np.all(np.isfinite(residual)), rate
            assert np.mean(np.abs(residual)) < 0.01 * mean_forcing, rate

    # Compare means over the same developed interval and perpendicular bins.
    # Check the inverse energy and forward enstrophy ranges separately.
    for filename, name, band in (
        ("output.0d.nc", "invariants/W", slice(None)),
        ("output.0d.nc", "invariants/Z_perp", slice(None)),
        ("output.0d.nc", "invariants/dWdt_forcing", slice(None)),
        ("output.0d.nc", "invariants/dZ_perpdt_forcing", slice(None)),
        ("output.1d.nc", "invariants_1d/kperp_spectra/W", slice(4, 23)),
        ("output.1d.nc", "invariants_1d/kperp_spectra/Z_perp", slice(25, 100)),
        (
            "output.fluxes.nc",
            "fluxes/kperp_fluxes/dWdt_nonlinear",
            slice(3, 23),
        ),
        (
            "output.fluxes.nc",
            "fluxes/kperp_fluxes/dZ_perpdt_nonlinear",
            slice(25, 100),
        ),
    ):
        check_time_average(
            tmp_path, reference_dir, filename, name, band, STATISTICAL_RTOL
        )


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("precision", ("single",))
def test_rotating_helical_turbulence_statistics(tmp_path, precision, tolerance):
    """
    Check invariant budgets and time averages of developed rotating turbulence.
    """

    # Get input path
    reference_dir = pl.Path(__file__).parent / "rotating_helical_turbulence"

    # Set numerical tolerances
    rtol = 100 * tolerance
    atol = 100 * tolerance

    # Start from the same saturated checkpoint as the short regressions.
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

    # On each forced kz plane, the annulus has four modes each at
    # kperp = sqrt(8) and 3, and eight at sqrt(10).
    mean_forced_kperp = (np.sqrt(8) + 3 + 2 * np.sqrt(10)) / 4
    helicity_input = 2 * mean_forced_kperp * energy_input * imbalance

    # Check the shell sums, forcing and global nonlinear transfer.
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

        # Check the energy decomposition
        energy = read_values(scalars, "invariants/W")
        energy_phi = read_values(scalars, "invariants/Wphi")
        energy_upar = read_values(scalars, "invariants/Wupar")
        npt.assert_allclose(
            energy_phi + energy_upar, energy, rtol=rtol, atol=atol
        )

        # Check cancellation of linear exchange terms
        exchange_phi = read_values(scalars, "invariants/dWphidt_exchange")
        exchange_upar = read_values(scalars, "invariants/dWupardt_exchange")
        npt.assert_array_equal(exchange_phi, -exchange_upar)

        for invariant, rate in (
            ("W", "dWdt"),
            ("H", "dHdt"),
            ("Z_perp", "dZ_perpdt"),
        ):
            total = read_values(scalars, f"invariants/{invariant}")
            forcing = read_values(scalars, f"invariants/{rate}_forcing")
            mean_forcing = FlucsPostProcessing.avg(forcing, time)
            assert mean_forcing > 0, rate

            for axis in ("kperp", "kz"):
                # Check spectral shell sums against the total invariant.
                shells = read_values(
                    spectra, f"invariants_1d/{axis}_spectra/{invariant}"
                )
                npt.assert_allclose(
                    shells.sum(axis=1),
                    total,
                    rtol=rtol,
                    atol=atol,
                    err_msg=f"{invariant} {axis} shell sum",
                )

                # Check the total nonlinear transfer is zero.
                transfer = read_values(
                    fluxes, f"fluxes/{axis}_fluxes/{rate}_nonlinear"
                )
                npt.assert_allclose(
                    transfer[:, -1],
                    0,
                    atol=atol * mean_forcing,
                    err_msg=f"{invariant} {axis} total transfer",
                )

            # The initial sample has no finite-difference budget estimate.
            residual = np.ma.filled(
                scalars[f"invariants/{rate}_error"][1:], np.nan
            )
            assert np.all(np.isfinite(residual)), rate
            assert np.mean(np.abs(residual)) < 0.01 * mean_forcing, rate

        # Check the mean injection rates against the helical control targets.
        for rate, target_input in (
            ("dWdt", energy_input),
            ("dHdt", helicity_input),
        ):
            forcing = read_values(scalars, f"invariants/{rate}_forcing")
            npt.assert_allclose(
                FlucsPostProcessing.avg(forcing, time),
                target_input,
                rtol=0.005,
                err_msg=f"{rate} injection rate",
            )

    # Compare the developed means and the perpendicular and parallel transfers.
    # Check the small perpendicular dissipative tail separately.
    for filename, name, band in (
        ("output.0d.nc", "invariants/Wphi", slice(None)),
        ("output.0d.nc", "invariants/Wupar", slice(None)),
        ("output.0d.nc", "invariants/H", slice(None)),
        ("output.0d.nc", "invariants/Z_perp", slice(None)),
        ("output.1d.nc", "invariants_1d/kperp_spectra/W", slice(1, 15)),
        ("output.1d.nc", "invariants_1d/kperp_spectra/W", slice(15, 35)),
        ("output.1d.nc", "invariants_1d/kz_spectra/W", slice(None)),
        (
            "output.fluxes.nc",
            "fluxes/kperp_fluxes/dWdt_nonlinear",
            slice(1, 25),
        ),
        ("output.fluxes.nc", "fluxes/kz_fluxes/dWdt_nonlinear", slice(1, 12)),
    ):
        check_time_average(
            tmp_path,
            reference_dir,
            filename,
            name,
            band,
            ROTATING_STATISTICAL_RTOL,
        )
