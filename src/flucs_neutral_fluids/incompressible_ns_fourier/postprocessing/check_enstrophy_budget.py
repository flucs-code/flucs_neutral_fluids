"""Plot the enstrophy budget, including nonlinear vortex stretching."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from flucs.postprocessing import FlucsPostProcessing


def check_enstrophy_budget(post, args):
    # Find runs with this diagnostic.
    for path in post.get_valid_netcdf_paths("scalar_budgets/Z"):
        time, boundaries, _ = post.load_netcdf_variable(
            path, "time", groups=args.groups
        )
        if not time.size:
            continue
        restarts = sorted(
            {index for index in boundaries if 0 < index < len(time)}
        )

        # Load the invariant and its budget terms.
        def load(name, fill_value=np.nan):
            return post.load_netcdf_variable(
                path, name, groups=args.groups, fill_value=fill_value
            )[0]

        enstrophy = load("scalar_budgets/Z")
        measured_rate = load("scalar_budgets/dZdt").copy()
        nonlinear = load("scalar_budgets/dZdt_nonlinear")
        forcing = load("scalar_budgets/dZdt_forcing")
        dissipation = load("scalar_budgets/dZdt_viscosity")
        residual = load("scalar_budgets/dZdt_error").copy()
        dt = load("dt")

        # Add the signed hyperdissipation terms present in the file.
        for name in post.get_netcdf_variables(path):
            if name.startswith("scalar_budgets/dZdt_hyperdissipation_"):
                dissipation += load(name, fill_value=0.0)

        # The measured derivative is undefined at the start of each run.
        measured_rate[[0, *restarts]] = np.nan
        residual[[0, *restarts]] = np.nan
        total = nonlinear + forcing + dissipation

        # Compute instantaneous and accumulated budget errors.
        rate_scale = (
            np.abs(measured_rate)
            + np.abs(nonlinear)
            + np.abs(forcing)
            + np.abs(dissipation)
        )
        instantaneous = np.full_like(residual, np.nan)
        np.divide(
            np.abs(residual),
            rate_scale,
            out=instantaneous,
            where=rate_scale > 0,
        )
        scale = np.max(np.abs(enstrophy[np.isfinite(enstrophy)]), initial=0.0)
        accumulated = np.full_like(time, np.nan, dtype=float)
        for start, end in zip([0, *restarts], [*restarts, len(time)]):
            # Integrate within this run, skipping intervals with missing data.
            times = time[start:end]
            errors = residual[start:end]
            time_steps = np.diff(times)
            intervals = 0.5 * (errors[:-1] + errors[1:]) * time_steps
            increments = np.where(
                np.isfinite(intervals) & (time_steps > 0), intervals, 0.0
            )
            accumulated[start:end] = np.abs(np.r_[0.0, np.cumsum(increments)])
        accumulated[~np.isfinite(residual)] = np.nan
        accumulated_label = "Accumulated (absolute)"
        if scale > 0:
            accumulated /= scale
            accumulated_label = "Accumulated (relative)"

        # Create one figure per run and break the lines at restarts.
        fig, (ax_value, ax_balance, ax_error) = plt.subplots(
            3, 1, layout="constrained", sharex=True
        )
        figure_name = f"check_enstrophy_budget_{Path(path).parent.name}"
        fig.canvas.manager.set_window_title(figure_name)
        plot_time = np.insert(time, restarts, np.nan)

        def plot(axis, values, **style):
            axis.plot(plot_time, np.insert(values, restarts, np.nan), **style)

        for axis in (ax_value, ax_balance, ax_error):
            for index in restarts:
                axis.axvline(time[index], color="0.5", linestyle=":")

        # Plot the invariant and its balance.
        plot(ax_value, enstrophy, color="black")
        plot(ax_balance, measured_rate, color="black", label="Measured")
        plot(ax_balance, nonlinear, label="Nonlinear")
        plot(ax_balance, forcing, label="Forcing")
        plot(ax_balance, dissipation, label="Total dissipation")
        plot(
            ax_balance,
            total,
            color="black",
            linestyle="--",
            label="Sum of terms",
        )

        # Plot the budget errors and timestep.
        plot(ax_error, accumulated, label=accumulated_label)
        plot(ax_error, instantaneous, label="Instantaneous (relative)")
        plot(ax_error, dt, label="dt")

        ax_value.set_ylabel("Enstrophy")
        ax_balance.set_ylabel("dZ/dt")
        ax_error.set_ylabel("Budget error")
        ax_error.set_xlabel(r"$t u_{\mathrm{ref}}/L_{\mathrm{ref}}$")
        ax_error.set_yscale("symlog", linthresh=1e-15)
        ax_balance.legend(ncols=2)
        ax_error.legend(ncols=2)
        post.save(fig, name=figure_name, suffix="png", save_kwargs={"dpi": 300})

    plt.show()


if __name__ == "__main__":
    # Set up the parser.
    parser = argparse.ArgumentParser(
        parents=[FlucsPostProcessing.parser()],
        description="Plot the enstrophy budget and vortex stretching.",
    )
    args = parser.parse_args()

    # Initialize post-processing for the scalar output.
    post = FlucsPostProcessing(
        io_paths=args.io_path,
        save_directory=args.save_directory,
        output_files=["output.0d.nc"],
        constraint="both",
    )

    check_enstrophy_budget(post, args)
