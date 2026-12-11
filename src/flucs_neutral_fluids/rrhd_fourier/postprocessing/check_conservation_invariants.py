import argparse
import pathlib as pl

import matplotlib.pyplot as plt
import numpy as np
from flucs.postprocessing import FlucsPostProcessing

INVARIANTS = {
    "energy": ("W", "kinetic energy"),
    "helicity": ("H", "kinetic helicity"),
    "enstrophy": ("Z_perp", "perpendicular enstrophy"),
}


def check_conservation_invariants(post, args):

    # Extract the invariant key and label for plotting
    key, label = INVARIANTS[args.invariant]
    rate_key = f"d{key}dt"

    # Get valid files for the specified variable
    nc_paths = post.get_valid_netcdf_paths(f"invariants/{rate_key}")

    # Iterate over output files
    for index, nc_path in enumerate(nc_paths):
        # Separate figure for each output
        fig, axs = plt.subplots(3, 1, layout="constrained", sharex=True)
        ax_invariant, ax_balance, ax_error = axs

        # Set figure title
        simulation_name = pl.Path(nc_path).parent.name
        figure_name = f"check_conservation_{args.invariant}_{simulation_name}"
        fig.canvas.manager.set_window_title(figure_name)

        # Read data from netCDF file
        variables = post.get_netcdf_variables(nc_path)

        time, boundaries, _ = post.load_netcdf_variable(
            nc_path, "time", groups=args.groups
        )
        boundaries = sorted(
            {index for index in boundaries if 0 < index < len(time)}
        )

        # Load data
        dt = post.load_netcdf_variable(nc_path, "dt", groups=args.groups)[0]
        invariant = post.load_netcdf_variable(
            nc_path, f"invariants/{key}", groups=args.groups
        )[0]
        invariant_rate = post.load_netcdf_variable(
            nc_path, f"invariants/{rate_key}", groups=args.groups
        )[0]
        forcing_rate = post.load_netcdf_variable(
            nc_path, f"invariants/{rate_key}_forcing", groups=args.groups
        )[0]
        nonlinear_rate = post.load_netcdf_variable(
            nc_path, f"invariants/{rate_key}_nonlinear", groups=args.groups
        )[0]
        rate_error = post.load_netcdf_variable(
            nc_path, f"invariants/{rate_key}_error", groups=args.groups
        )[0]

        # Injection and dissipation
        injection = forcing_rate
        dissipation = post.load_netcdf_variable(
            nc_path, f"invariants/{rate_key}_viscosity", groups=args.groups
        )[0]

        # Add hyperdissipation
        for variable in variables:
            if variable.startswith(f"invariants/{rate_key}_hyperdissipation_"):
                dissipation += post.load_netcdf_variable(
                    nc_path, variable, groups=args.groups
                )[0]

        # Rotation contributes to the perpendicular enstrophy budget.
        linear_key = f"invariants/{rate_key}_linear"
        linear_rate = np.zeros_like(invariant_rate)
        if linear_key in variables:
            linear_rate = post.load_netcdf_variable(
                nc_path, linear_key, groups=args.groups
            )[0]

        # Add vertical lines to mark restart boundaries
        for ax in axs:
            for index in boundaries:
                ax.axvline(time[index], color="black", linestyle="dotted")

        # Break plotted lines and the error integral at restart boundaries.
        plot_time = time.copy()
        plot_time[0] = np.nan
        plot_time[boundaries] = np.nan

        # Plot the invariant
        ax_invariant.plot(
            plot_time,
            invariant,
            label=f"{key} ({label})",
            linewidth=1.5,
            color="black",
        )

        # Plot the invariant balance
        ax_balance.plot(
            plot_time,
            invariant_rate,
            label=f"d{key}/dt",
            linewidth=1.5,
            color="black",
            linestyle="solid",
        )
        ax_balance.plot(
            plot_time,
            injection,
            label="Injection",
            linewidth=1.5,
            color="red",
            linestyle="solid",
        )
        ax_balance.plot(
            plot_time,
            dissipation,
            label="Dissipation",
            linewidth=1.5,
            color="blue",
            linestyle="solid",
        )
        ax_balance.plot(
            plot_time,
            nonlinear_rate,
            label="Nonlinear",
            linewidth=1.5,
            color="green",
            linestyle="solid",
        )
        if linear_key in variables:
            ax_balance.plot(
                plot_time,
                linear_rate,
                label="Linear",
                linewidth=1.5,
                color="purple",
            )
        ax_balance.plot(
            plot_time,
            injection + dissipation + nonlinear_rate + linear_rate,
            label="Sum of budget terms",
            linewidth=1.5,
            color="black",
            linestyle="dashed",
        )

        # Compute and plot measures of the error in the invariant balance
        integrand = (
            0.5 * (rate_error[1:] + rate_error[:-1]) * np.diff(plot_time)
        )  # Manual trapezoidal rule
        invariant_avg = post.avg(
            invariant[1:],
            time[1:],
            boundaries=[max(0, boundary - 1) for boundary in boundaries],
        )
        normalisation = np.abs(
            np.maximum(invariant[0], invariant_avg)
        )  # For either decaying or steady-state problems

        accumulated_error = np.full_like(time, np.nan, dtype=float)
        accumulated_error[0] = 0.0
        accumulated_error[1:] = np.nancumsum(integrand) / normalisation

        instantaneous_error = rate_error / (
            np.abs(invariant_rate)
            + np.abs(injection)
            + np.abs(dissipation)
            + np.abs(nonlinear_rate)
            + np.abs(linear_rate)
        )

        ax_error.plot(
            plot_time,
            np.abs(accumulated_error),
            label="Accumulated",
            linewidth=1.5,
            color="black",
            linestyle="solid",
        )
        ax_error.plot(
            plot_time,
            np.abs(instantaneous_error),
            label="Instantaneous",
            linewidth=1.5,
            color="blue",
            linestyle="solid",
        )
        ax_error.plot(
            plot_time,
            dt,
            label="dt",
            linewidth=1.5,
            color="red",
            linestyle="solid",
        )

        # Setting plot options
        ax_error.set_xlim(np.nanmin(plot_time), np.nanmax(plot_time))
        ax_error.set_xlabel(r"$(u_{\mathrm{ref}}/L_{\mathrm{ref}})t$")
        ax_error.set_yscale("log")

        ax_invariant.legend()
        ax_balance.legend(ncols=2)
        ax_error.legend(ncols=2)

        # Save figures if required
        post.save(
            fig,
            name=figure_name,
            suffix="png",
            save_kwargs={"dpi": 300, "close": True},
        )

    plt.show()

    return


if __name__ == "__main__":
    # Setup parser
    parser = argparse.ArgumentParser(
        parents=[FlucsPostProcessing.parser()],
        description=(
            "Check an invariant budget for reduced rotating hydrodynamics."
        ),
    )
    parser.add_argument(
        "--invariant",
        "-i",
        choices=INVARIANTS,
        default="energy",
        help="Invariant to plot (default is the energy energy).",
    )
    args = parser.parse_args()

    # Initialise post-processing object
    post = FlucsPostProcessing(
        io_paths=args.io_path,
        save_directory=args.save_directory,
        output_files=["output.0d.nc"],
        constraint="both",
    )

    # Call function
    check_conservation_invariants(post, args)
