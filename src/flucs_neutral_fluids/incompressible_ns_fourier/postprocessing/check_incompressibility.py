import argparse
import pathlib as pl

import matplotlib.pyplot as plt
import numpy as np
from flucs.postprocessing import FlucsPostProcessing


def check_incompressibility(post, args):

    # Get valid files for the specified variable
    nc_paths = post.get_valid_netcdf_paths("invariants/divergence_rms")

    # Iterate over output files
    for nc_path in nc_paths:
        # Separate figure for each output
        fig, axs = plt.subplots(2, 1, layout="constrained", sharex=True)
        ax_divergence, ax_mean = axs

        # Set figure title
        figure_name = (
            f"check_incompressibility_{pl.Path(nc_path).parent.name}"
        )
        fig.canvas.manager.set_window_title(figure_name)

        # Read data from NetCDF file
        time, boundaries, _ = post.load_netcdf_variable(
            nc_path, "time", groups=args.groups
        )
        boundaries = sorted(
            {index for index in boundaries if 0 < index < len(time)}
        )

        # Load data
        divergence_rms = post.load_netcdf_variable(
            nc_path, "invariants/divergence_rms", groups=args.groups
        )[0]
        divergence_normalized = post.load_netcdf_variable(
            nc_path, "invariants/divergence_normalized", groups=args.groups
        )[0]
        mean_uz = post.load_netcdf_variable(
            nc_path, "invariants/mean_uz", groups=args.groups
        )[0]
        mean_ux = post.load_netcdf_variable(
            nc_path, "invariants/mean_ux", groups=args.groups
        )[0]
        mean_uy = post.load_netcdf_variable(
            nc_path, "invariants/mean_uy", groups=args.groups
        )[0]

        # Add vertical lines to mark restart boundaries
        for ax in axs:
            for index in boundaries:
                ax.axvline(time[index], color="black", linestyle="dotted")

        # Break the plotted lines at restarts
        plot_time = time.copy()
        plot_time[boundaries] = np.nan

        # Plot divergence
        ax_divergence.plot(
            plot_time,
            divergence_rms,
            label="RMS",
            linewidth=1.5,
            color="black",
            linestyle="solid",
        )
        ax_divergence.plot(
            plot_time,
            divergence_normalized,
            label="Normalized",
            linewidth=1.5,
            color="blue",
            linestyle="solid",
        )

        # Plot the mean velocity
        ax_mean.plot(
            plot_time,
            mean_uz,
            label=r"$u_z$",
            linewidth=1.5,
            color="black",
            linestyle="solid",
        )
        ax_mean.plot(
            plot_time,
            mean_ux,
            label=r"$u_x$",
            linewidth=1.5,
            color="red",
            linestyle="solid",
        )
        ax_mean.plot(
            plot_time,
            mean_uy,
            label=r"$u_y$",
            linewidth=1.5,
            color="blue",
            linestyle="solid",
        )

        # Setting plot options
        budget_time = plot_time[1:]
        if not np.any(np.isfinite(budget_time)):
            budget_time = time
        ax_mean.set_xlim(np.nanmin(budget_time), np.nanmax(budget_time))

        ax_divergence.set_ylabel("Divergence")
        ax_mean.set_ylabel("Mean velocity")
        ax_mean.set_xlabel(r"$(u_{\mathrm{ref}}/L_{\mathrm{ref}})t$")

        ax_divergence.legend()
        ax_mean.legend()

        # Save figures if required
        post.save(
            fig,
            name=figure_name,
            suffix="png",
            save_kwargs={"dpi": 300},
        )

    plt.show()

    return


if __name__ == "__main__":
    # Setup parser
    parser = argparse.ArgumentParser(
        parents=[FlucsPostProcessing.parser()],
        description="Plot divergence and mean velocity against time.",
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
    check_incompressibility(post, args)
