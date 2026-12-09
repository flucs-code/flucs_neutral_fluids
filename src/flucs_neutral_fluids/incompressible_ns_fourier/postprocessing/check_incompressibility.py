"""Plot the divergence and mean velocity of an incompressible flow."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from flucs.postprocessing import FlucsPostProcessing


def check_incompressibility(post, args):
    # Find runs with the incompressibility diagnostic.
    for path in post.get_valid_netcdf_paths("scalar_budgets/divergence_rms"):
        time, boundaries, _ = post.load_netcdf_variable(
            path, "time", groups=args.groups
        )
        if not time.size:
            continue
        restarts = sorted(
            {index for index in boundaries if 0 < index < len(time)}
        )
        plot_time = np.insert(time, restarts, np.nan)

        # Load the scalar histories and break the lines at restarts.
        def load(name):
            values = post.load_netcdf_variable(
                path, f"scalar_budgets/{name}", groups=args.groups
            )[0]
            return np.insert(values, restarts, np.nan)

        # Plot divergence and the three components of the mean velocity.
        fig, (ax_divergence, ax_mean) = plt.subplots(
            2, 1, layout="constrained", sharex=True
        )
        ax_divergence.plot(plot_time, load("divergence_rms"), label="RMS")
        ax_divergence.plot(
            plot_time, load("divergence_normalized"), label="Normalized"
        )
        ax_mean.plot(plot_time, load("mean_uz"), label=r"$u_z$")
        ax_mean.plot(plot_time, load("mean_ux"), label=r"$u_x$")
        ax_mean.plot(plot_time, load("mean_uy"), label=r"$u_y$")

        # Mark restarts and set the axes.
        for axis in (ax_divergence, ax_mean):
            for index in restarts:
                axis.axvline(time[index], color="0.5", linestyle=":")
            axis.legend()
        ax_divergence.set_ylabel("Divergence")
        ax_divergence.set_yscale("symlog", linthresh=1e-15)
        ax_mean.set_ylabel("Mean velocity")
        ax_mean.set_xlabel(r"$t u_{\mathrm{ref}}/L_{\mathrm{ref}}$")

        figure_name = f"check_incompressibility_{Path(path).parent.name}"
        fig.canvas.manager.set_window_title(figure_name)
        post.save(fig, name=figure_name, suffix="png", save_kwargs={"dpi": 300})

    plt.show()


if __name__ == "__main__":
    # Set up the parser.
    parser = argparse.ArgumentParser(
        parents=[FlucsPostProcessing.parser()],
        description="Plot divergence and mean velocity against time.",
    )
    args = parser.parse_args()

    # Initialize post-processing for the scalar output.
    post = FlucsPostProcessing(
        io_paths=args.io_path,
        save_directory=args.save_directory,
        output_files=["output.0d.nc"],
        constraint="both",
    )

    check_incompressibility(post, args)
