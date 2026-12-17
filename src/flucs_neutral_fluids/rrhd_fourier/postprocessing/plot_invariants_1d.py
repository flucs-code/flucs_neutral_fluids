import argparse
import pathlib as pl

import matplotlib.pyplot as plt
import numpy as np
from flucs.postprocessing import FlucsPostProcessing

INVARIANTS = {"energy": "W", "helicity": "H", "enstrophy": "Z_perp"}


def plot_invariants_1d(post, args):
    # Alias arguments
    dimension_name = args.dimension
    groups = args.groups
    fraction = args.fraction

    # Extract the particular invariant and associated names
    symbol = INVARIANTS[args.invariant]
    variable = f"invariants_1d/{dimension_name}_spectra/{symbol}"

    # Get valid files for the specified variable
    nc_paths = post.get_valid_netcdf_paths(variable)
    if not nc_paths:
        return

    # Initialise plotting
    fig, ax = plt.subplots(1, 1, layout="constrained")

    ymin = 1e-12
    xscale = "log"
    yscale = "log"

    # Iterate over output files
    for index, nc_path in enumerate(nc_paths):
        # Assign identifiers
        sim_label = pl.Path(nc_path).parent.name
        sim_color = plt.cm.rainbow(np.linspace(0, 1, len(nc_paths)))[index]

        # Read data from netCDF file
        time, boundaries, _ = post.load_netcdf_variable(
            nc_path,
            "time",
            groups=groups,
        )
        invariant, _, dims_dicts = post.load_netcdf_variable(
            nc_path,
            variable,
            groups=groups,
        )

        # Validate dimension
        dims = next(dims for dims in reversed(dims_dicts) if dims)
        if len(dims) != 1:
            raise ValueError(
                f"Expected a 1D variable, but '{variable}' has "
                f"dimensions {list(dims)}."
            )
        _, dimension = next(iter(dims.items()))

        # Fold signed kz bins onto |kz|, as in the cumulative flux.
        if dimension_name == "kz":
            paired_size = (len(dimension) - 1) // 2
            invariant = (
                invariant[:, 1 : paired_size + 1]
                + invariant[:, -1 : -paired_size - 1 : -1]
            )
            dimension = dimension[1 : paired_size + 1]

        # Mask for logarithmic axes
        mask = dimension > 0.0
        if not np.any(mask):
            print(f"{sim_label} has no positive {dimension_name} bins to plot.")
            continue
        dimension = dimension[mask]
        invariant = invariant[:, mask]

        # Time average
        mask_time = time >= (
            np.min(time) + (1.0 - fraction) * (np.max(time) - np.min(time))
        )
        average_time = time[mask_time]
        average_boundaries = [
            np.count_nonzero(mask_time[:boundary]) for boundary in boundaries
        ]
        invariant_avg = post.avg(
            invariant[mask_time],
            average_time,
            boundaries=average_boundaries,
            ignore_nan=True,
        )
        if args.invariant == "helicity":
            invariant_avg = np.abs(invariant_avg)
        invariant_max = np.nanmax(invariant_avg)
        if invariant_max > 0:
            invariant_avg /= invariant_max

        # Plot data
        ax.plot(
            dimension,
            invariant_avg,
            label=sim_label,
            linewidth=1.5,
            color=sim_color,
            linestyle="solid",
        )

    if not ax.has_data():
        plt.close(fig)
        return

    # Setting plot options
    ax.set_xlabel(r"$|k_z|$" if dimension_name == "kz" else dimension_name)
    if args.invariant == "helicity":
        ax.set_ylabel(r"$|H_k|/\max |H_k|$")
    elif args.invariant == "enstrophy":
        ax.set_ylabel(r"$Z_{\perp,k}/\max(Z_{\perp,k})$")
    else:
        ax.set_ylabel(rf"${symbol}_k/\max({symbol}_k)$")

    ax.set_xscale(xscale)
    ax.set_yscale(yscale)

    ax.set_ylim(ymin=ymin)

    ax.legend()

    # Save figure if required
    fig_name = f"{args.invariant}_vs_{dimension_name}"
    fig.canvas.manager.set_window_title(fig_name)

    post.save(
        fig,
        name=fig_name,
        suffix="png",
        save_kwargs={"dpi": 300},
    )

    plt.show()

    return


if __name__ == "__main__":
    # Setup parser
    parser = argparse.ArgumentParser(
        parents=[FlucsPostProcessing.parser()],
        description=(
            "Plot a 1D invariant spectrum for reduced rotating hydrodynamics."
        ),
    )

    parser.add_argument(
        "--list",
        "-l",
        action="store_true",
        default=False,
        help="List all available variables to plot and exit.",
    )

    parser.add_argument(
        "--invariant",
        "-i",
        choices=INVARIANTS,
        default="energy",
        help="Invariant to plot. Default is energy.",
    )

    parser.add_argument(
        "--dimension",
        "-d",
        type=str,
        choices=["kperp", "kz"],
        default="kperp",
        help=(
            "Spectral dimension to plot. Default is kperp. "
            "The kz plot combines both signs and omits kz=0 on the log axis."
        ),
    )

    parser.add_argument(
        "--fraction",
        "-f",
        type=float,
        default=0.2,
        help=(
            "Final fraction of the selected time series over which to average. "
            "Default is 0.2, i.e. the final 20 percent."
        ),
    )

    args = parser.parse_args()

    # Initialise post-processing object
    post = FlucsPostProcessing(
        io_paths=args.io_path,
        save_directory=args.save_directory,
        output_files=["output.1d.nc"],
        constraint="none",
    )

    if args.list:
        post.list_netcdf_variables()
        raise SystemExit

    # Call function
    plot_invariants_1d(post, args)
