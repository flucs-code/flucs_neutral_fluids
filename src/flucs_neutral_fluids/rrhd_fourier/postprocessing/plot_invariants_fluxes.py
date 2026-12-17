import argparse
import pathlib as pl

import matplotlib.pyplot as plt
import numpy as np
from flucs.postprocessing import FlucsPostProcessing

INVARIANTS = {"energy": "W", "helicity": "H", "enstrophy": "Z_perp"}


def plot_invariants_fluxes(post, args):

    # Alias arguments
    dimension_name = args.dimension
    groups = args.groups
    fraction = args.fraction
    wavenumber_label = r"$|k_z|$" if dimension_name == "kz" else dimension_name

    # Extract the particular invariant and associated names
    symbol = INVARIANTS[args.invariant]
    rate = f"fluxes/{dimension_name}_fluxes/d{symbol}dt"
    variables = {
        "nonlinear": f"{rate}_nonlinear",
        "forcing": f"{rate}_forcing",
        "viscosity": f"{rate}_viscosity",
        "hyperdissipation": f"{rate}_hyperdissipation",
    }
    flux_symbol = r"Z_\perp" if symbol == "Z_perp" else symbol
    flux_label = rf"$\Pi_{{{flux_symbol}}}$"

    # Get valid files for the specified variable
    nc_paths = post.get_valid_netcdf_paths(variables["nonlinear"])
    if not nc_paths:
        return

    # Initialise plotting
    fig, ax = plt.subplots(1, 1, layout="constrained")

    # Iterate over output files
    for index, nc_path in enumerate(nc_paths):
        # Assign identifiers
        sim_label = pl.Path(nc_path).parent.name
        sim_color = plt.cm.rainbow(np.linspace(0, 1, len(nc_paths)))[index]

        # Read data from netCDF file
        time, boundaries, _ = post.load_netcdf_variable(
            nc_path, "time", groups=groups
        )
        nonlinear, _, dims_dicts = post.load_netcdf_variable(
            nc_path,
            variables["nonlinear"],
            groups=groups,
        )

        # Validate dimension
        dims = next(dims for dims in reversed(dims_dicts) if dims)
        if len(dims) != 1:
            raise ValueError(
                f"Expected a 1D variable, but '{variables['nonlinear']}' has "
                f"dimensions {list(dims)}."
            )
        _, dimension = next(iter(dims.items()))

        # Mask for logarithmic axis
        mask = dimension > 0.0
        if not np.any(mask):
            print(f"{sim_label} has no positive {dimension_name} bins to plot.")
            continue
        dimension = dimension[mask]

        # Time average
        mask_time = time >= (
            np.min(time) + (1.0 - fraction) * (np.max(time) - np.min(time))
        )
        average_time = time[mask_time]
        average_boundaries = [
            np.count_nonzero(mask_time[:boundary]) for boundary in boundaries
        ]

        # Positive flux denotes a loss from modes below the cutoff.
        nonlinear_flux = -nonlinear[:, mask]
        nonlinear_flux_avg = post.avg(
            nonlinear_flux[mask_time],
            average_time,
            boundaries=average_boundaries,
            ignore_nan=True,
        )

        # Plot nonlinear flux
        ax.plot(
            dimension,
            nonlinear_flux_avg,
            label=sim_label,
            linewidth=1.5,
            color=sim_color,
            linestyle="solid",
        )

        # Plot budget terms if required
        if args.budget:
            forcing = post.load_netcdf_variable(
                nc_path,
                variables["forcing"],
                groups=groups,
            )[0]
            viscous = post.load_netcdf_variable(
                nc_path,
                variables["viscosity"],
                groups=groups,
            )[0]
            hyperdissipation = post.load_netcdf_variable(
                nc_path,
                variables["hyperdissipation"],
                groups=groups,
            )[0]

            if args.invariant == "enstrophy":
                linear = post.load_netcdf_variable(
                    nc_path, f"{rate}_linear", groups=groups
                )[0]
                linear_avg = post.avg(
                    linear[mask_time][:, mask],
                    average_time,
                    boundaries=average_boundaries,
                    ignore_nan=True,
                )
                ax.plot(
                    dimension,
                    linear_avg,
                    label=f"{sim_label} linear source",
                    linewidth=1.5,
                    color=sim_color,
                    linestyle="dotted",
                )

            forcing_flux = forcing[:, -1, None] - forcing[:, mask]
            dissipation_flux = -(viscous[:, mask] + hyperdissipation[:, mask])
            forcing_flux_avg = post.avg(
                forcing_flux[mask_time],
                average_time,
                boundaries=average_boundaries,
                ignore_nan=True,
            )
            dissipation_flux_avg = post.avg(
                dissipation_flux[mask_time],
                average_time,
                boundaries=average_boundaries,
                ignore_nan=True,
            )

            ax.plot(
                dimension,
                forcing_flux_avg,
                label=None,
                linewidth=1.5,
                color=sim_color,
                linestyle="dashed",
            )
            ax.plot(
                dimension,
                dissipation_flux_avg,
                label=None,
                linewidth=1.5,
                color=sim_color,
                linestyle="dashed",
            )

        # Plot nonlinear flux evolution over time
        if args.time:
            # Initialise individual plot
            fig_time, ax_time = plt.subplots(1, 1, layout="constrained")
            fig_name_time = (
                f"{args.invariant}_fluxes_vs_{dimension_name}_time_{sim_label}"
            )
            fig_time.canvas.manager.set_window_title(fig_name_time)

            # Get data in specified plotting window
            time_plot = time[mask_time]
            nonlinear_flux_plot = nonlinear_flux[mask_time]

            # Downsample data to prevent overcrowding
            count = min(50, len(time_plot))
            time_indices = np.linspace(
                0, len(time_plot), count, endpoint=False, dtype=int
            )

            # Set colormap
            norm = plt.Normalize(vmin=np.min(time_plot), vmax=np.max(time_plot))
            cmap = plt.cm.rainbow

            # Iterate and plot
            for it in time_indices:
                ax_time.plot(
                    dimension,
                    nonlinear_flux_plot[it],
                    linewidth=1.0,
                    color=cmap(norm(time_plot[it])),
                )

            # Plot time average
            ax_time.plot(
                dimension,
                nonlinear_flux_avg,
                linewidth=2.0,
                color="black",
                linestyle="solid",
            )

            # Setting plot options
            colorbar = fig_time.colorbar(
                plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                ax=ax_time,
            )
            colorbar.set_label("Time")

            ax_time.axhline(0.0, color="grey", linestyle="solid", linewidth=1.0)
            ax_time.set_xlabel(wavenumber_label)
            ax_time.set_ylabel(flux_label)
            ax_time.set_xscale("log")
            ax_time.set_box_aspect(0.5)

            # Save figure if required
            post.save(
                fig_time,
                name=fig_name_time,
                suffix="png",
                save_kwargs={"dpi": 300},
            )

    if not ax.has_data():
        plt.close(fig)
        return

    # Setting plot options
    ax.axhline(0.0, color="grey", linestyle="solid", linewidth=1.0)
    ax.set_xlabel(wavenumber_label)
    ax.set_ylabel(flux_label)
    ax.set_xscale("log")
    ax.set_box_aspect(0.5)
    ax.legend()

    # Save figure if required
    fig_name = f"{args.invariant}_fluxes_vs_{dimension_name}"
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
            "Plot cumulative invariant transfers in wavenumber space."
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
        help="Spectral dimension to plot. Default is kperp.",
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

    parser.add_argument(
        "--time",
        "-t",
        action="store_true",
        default=False,
        help=(
            "Additionally plot nonlinear transfers over the time interval "
            "used for the time-averaging."
        ),
    )

    parser.add_argument(
        "--budget",
        "-b",
        action="store_true",
        default=False,
        help="Plot forcing above the cutoff and dissipation below it.",
    )

    args = parser.parse_args()

    post = FlucsPostProcessing(
        io_paths=args.io_path,
        save_directory=args.save_directory,
        output_files=["output.fluxes.nc"],
        constraint="none",
    )

    if args.list:
        post.list_netcdf_variables()
        raise SystemExit

    plot_invariants_fluxes(post, args)
