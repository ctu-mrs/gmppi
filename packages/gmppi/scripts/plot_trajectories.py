import pathlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib as mpl

mpl.rcParams.update(
    {"text.usetex": True, "font.family": "Computer Modern Serif", "font.size": 23}
)

path = pathlib.Path(__file__).parent.resolve()

t = ["eight_8ms", "circle_15_8", "circle_slanted", "line"]
s = [" ", ",", ",", ","]

for trajectory_file, sep in zip(t, s):
    trajectory_path = path.joinpath(
        f"../../mrs_uav_trajectory_loader/sample_trajectories/{trajectory_file}.txt"
    ).resolve()

    df = pd.read_csv(trajectory_path, sep=sep, names=["x", "y", "z", "heading"])
    print(df)

    figsize = (8, 4)
    fig = plt.figure(num=None, figsize=figsize, dpi=120, facecolor="w", edgecolor="k")

    ax = fig.add_subplot(111, projection="3d")
    ax.plot(df["x"].to_numpy(), df["y"].to_numpy(), df["z"].to_numpy(), lw=4)
    ax.set_xlabel("x [m]", labelpad=17)
    ax.set_ylabel("y [m]", labelpad=14)
    ax.set_zlabel("z [m]")
    ax.set_zlim([4.19, 5.81])
    ax.set_zticks(np.arange(4.2, 5.81, 0.8))

    # plt.show()
    plt.savefig(f"{trajectory_file}.pdf")
