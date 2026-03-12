import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib as mpl

mpl.rcParams.update(
    {"text.usetex": True, "font.family": "courier", "font.size": 23, "font.weight": 1000}
)

CSV_FILE = sys.argv[1]
RESULT_PREFIX = sys.argv[2]

data = pd.read_csv(CSV_FILE, index_col="time")

data["v"] = np.sqrt(np.square(data[["vx", "vy", "vz"]]).sum(axis=1))
data["a"] = np.sqrt(np.square(data[["ax", "ay", "az"]]).sum(axis=1))

for id in ["px", "py", "pz"]:
    data[f"d{id}"] = data[f"{id}"] - data[f"{id}_des"]

data["error"] = np.sqrt(np.square(data[["dpx", "dpy", "dpz"]]).sum(axis=1))

figsize = (8, 4)
fig = plt.figure(num=None, figsize=figsize, dpi=120, facecolor="w", edgecolor="k")

ax = fig.add_subplot(111, projection="3d")
ax.set_xlabel("x [m]", labelpad=17)
ax.set_ylabel("y [m]", labelpad=14)
ax.set_zlabel("z [m]")
# ax.set_zlim([4.19, 5.81])
# ax.set_zticks(np.arange(4.2, 5.81, 0.8))

plt.plot(data["px_des"].to_numpy(), data["py_des"].to_numpy(), data["pz_des"].to_numpy(), lw=4, label="Tracker CMD")
plt.plot(data["px"].to_numpy(), data["py"].to_numpy(), data["pz"].to_numpy(), alpha=0.8, lw=1.5, label="Odometry UAV")

# plt.show()
print(f"Saving pdf to {RESULT_PREFIX}.pdf")
plt.savefig(f"{RESULT_PREFIX}.pdf")

with open(f"{RESULT_PREFIX}.txt",  mode="w") as f:
    f.write(f"Error:\t{data['error'].mean():.3f} \pm {data['error'].std():.3f}\n")
    f.write(f"v_max: {data['v'].max():.3f}\ta_max: {data['a'].max():.3f}\n")
