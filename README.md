<div align="center">
    <h2>Geometric Model Predictive Path Integral for Agile UAV Control with Online Collision Avoidance</h2>
    <p><i>Fork of <a href="https://github.com/ctu-mrs/gmppi">ctu-mrs/gmppi</a> with a working Docker setup</i></p>
    <a href='https://ieeexplore.ieee.org/abstract/document/11417433'><img src='.misc/arXiv-gmppi.svg' alt='paper'></a>
    <a href='https://youtu.be/HEo4MQNX6xc?si=cxWlYuL3HKGSVCiY'><img src='.misc/youtube.svg' alt='video'></a>
</div>

This repository is a fork of the official implementation of **GMPPI** by Pavel Pochobradský, Ondřej Procházka, Robert Pěnička, Vojtěch Vonásek and Martin Saska ([MRS group, CTU in Prague](https://mrs.fel.cvut.cz/)). All credit for the method and code goes to the original authors.

**What this fork changes:** the upstream Docker image currently builds a simulator in which the UAV's depth camera publishes only zeros, so GMPPI cannot see any obstacles and flies straight into trees. This fork patches that (see [What was fixed](#what-was-fixed)). Everything else is unchanged.

---

## Layout

```
gmppi/
├── installation/
│   ├── docker/                      Dockerfile (with the depth fix), build_docker.sh, start_docker.sh
│   └── apptainer/                   upstream Apptainer recipe (not tested in this fork)
└── packages/
    ├── gmppi/                       the controller (ROS package gmppi_controller)
    │   ├── src/                     gmppi_controller.cpp (MRS controller plugin), gmppi_cuda.cu (GPU sampling)
    │   ├── include/                 headers, incl. config.hpp
    │   ├── cfg/                     config.yaml, config.npz, camera_params.py, generate_config*.py
    │   ├── launch/                  rviz.launch, disparity_to_depth.launch
    │   ├── rviz/                    interface.rviz
    │   ├── scripts/                 bag/CSV processing and plotting tools
    │   └── plugins.xml              registers gmppi_controller/GMPPIController
    └── a300_gazebo_resources/       simulation setup
        ├── worlds/                  forest.world, grass_plane.world
        ├── models/, ROMFS/          A300 UAV model and PX4 airframe files
        ├── config/mrs_uav_system/   a300.yaml (MRS platform config)
        ├── launch/, scripts/        tree republisher for RViz
        └── tmux/gazebo_sim/         session.yml, start.sh, kill.sh, fly_to.py, config/
```

The tmux session started by `start_docker.sh` (defined in `packages/a300_gazebo_resources/tmux/gazebo_sim/session.yml`) has these windows. Switch with **Ctrl+a** then the number:

| # | Window | Runs |
|---|---|---|
| 0 | `roscore` | ROS master |
| 1 | `gazebo` | Gazebo (headless) with the forest world, spawns `uav56` |
| 2 | `status` | MRS status display (shown first) |
| 3 | `hw_api` | PX4 hardware API |
| 4 | `core` | MRS UAV core (control/estimation managers, loads GMPPI) |
| 5 | `takeoff` | automatic start, switch to `GMPPIController`, arming + offboard |
| 6 | `goto` | your shell for `./fly_to.py <X> <Y> <Z>` |
| 7 | `rviz` | RViz windows (GMPPI interface, UAV model, trees) |

---

## Requirements

| | |
|---|---|
| **OS** | Linux (tested on Ubuntu with an X11 desktop session) |
| **GPU** | NVIDIA GPU with drivers installed (tested: RTX 2080 Ti, driver 580) |
| **Docker** | Installed from the [official instructions](https://docs.docker.com/engine/install/) |
| **NVIDIA Container Toolkit** | [Install guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) |
| **Disk space** | ~25 GB for the image |

Check that the GPU is visible on the host:

```bash
nvidia-smi
```

---

## Installation

### 1. Let your user run Docker

```bash
sudo usermod -aG docker $USER
```

**Reboot** afterwards. Logging out is often not enough on Ubuntu (VS Code, GNOME Terminal and running containers can keep the old session alive). Check:

```bash
groups            # should list "docker"
docker images     # should work without "permission denied"
```

### 2. Configure Docker for the NVIDIA runtime

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl daemon-reload
sudo systemctl restart docker
```

### 3. Clone and build

```bash
git clone https://github.com/JavierDustin/gmppi.git
cd gmppi
git checkout fix/realsense-depth
cd installation/docker
./build_docker.sh
```

The first build takes a while: it pulls the MRS UAV System image, installs the CUDA toolkit and compiles the workspace. The script detects your driver's CUDA version. If that version isn't packaged for Ubuntu 20.04 (for example CUDA 13.0), it falls back to the newest available toolkit (12.9), which works with newer drivers.

You only need to rebuild after changing files in this repository; the image survives reboots.

---

## Running the simulation

### 1. Start

```bash
cd installation/docker
./start_docker.sh
```

This opens a **tmux** session inside the container that starts, in order: roscore, Gazebo (headless) with the forest world, the UAV with PX4, the MRS UAV System, automatic takeoff, a switch to `GMPPIController`, and several RViz windows.

Give it 30–60 seconds. You know it's ready when:
- the `status` window (shown first) shows `GMPPIController` instead of `NO_CONTROLLER`
- the RViz windows open on your desktop, showing the trees, the UAV and the sampled trajectories

Gazebo runs without its own window. To see the 3D Gazebo view too, run in a second terminal:

```bash
docker exec -it gmppi-contain bash -c "source /opt/ros/noetic/setup.bash && gzclient"
```

### 2. Fly

Switch to the `goto` window (**Ctrl+a**, then **6**, or click `6:goto` in the bottom bar) and run:

```bash
./fly_to.py <X> <Y> <Z>
# e.g.
./fly_to.py 50.0 70.0 2.0
```

The UAV turns toward the goal, then flies there while GMPPI avoids the trees using the front depth camera.

> **Note:** if the goal lands right next to a tree trunk (within ~1 m), the UAV will hit that tree when it arrives. Just restart the simulation and pick another goal.

<details>
<summary>Optional: check a goal before flying it</summary>

Run from the repo root on the host; aim for at least 2 m:

```bash
python3 -c "
import re,math,sys
gx,gy=map(float,sys.argv[1:3]); s=open('packages/a300_gazebo_resources/worlds/forest.world').read()
t=[(float(p[-1].split()[0]),float(p[-1].split()[1])) for b in re.findall(r\"<model name='tree_[^']+'>(.*?)</model>\",s,re.S) for p in [re.findall(r'<pose[^>]*>([^<]+)</pose>',b)]]
print('nearest tree: %.2f m' % min(math.hypot(x-gx,y-gy) for x,y in t))" 25 34
```

</details>

### 3. Stop

From any terminal:

```bash
docker rm -f gmppi-contain
```

After a crash the UAV can't recover, so stop and start again.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `permission denied while trying to connect to the docker API` | Your user isn't in the `docker` group yet in this session. Reboot (see Installation step 1). Temporary workaround: run `newgrp docker` in the terminal first. |
| `The container name "/gmppi-contain" is already in use` | An old container is still running. `docker rm -f gmppi-contain`, then start again. |
| Gazebo crashes (`Segmentation fault`, `Can't open display`, `Authorization required`) and the status window waits forever on `/uav56/hw_api/connected` | The container can't access your X display. Run `xhost +local:root` on the host and restart. **Run only one copy of `start_docker.sh` at a time**: when any copy exits it runs `xhost -local:root`, which blocks the display for every container. |
| `CUDA err: unknown error` / `INCORRECT GPU FOR THREAD CONFIGURED!`, status shows `NO_CONTROLLER`, no takeoff | The GPU driver is in a faulted state, typically after suspend/resume. Check with `journalctl -k -b \| grep Xid`. An `Xid 154 ... Node Reboot Required` means you must **reboot**. |
| Takeoff doesn't happen even though everything else is up | Go to tmux window `5:takeoff` and re-run the last command in the bottom pane (arming/offboard). |
| UAV flies straight into the first tree | The depth camera is blind. Make sure you built this fork's `fix/realsense-depth` branch; see below. |

---

## What was fixed

GMPPI detects obstacles from the front depth camera topic `/uav56/front_rgbd/aligned_depth_to_color/image_raw`. In the upstream image that topic is **100% zeros**, even though Gazebo renders correct depth.

The cause is in the MRS simulator plugin `mrs_gazebo_common_resources` (`realsense_plugin.cpp`). Since a November 2025 change, `maxRange` is only read when the camera is in "realistic" mode. This UAV uses ideal mode, where `maxRange` is left uninitialized, but the plugin still drops every pixel with `depth >= maxRange`. The result is a blank depth image.

The fix is in [installation/docker/Dockerfile](installation/docker/Dockerfile). It:

1. builds the exact installed plugin version (commit `5ee221f`) from source, with `maxRange` defaulting to `1e9` (restoring the earlier ideal-mode behaviour, where range is limited only by the 16-bit millimetre encoding), and
2. installs it over the system copy in `/opt/ros/noetic/lib`, keeping the original as `.orig`. This is needed because Gazebo's plugin search order isn't fixed.

After the fix the depth image is valid (in a test hover: 75% valid pixels, 3.95–65 m; the rest is sky).

---

## Citation

If you use GMPPI in your research, please cite the original paper:

```bibtex
@article{pochobradsky2026geometric,
  title={Geometric model predictive path integral for agile uav control with online collision avoidance},
  author={Pochobradsk{\`y}, Pavel and Proch{\'a}zka, Ond{\v{r}}ej and P{\v{e}}ni{\v{c}}ka, Robert and Von{\'a}sek, Vojt{\v{e}}ch and Saska, Martin},
  journal={IEEE Robotics and Automation Letters},
  year={2026},
  publisher={IEEE}
}
```

The simulation in the paper's video used the [MRS UAV FlightForge Simulator](https://github.com/ctu-mrs/mrs_uav_flightforge_simulator). This repository's example uses Gazebo.

For questions about the method itself, contact the original authors via the [upstream repository](https://github.com/ctu-mrs/gmppi). Licensed under the terms in [LICENSE](LICENSE).
