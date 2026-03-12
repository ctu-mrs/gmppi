# GMPPI Controller Docker Deployment

This guide covers how to build, and run the `gmppi-controller` demo using Docker.

## Requirements

Before starting, ensure your system meets the following requirements:
- **Docker**: Installed using official instructions and configured such that the current user is in the `docker` group.
- **Nvidia GPU**: At least one Nvidia GPU and drivers installed on the host machine.
- **Free space**: The Docker image takes up approximately **25GB** of disk space.

## Installation

### 1. Setup NVIDIA Container Toolkit
Follow the [official installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), **then** run the following commands:

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl daemon-reload
sudo systemctl restart docker
```

### 2. Build the Docker Image
Navigate to `installation/docker` and build the Docker image using the provided script:

```bash
cd installation/docker
./build_docker.sh
```

---

## Running the Simulation

### 1. Start the Container
Start the docker container and launch the simulation environment:

```bash
./start_docker.sh
```

### 2. Commanding the Drone
Once the simulation is running and the drone has taken off, you can use the provided Python script to fly to specific coordinates in the forest map.
Switch to the `goto` pane in `tmux` and run the included script:

```bash
# Usage: ./fly_to.py <X> <Y> <Z>
./fly_to.py 0.0 0.0 2.0
```

---

## Troubleshooting

- **CUDA Errors**: If you get CUDA errors, try restarting your PC.
- **Drone fails to take off**: If the arming call fails and the drone doesn't take off automatically, go to the bottom pane in window `5: takeoff` in `tmux` and re-run the last command manually.
