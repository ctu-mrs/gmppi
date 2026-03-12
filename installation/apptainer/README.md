# GMPPI Controller Apptainer Deployment

This guide covers how to set up, build, and run `gmppi-controller` using MRS Apptainer.

## Prerequisites
- **Docker Setup**: Ensure you have successfully followed the [Docker Installation Guide](../docker/README.md) and built the Docker image `gmppi_docker:latest` before proceeding.

## Installation

### 1. Clone `mrs_apptainer`
First, clone the official `mrs_apptainer` repository into your workspace (the default expectation is that you clone in `~/git`):

```bash
cd ~/git
git clone https://github.com/ctu-mrs/mrs_apptainer
```

### 2. Copy the Custom Recipe
Copy the provided Apptainer recipe (`recipe.def`) into the cloned `mrs_apptainer` repository so that it builds using your locally built Docker image:

```bash
cp ~/git/gmppi-controller/installation/apptainer/recipe.def ~/git/mrs_apptainer/recipes/stable_from_docker/recipe.def
```

### 3. Create Overlay
Run the overlay creation script:

```bash
cd ~/git/mrs_apptainer/scripts
./create_overlay.sh
```

### 4. Copy the Custom Wrapper
Copy the `wrapper.sh` script (which configures the Apptainer runtime, including Nvidia support and overlays) into the root of `mrs_apptainer`:

```bash
cp ~/git/gmppi-controller/installation/apptainer/wrapper.sh ~/git/mrs_apptainer/
```

### 5. Build the Apptainer Image
Now, build the Apptainer `.sif` image:

```bash
cd ~/git/mrs_apptainer/recipes/stable_from_docker
./build.sh
```

---

## Running the Simulation

### 1. Start the Wrapper
Start the Apptainer container by running the `wrapper.sh` script with elevated privileges:

```bash
cd ~/git/mrs_apptainer
sudo ./wrapper.sh
```

### 2. Configure the Environment
Once inside the MRS Apptainer shell, configure your environment variables by adding the workspace path and CUDA libraries to `~/.bashrc` and sourcing:

```bash
echo "source /home/gmppi_ws/devel/setup.bash" >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH}' >> ~/.bashrc
source ~/.bashrc
```
*(Note: This only needs to be done on the first run.)*

### 3. Start the Example Simulation
Navigate to the GMPPI tmux directory and launch the example drone simulation:

```bash
roscd && cd ../src/packages/a300_gazebo_resources/tmux/gazebo_sim && ./start.sh
```

---

## Troubleshooting

- **CUDA Errors**: If you get CUDA errors, try restarting your PC.
- **Drone fails to take off**: If the arming call fails and the drone doesn't take off automatically, go to the bottom pane in window `5: takeoff` in `tmux` and re-run the last command manually.

