# Use the MRS UAV System the base image
FROM ctumrs/mrs_uav_system:latest

# --------------- Workspace ---------------

ARG CUDA_VERSION
ARG WORKSPACE_NAME=gmppi_ws
ENV WORKSPACE_NAME=${WORKSPACE_NAME}

# --------------- NVIDIA ---------------

# 1. Install CUDA Toolkit
RUN apt-get update && apt-get install -y --no-install-recommends wget gnupg2 ca-certificates && \
    wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-keyring_1.1-1_all.deb && \
    dpkg -i cuda-keyring_1.1-1_all.deb && \
    apt-get update && \
    apt-get install -y cuda-toolkit-${CUDA_VERSION} && \
    rm cuda-keyring_1.1-1_all.deb && \
    rm -rf /var/lib/apt/lists/*

# 2. Add CUDA to the system path so nvcc and other tools are accessible
ENV PATH=/usr/local/cuda/bin:${PATH}

# 3. Add CUDA to the library path so other libraries can find CUDA libraries
ARG LD_LIBRARY_PATH
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH}

# --------------- Workspace ---------------

RUN echo source /opt/ros/noetic/setup.bash >> ~/.bashrc && \
    mkdir -p /home/${WORKSPACE_NAME}/src

# Get the repo in the container
# Note: This requires build_docker.sh to be used in order
# for the command to be called from the root of the repo!
WORKDIR /home/${WORKSPACE_NAME}/src
COPY . .

# Building the workspace
WORKDIR /home/${WORKSPACE_NAME}
RUN catkin config -DCMAKE_BUILD_TYPE=Release && \
    DEBIAN_FRONTEND=noninteractive rosdep install --from-paths /home/${WORKSPACE_NAME}/src --ignore-src -r -y && \
    . /opt/ros/noetic/setup.sh && catkin build && \
    echo "source /home/${WORKSPACE_NAME}/devel/setup.bash" >> /root/.bashrc

# --------------- Finalize ---------------

# Prevent EOL popup
ARG DISABLE_ROS1_EOL_WARNINGS=1
ENV DISABLE_ROS1_EOL_WARNINGS=${DISABLE_ROS1_EOL_WARNINGS}

# Start the simulation when opening the container by default
CMD ["/bin/bash", "-c", "/ros_entrypoint.sh && /home/${WORKSPACE_NAME}/src/packages/a300_gazebo_resources/tmux/gazebo_sim/start.sh"]

