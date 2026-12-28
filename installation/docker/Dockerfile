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

# --------------- Fix: RealSense depth plugin ---------------
# mrs_gazebo_common_resources (since commit "small change to enable workaround...",
# 2025-11-05) leaves `maxRange` uninitialized when the camera runs in ideal
# (non-realistic) mode, yet still zeroes every pixel with depth >= maxRange.
# Result: /uav56/front_rgbd/aligned_depth_to_color/image_raw is all zeros and
# GMPPI flies blind into trees. We build a patched copy of the exact installed
# version into the workspace; devel/lib precedes /opt/ros/noetic/lib in
# LD_LIBRARY_PATH, so Gazebo loads the patched plugin. A large default restores
# the pre-2025 ideal-mode behaviour (range limited only by the uint16 mm cap).
ARG MRS_GCR_SHA=5ee221fb438515d428abb35f896176b6ef14a874
RUN git init /home/${WORKSPACE_NAME}/src/mrs_gazebo_common_resources && \
    cd /home/${WORKSPACE_NAME}/src/mrs_gazebo_common_resources && \
    git remote add origin https://github.com/ctu-mrs/mrs_gazebo_common_resources.git && \
    git fetch --depth 1 origin ${MRS_GCR_SHA} && git checkout FETCH_HEAD && \
    sed -i -E 's/^(\s*)float(\s+)maxRange;/\1float\2maxRange = 1e9f;/' src/sensor_and_model_plugins/realsense_plugin.cpp && \
    grep -q 'maxRange = 1e9f;' src/sensor_and_model_plugins/realsense_plugin.cpp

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

# Make Gazebo actually load the patched RealSense plugin. Gazebo resolves plugins via
# gazebo_ros-exported plugin paths whose order is not deterministic, so it may still
# pick /opt/ros/noetic/lib. Replace the system copy (same source version, same ABI)
# with the patched build and keep the original as .orig.
RUN cp /opt/ros/noetic/lib/libMrsGazeboCommonResources_RealsensePlugin.so \
       /opt/ros/noetic/lib/libMrsGazeboCommonResources_RealsensePlugin.so.orig && \
    cp /home/${WORKSPACE_NAME}/devel/.private/mrs_gazebo_common_resources/lib/libMrsGazeboCommonResources_RealsensePlugin.so \
       /opt/ros/noetic/lib/libMrsGazeboCommonResources_RealsensePlugin.so

# --------------- Finalize ---------------

# Prevent EOL popup
ARG DISABLE_ROS1_EOL_WARNINGS=1
ENV DISABLE_ROS1_EOL_WARNINGS=${DISABLE_ROS1_EOL_WARNINGS}

# Start the simulation when opening the container by default
CMD ["/bin/bash", "-c", "/ros_entrypoint.sh && /home/${WORKSPACE_NAME}/src/packages/a300_gazebo_resources/tmux/gazebo_sim/start.sh"]

