#!/bin/sh

# 1. Find the absolute path to the directory this script is inside
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

# 2. Find the repository root (two levels up from installation/docker)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)

# 3. Detect CUDA version from host
CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}')

# convert "." to "-" for Docker build argument
CUDA_PKG_VERSION=$(echo "$CUDA_VERSION" | tr '.' '-')

echo "Detected CUDA $CUDA_VERSION"

# Fetch available CUDA toolkit versions for Ubuntu 20.04
AVAILABLE_CUDA=$(curl -s "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/Packages" | grep -o 'Package: cuda-toolkit-[0-9]\+-[0-9]\+' | sed 's/Package: cuda-toolkit-//' | sort -V | uniq)

if [ -z "$AVAILABLE_CUDA" ]; then
    echo "Warning: Could not fetch available CUDA versions. Proceeding with host version."
elif echo "$AVAILABLE_CUDA" | grep -qx "$CUDA_PKG_VERSION"; then
    echo "CUDA toolkit for version $CUDA_VERSION is available."
else
    echo "CUDA toolkit for version $CUDA_VERSION is not available in the Ubuntu 20.04 repository."
    NEWEST_CUDA=$(echo "$AVAILABLE_CUDA" | tail -n 1)
    echo "Falling back to the newest available version: $(echo "$NEWEST_CUDA" | tr '-' '.')"
    CUDA_PKG_VERSION=$NEWEST_CUDA
fi

echo "Building Docker image from context: $REPO_ROOT"

# 4. Run the build command using absolute paths
# -f points directly to the Dockerfile next to this script
# The final argument sets the build context to the repo root
docker build \
  --build-arg CUDA_VERSION=$CUDA_PKG_VERSION \
  -f "$SCRIPT_DIR/Dockerfile" \
  -t gmppi_docker:latest \
  "$REPO_ROOT"
