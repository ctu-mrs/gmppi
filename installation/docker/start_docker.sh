xhost +local:root

workspace_dir=$HOME/gmppi_ws
docker run -it \
  --name gmppi-contain \
  --rm \
  --gpus driver=nvidia,count=1 \
  --env="DISPLAY" \
  --env="QT_X11_NO_MITSHM=1" \
  --env="NVIDIA_DRIVER_CAPABILITIES=all" \
  --volume="/tmp/.X11-unix:/tmp/.X11-unix:rw" \
  -v $workspace_dir:/root/gmppi_ws \
  --privileged \
  gmppi_docker:latest

xhost -local:root
