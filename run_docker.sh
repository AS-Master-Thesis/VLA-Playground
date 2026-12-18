#!/bin/bash

# Default values, change to your convenience
NAME=""
IMG=""
WORKSPACE_DIR=""
WORKSPACE_NAME="workspace"
ROS_DOMAIN_ID=0
USE_GPU=true


# Colors for output
ORANGE='\033[0;93m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Function to print usage
print_usage() {
    echo -e "${BLUE}Usage:${NC} $0 -n ${GREEN}NAME${NC} -i ${GREEN}IMG${NC} [-d ${GREEN}WORKSPACE_DIR${NC}] [-w ${GREEN}WORKSPACE_NAME${NC}] [-r ${GREEN}DOMAIN_ID${NC}] [-g]"
    echo -e "  ${GREEN}-n${NC} ${ORANGE}NAME${NC}             ${BLUE}Name of the container${NC}"
    echo -e "  ${GREEN}-i${NC} ${ORANGE}IMG${NC}              ${BLUE}Name of the image${NC}"
    echo -e "  ${GREEN}-d${NC} ${ORANGE}WORKSPACE_DIR${NC}    ${BLUE}Directory of your codes/ws${NC}"
    echo -e "  ${GREEN}-w${NC} ${ORANGE}WORKSPACE_NAME${NC}   ${BLUE}Name of workspace to be used in container (defaults to 'workspace')${NC}"
    echo -e "  ${GREEN}-r${NC} ${ORANGE}DOMAIN_ID${NC}        ${BLUE}ROS_DOMAIN_ID for network isolation (default: 0)${NC}"
    echo -e "  ${GREEN}-g${NC}                  ${BLUE}Enable NVIDIA/GPU options (default: disabled)${NC}"
    echo -e "  ${GREEN}-h${NC}                  ${BLUE}Display this help message${NC}"
    echo -e "  ${GREEN}Example:${NC}"
    echo -e "  ${ORANGE}$0 -n ros2_control -i unitree_ros2:tuw -d ~/projects/ws_tuw_g1 -w ~/ws${NC}"
    echo -e "  ${GREEN}Example with custom domain ID and GPU:${NC}"
    echo -e "  ${ORANGE}$0 -n ros2_control -i unitree_ros2:tuw -d ~/projects/ws_tuw_g1 -w ~/ws -r 42 -g${NC}"
}

# Parse options
while getopts ':n:i:d:w:r:gh' flag; do
    case "${flag}" in
        n) NAME="${OPTARG}" ;;
        i) IMG="${OPTARG}" ;;
        d) WORKSPACE_DIR="${OPTARG}" ;;
        w) WORKSPACE_NAME="${OPTARG}" ;;
        r) ROS_DOMAIN_ID="${OPTARG}" ;;
        g) USE_GPU=true ;;
        h) print_usage
           exit 0 ;;
        :) echo -e "${RED}ERROR!${NC} ${ORANGE}Option -${OPTARG} requires an argument.${NC}" >&2
           print_usage
           exit 1 ;;
        *) echo -e "${RED}ERROR!${NC} ${ORANGE}Invalid option -${OPTARG}.${NC}" >&2
           print_usage
           exit 1 ;;
    esac
done

# Check for mandatory arguments
MISSING_VALS=false
if [ -z "$NAME" ]; then
    echo -e "${RED}ERROR!${NC} ${ORANGE}Missing container name!${NC}"
    MISSING_VALS=true
fi

if [ -z "$IMG" ]; then
    echo -e "${RED}ERROR!${NC} ${ORANGE}Missing valid docker image to run!${NC}"
    MISSING_VALS=true
fi

if $MISSING_VALS; then
    print_usage
    exit 1
fi

# Workspace mount
OPTIONAL_ARGS=()
if [ -n "$WORKSPACE_DIR" ]; then
    OPTIONAL_ARGS+=("-v ${WORKSPACE_DIR}/:/${WORKSPACE_NAME}/")
    # OPTIONAL_ARGS+=("-v ${WORKSPACE_DIR}/libtorch:/${WORKSPACE_NAME}/libtorch:ro")
    OPTIONAL_ARGS+=("--workdir /${WORKSPACE_NAME}")
fi

# Print configuration
echo -e "${BLUE}Starting container with the following configuration:${NC}"
echo -e "  ${GREEN}Name:${NC} ${ORANGE}$NAME${NC}"
echo -e "  ${GREEN}Image:${NC} ${ORANGE}$IMG${NC}"
echo -e "  ${GREEN}ROS_DOMAIN_ID:${NC} ${ORANGE}$ROS_DOMAIN_ID${NC}"
if [ -n "$WORKSPACE_DIR" ]; then
    echo -e "  ${GREEN}Workspace:${NC} ${ORANGE}$WORKSPACE_DIR${NC} -> ${ORANGE}/${WORKSPACE_NAME}${NC}"
fi
echo

# Allow X server connections
xhost + > /dev/null 2>&1

# Grant USB access if sudo available (for real hardware)
if sudo -l &>/dev/null 2>&1; then
    sudo chmod o+rw /dev/ttyUSB* 2>/dev/null
fi

# GPU flags
GPU_ARGS=()
if $USE_GPU; then
    GPU_ARGS+=(--gpus all --runtime nvidia)
    GPU_ARGS+=(-e NVIDIA_DRIVER_CAPABILITIES=all)
    GPU_ARGS+=(-e NVIDIA_VISIBLE_DEVICES=all)
fi

# Run Docker container
docker container run -it --rm \
        "${GPU_ARGS[@]}" \
        --ipc=host --privileged --net=host \
        -e QT_X11_NO_MITSHM=1 \
        -e DISPLAY=${DISPLAY} \
        -e ROS_DOMAIN_ID=${ROS_DOMAIN_ID} \
        -e RCUTILS_COLORIZED_OUTPUT=1 \
        ${OPTIONAL_ARGS[@]} \
        -v /dev:/dev \
        -v /tmp/.X11-unix:/tmp/.X11-unix \
        -v ${HOME}/.ssh:/home/user/.ssh/ \
        -v ${HOME}/.Xauthority:/root/.Xauthority:rw \
        -v /etc/timezone:/etc/timezone:ro \
        -v /etc/localtime:/etc/localtime:ro \
        --name=${NAME} \
        ${IMG}

echo -e "${RED}Docker container closed successfully!${NC}"
