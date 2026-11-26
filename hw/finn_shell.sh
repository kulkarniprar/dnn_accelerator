#!/usr/bin/env bash
# Start the FINN container with the project mounted at the SAME absolute path,
# so every path in scripts, logs and reports is valid both inside and outside Docker.
#
#   bash ~/Projects/dnn_accelerator/hw/finn_shell.sh            # interactive shell
#   bash ~/Projects/dnn_accelerator/hw/finn_shell.sh quicktest  # any run-docker.sh mode
#
# Override locations with FINN_ROOT_HOST=... PROJ=...
set -euo pipefail
PROJ="${PROJ:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
FINN_ROOT_HOST="${FINN_ROOT_HOST:-$PROJ/third_party/finn}"

[ -x "$FINN_ROOT_HOST/run-docker.sh" ] || { echo "FINN not found at $FINN_ROOT_HOST"; exit 2; }
export FINN_DOCKER_EXTRA="${FINN_DOCKER_EXTRA:-} -v $PROJ:$PROJ -e PROJ=$PROJ"
# Vivado/Vitis + host build directory
export FINN_XILINX_PATH=/tools/Xilinx
export FINN_XILINX_VERSION=2024.2
export FINN_HOST_BUILD_DIR=$HOME/finn_builds
printf "FINN     %s\nProject  %s (same path inside the container)\nVivado   %s/Vivado/%s\nBuilds   %s\n" \
  "$FINN_ROOT_HOST" "$PROJ" "$FINN_XILINX_PATH" "$FINN_XILINX_VERSION" "$FINN_HOST_BUILD_DIR"
cd "$FINN_ROOT_HOST"
exec ./run-docker.sh "$@"
