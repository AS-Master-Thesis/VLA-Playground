#!/usr/bin/env bash

set -Eeuo pipefail

# Setting up the environment and paths

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

cd "$PROJECT_ROOT" || exit 1

# Set the model checkpoint

# export G1_CHECKPOINT="$MODELS_DIR/checkpoint-5000"
export G1_CHECKPOINT="$MODELS_DIR/checkpoint-20000"

echo "Starting G1 LocoManip Evaluation..."

# Build and start containers
docker compose build

docker compose up -d --wait gr00t

echo "GR00T server is ready."

docker compose run --rm --no-deps arena

# Open separaete terminal windows

gnome-terminal -- bash -c "docker exec -it g1-arena bash; exec bash"
gnome-terminal -- bash -c "docker exec -it g1-gr00t bash; exec bash"

echo "Evaluation finished."

# Clean up

docker compose down

echo "All containers stopped."
