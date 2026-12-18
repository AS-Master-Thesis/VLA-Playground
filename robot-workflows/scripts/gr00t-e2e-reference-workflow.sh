#!/usr/bin/env bash

set -e

# Setting up the environment and paths

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"
WORKFLOW_ROOT="$PROJECT_ROOT/robot-workflows/GR00T-E2E-Reference-Workflow"

cd "$WORKFLOW_ROOT" || exit 1

export ISAAC_GR00T_ROOT="$PROJECT_ROOT/external/Isaac-GR00T"
export ARENA_ROOT="$(./tools/fetch_arena_checkout.sh)"


# Verifying the checkout

uv run --frozen --no-sync ./tools/check_arena_pin.py \
	--arena-root "$ARENA_ROOT"



# Set the model checkpoint

# export G1_CHECKPOINT="$WORKFLOW_ROOT/outputs/g1/published-checkpoint"
# export G1_CHECKPOINT_SOURCE=published

# export G1_CHECKPOINT="$WORKFLOW_ROOT/outputs/g1/training/checkpoint-5000"
# export G1_CHECKPOINT_SOURCE=trained

export G1_CHECKPOINT="$WORKFLOW_ROOT/outputs/g1/training/checkpoint-20000"
export G1_CHECKPOINT_SOURCE=trained


# Preflight checks to ensure versions, checkouts and observation/action format validation

./tools/launch_gr00t_server.sh \
	--arena-root "${ARENA_ROOT}" \
	--gr00t-root "${ISAAC_GR00T_ROOT}" \
	--model-path "${G1_CHECKPOINT}" \
	--checkpoint-source "${G1_CHECKPOINT_SOURCE}" \
	--check

echo "All setup and preflight checks completed successfully!"


# Starting the policy server

CMD_LAUNCH_SERVER="PYTHONUNBUFFERED=1 ./tools/launch_gr00t_server.sh \
	--arena-root "${ARENA_ROOT}" \
	--gr00t-root "${ISAAC_GR00T_ROOT}" \
	--model-path "${G1_CHECKPOINT}" \
	--checkpoint-source "${G1_CHECKPOINT_SOURCE}" \
	--device cuda \
	--host 127.0.0.1 \
	--port 5555"


# Launching the evaluation script 

CMD_LAUNCH_POLICY_EVAL="OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=y \
	./tools/launch_gr00t_eval.sh \
	--arena-root "${ARENA_ROOT}" \
	--gr00t-root "${ISAAC_GR00T_ROOT}" \
	--viz kit \
	--remote_host 127.0.0.1 \
	--remote_port 5555 \
	--num_episodes 10 \
	--output_base_dir outputs/g1/evaluation"


LOG_FILE=$(mktemp)

eval "$CMD_LAUNCH_SERVER" 2>&1 | tee "$LOG_FILE" &
SERVER_PID=$!

echo "Waiting for GR00t server..."

# Wait until the server reports readiness

until grep -qi "Server is ready and listening on tcp://127.0.0.1:5555" "$LOG_FILE"; do
	if ! kill -0 "$SERVER_PID" 2>/dev/null; then
		echo "Server process exited unexpectedly"
		exit 1
	fi
	sleep 1
done

echo "GR00T server is ready!"


# Start evaluation with Arena visualization in second terminal
gnome-terminal -- bash -c "$CMD_LAUNCH_POLICY_EVAL; exec bash"

# Wait for server process (keeps main script alive)
wait "$SERVER_PID"
