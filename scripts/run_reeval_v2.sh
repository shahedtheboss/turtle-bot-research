#!/usr/bin/env bash
# Study v2, deviation 5: repeat the FINAL evaluation of an existing run from its saved model_final.pth,
# with the same protocol and simulation settings as the main runs (run_slot_v2.sh), without training.
#
#   scripts/run_reeval_v2.sh SLOT RUN_NAME        e.g. scripts/run_reeval_v2.sh 1 w6_rainbow_s3
#
# Reads results_v2/RUN_NAME/RUN_NAME_model_final.pth; writes results_v2_reeval/RUN_NAME/ (final_eval CSV + meta).
# The original results_v2 files are never touched.
set -eo pipefail
if [ $# -ne 2 ]; then echo "usage: $0 SLOT RUN_NAME" >&2; exit 1; fi
SLOT=$1; RUN_NAME=$2
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
MODEL="results_v2/$RUN_NAME/${RUN_NAME}_model_final.pth"
[ -f "$MODEL" ] || { echo "no $MODEL" >&2; exit 1; }
WORLD=$(echo "$RUN_NAME" | sed -E 's/^w([0-9s]+)_.*/\1/')

# same environment as the main runs (run_slot_v2.sh + run_main_v2.sh settings)
export ROS_DOMAIN_ID=$((30 + SLOT)) ROS_LOCALHOST_ONLY=1
export GAZEBO_MASTER_URI="http://localhost:$((11345 + SLOT))"
export TURTLEBOT3_MODEL=burger DQN_SIM_TIME_STEP=1 V2_RTF_CAP="${V2_RTF_CAP:-3}"
export V2_CLOCK_HZ=200 DQN_SIM_POLL_S=0.005 DQN_DEVICE="${DQN_DEVICE:-cuda}"
source /opt/ros/humble/setup.bash
source "$REPO/install/setup.bash"
source "$HOME/pytorch-env/bin/activate"

OUT_DIR="$REPO/results_v2_reeval/$RUN_NAME"
mkdir -p "$OUT_DIR" "$REPO/log/slots"
GZ_LOG="$REPO/log/slots/${RUN_NAME}_reeval_gazebo.log"
stop_slot_gazebo() {
    for p in $(pgrep gzserver || true); do
        tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "GAZEBO_MASTER_URI=$GAZEBO_MASTER_URI" && kill -INT "$p" || true
    done
    for p in $(pgrep -f "robot_state_publisher" || true); do
        tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "ROS_DOMAIN_ID=$ROS_DOMAIN_ID" && kill -INT "$p" || true
    done
}
cleanup() { stop_slot_gazebo; sleep 5; stop_slot_gazebo; cp "$GZ_LOG" "$OUT_DIR/${RUN_NAME}_reeval_gazebo.log" 2>/dev/null || true; }
trap cleanup EXIT

printf '{"run_name": "%s", "world": "%s", "purpose": "deviation 5 re-evaluation", "model": "%s", "hostname": "%s", "git_commit": "%s", "start_time": "%s", "clock_hz": "%s", "sim_poll_s": "%s"}\n' \
    "$RUN_NAME" "$WORLD" "$MODEL" "$(hostname)" "$(git rev-parse --short HEAD)" "$(date '+%FT%T')" "$V2_CLOCK_HZ" "$DQN_SIM_POLL_S" \
    > "$OUT_DIR/${RUN_NAME}_reeval_meta.json"

setsid ros2 launch turtlebot3_gazebo turtlebot3_drl_v2.launch.py stage:="$WORLD" rtf_cap:="$V2_RTF_CAP" \
    clock_rate:="$V2_CLOCK_HZ" gui:=false > "$GZ_LOG" 2>&1 &
deadline=$(( $(date +%s) + 120 ))
until timeout 10 ros2 topic echo /scan --once --no-daemon > /dev/null 2>&1; do
    [ "$(date +%s)" -ge "$deadline" ] && { echo "Gazebo did not publish /scan within 120 s; see $GZ_LOG" >&2; exit 1; }
    sleep 2
done
sleep 3
python3 -m dqn_comparison.evaluate_v2 --world "$WORLD" --model "$MODEL" \
    --repeats "${EVAL_REPEATS:-2}" --label "$RUN_NAME" --out-csv "$OUT_DIR/${RUN_NAME}_final_eval.csv"
