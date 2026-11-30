#!/usr/bin/env bash
# Challenge 3: align two surveys of the same environment.
#
# Only one recording per environment was provided, so each recording is split
# in time into two partial surveys, each mapped in its own frame from the 2D
# laser scans. The office is split at its 2.5-minute recording pause, the
# bathroom at its midpoint. The maps are then registered without using the
# shared SLAM frame, which is only used afterwards to measure the error.
#
# Usage: ./run_challenge3.sh DATA_DIR [WORK_DIR]
#   DATA_DIR  contains rosbags/office/ and rosbags/bathroom/
set -euo pipefail

DATA_DIR=${1:?usage: $0 DATA_DIR [WORK_DIR]}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT="$HERE/results/challenge3"
MAPS="$OUT/maps"

set +u  # ROS setup scripts read unset variables
source /opt/ros/humble/setup.bash
set -u
export PYTHONPATH="$HERE/src:${PYTHONPATH:-}"

#           environment  survey 1 range    survey 2 range   (seconds after the first scan)
SPLITS=(   "office       0 431             581 1e9"
           "bathroom     0 146             147 1e9" )

for row in "${SPLITS[@]}"; do
    read -r env s1 e1 s2 e2 <<< "$row"
    echo "=== $env ==="
    python3 "$HERE/src/scan_map.py" --bag "$DATA_DIR/rosbags/$env" --out "$MAPS/$env/survey1" \
        --name "${env}_survey1" --start "$s1" --end "$e1"
    python3 "$HERE/src/scan_map.py" --bag "$DATA_DIR/rosbags/$env" --out "$MAPS/$env/survey2" \
        --name "${env}_survey2" --start "$s2" --end "$e2"
    python3 "$HERE/src/ch3.py" --name "$env" \
        --map-a "$MAPS/$env/survey1/${env}_survey1.yaml" --map-b "$MAPS/$env/survey2/${env}_survey2.yaml" \
        --truth-a "$MAPS/$env/survey1/truth.json" --truth-b "$MAPS/$env/survey2/truth.json" --out "$OUT"
done
