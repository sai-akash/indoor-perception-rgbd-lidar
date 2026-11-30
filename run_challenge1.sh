#!/usr/bin/env bash
# Run the full Challenge 1 pipeline for every survey.
#
# Usage: ./run_challenge1.sh DATA_DIR WORK_DIR [MODEL] [OPEN_VOCAB_MODEL]
#   DATA_DIR          contains rosbags/<survey>/ and gridmap/<survey>/<map>.yaml
#   WORK_DIR          where extracted frames and intermediate files go (several GB)
#   MODEL             closed-set COCO weights, default yolo26m.pt
#   OPEN_VOCAB_MODEL  prompt-free open-vocabulary weights, default yoloe-11l-seg-pf.pt
#                     ("none" disables Bathtub/Shelf detection and the stand veto)
# Weights given by name are downloaded by Ultralytics on first use.
set -euo pipefail

DATA_DIR=${1:?usage: $0 DATA_DIR WORK_DIR [MODEL] [OPEN_VOCAB_MODEL]}
WORK_DIR=${2:?usage: $0 DATA_DIR WORK_DIR [MODEL] [OPEN_VOCAB_MODEL]}
MODEL=${3:-yolo26m.pt}
OV_MODEL=${4:-yoloe-11l-seg-pf.pt}
HERE=$(cd "$(dirname "$0")" && pwd)

set +u  # ROS setup scripts read unset variables
source /opt/ros/humble/setup.bash
set -u
export PYTHONPATH="$HERE/src:${PYTHONPATH:-}"

for bag in "$DATA_DIR"/rosbags/*/; do
    survey=$(basename "$bag")
    map_yaml=$(ls "$DATA_DIR/gridmap/$survey"/*.yaml | head -n 1)
    echo "=== $survey ==="
    python3 "$HERE/src/read_rosbag.py"   --bag "$bag" --out "$WORK_DIR/frames/$survey"
    python3 "$HERE/src/det_sample.py"    --input "$WORK_DIR/frames/$survey" --out "$WORK_DIR/detections/$survey" \
        --model "$MODEL" --open-vocab "$OV_MODEL"
    python3 "$HERE/src/bathtub_rule.py"  --bag "$bag" --map "$map_yaml" --out "$WORK_DIR/bathtubs/$survey"
    python3 "$HERE/src/localize_objects.py" --frames "$WORK_DIR/frames/$survey" \
        --detections "$WORK_DIR/detections/$survey/detections.json" --map "$map_yaml" \
        --extra-objects "$WORK_DIR/bathtubs/$survey/bathtubs.json" --out "$WORK_DIR/objects/$survey"
    python3 "$HERE/src/ch1.py" --survey "$survey" --objects "$WORK_DIR/objects/$survey/objects.json" \
        --map "$map_yaml" --out "$HERE/results/challenge1"
done
