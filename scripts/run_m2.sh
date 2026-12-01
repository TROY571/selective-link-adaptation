#!/usr/bin/env bash
# Launch M2 trace generation on N GPUs (one shard per GPU), logs in runs/m2_logs/.
#   bash scripts/run_m2.sh configs/data/m2_munich.yaml "0 1 2 3"
set -euo pipefail
CFG=${1:-configs/data/m2_munich.yaml}
GPUS=${2:-"0 1 2"}
shift 2 || true
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p runs/m2_logs
N=$(echo $GPUS | wc -w)
i=0
for g in $GPUS; do
  echo "shard $i -> GPU $g"
  CUDA_VISIBLE_DEVICES=$g nohup python scripts/generate_traces.py --config "$CFG" --shard $i --num-shards $N "$@" \
      > runs/m2_logs/shard$i.log 2>&1 &
  i=$((i+1))
done
wait
echo "all shards finished"
