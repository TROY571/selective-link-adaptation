#!/usr/bin/env bash
# M2 generation with process recycling (M2 log 18): one shard per GPU, and each shard runs generate_traces.py in chunks of
# CHUNK episodes, a fresh process per chunk. Second layer against host-memory growth: the generator grew by ~70-85 MB
# per episode (Dr.Jit kernel cache; fixed at the source by dr.flush_kernel_cache() and opaque receivers, M2 log 18.8),
# and a v3s shard (~3,650 episodes) in one process must never be able to exhaust the server's RAM.
# Generation is resume-safe, so every chunk continues where the previous one stopped (finished episodes are skipped,
# rejected ones resume at their next attempt); a shard ends when a chunk reports 0 episodes to generate.
#   bash scripts/run_m2_chunked.sh configs/data/m2_munich_v3s.yaml "0 1 2" 300
set -u
CFG=${1:?config}; GPUS=${2:-"0 1 2"}; CHUNK=${3:-300}
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p runs/m2_logs
N=$(echo $GPUS | wc -w)
shard(){   # gpu shard
  local g=$1 k=$2 it=0 n rc
  while [ $it -lt 200 ]; do
    it=$((it + 1))
    CUDA_VISIBLE_DEVICES=$g python scripts/generate_traces.py --config "$CFG" --shard $k --num-shards $N --limit $CHUNK \
      >> runs/m2_logs/shard$k.log 2>&1
    rc=$?
    n=$(grep -o "shard $k/$N: [0-9]* episodes to generate" runs/m2_logs/shard$k.log | tail -n 1 | awk '{print $3}')
    echo "[chunk] shard $k iteration $it: exit $rc, episodes in this chunk: ${n:-?}" >> runs/m2_logs/shard$k.log
    [ "$n" = "0" ] && break
  done
}
i=0
for g in $GPUS; do
  echo "shard $i -> GPU $g (chunks of $CHUNK episodes)"
  shard $g $i &
  i=$((i + 1))
done
wait
echo "all shards finished"
