#!/usr/bin/env bash
# Reproducibility and equivalence of the v5 training code (plan amendment A2.15 items 2-3; V5 log
# section 13). Read only on the development data, CPU only (CUDA_VISIBLE_DEVICES empty), tiny runs:
#   (a) scripts/train_gate.py run twice in separate processes gives the same checkpoint (a trust-state type and the v5
#       safety MLP; one thread and four threads). Before the E36 fix this failed: the first Sionna PHY object re-seeds
#       torch's default generators from the operating system;
#   (b) scripts/v5_train_gates.py (one collection, several types) gives the same checkpoints as one-type runs of
#       scripts/train_gate.py with the same seed and learning rate, for four v5 types;
#   (c) scripts/train_proposer.py run twice gives the same checkpoint and the same validation rows.
# "Same" = every tensor of the state dict equal (and the same best validation BCE and step count for gates).
#   bash tests/v5_gate_regression.sh <work dir>     (run from a copy of the repository root)
set -u
source ~/masterC/.venv/bin/activate
W=${1:?work dir}; mkdir -p $W
D=data/raw/m2_munich_v3s_final; P=runs/v3s/m3/tf_l03_s0/best.pt
COMMON="--proposer $P --seed 3 --lr 0.001 --converge --max-steps 30 --val-every 10 --limit 6"
export CUDA_VISIBLE_DEVICES=
cmp_ckpt(){ python - "$1" "$2" <<'PY'
import sys, torch
a, b = (torch.load(p, map_location="cpu", weights_only=False) for p in sys.argv[1:3])
same = a["model"].keys() == b["model"].keys() and all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
for k in ("best_val_bce_viol", "steps_run"):
    if k in a:
        same &= a[k] == b[k]
print(("SAME " if same else "DIFFERENT ") + sys.argv[1] + " " + sys.argv[2])
PY
}
TA=$(python -c "import sys; sys.path.insert(0, 'scripts'); from v5_train_gates import type_args; print(type_args('trust_d4'))")
MA=$(python -c "import sys; sys.path.insert(0, 'scripts'); from v5_train_gates import type_args; print(type_args('safety_mlp'))")
# (a) the same run twice
for th in 1 4; do
  for spec in "trust_d4|$TA" "safety_mlp|$MA"; do
    n=${spec%%|*}; a=${spec#*|}
    for i in 1 2; do
      OMP_NUM_THREADS=$th MKL_NUM_THREADS=$th python scripts/train_gate.py $D $a $COMMON --name a${th}_${n}_$i --out $W/a${th}_${n}_$i > $W/a${th}_${n}_$i.log 2>&1 || echo "FAILED $n $i"
    done
    cmp_ckpt $W/a${th}_${n}_1/gate.pt $W/a${th}_${n}_2/gate.pt
  done
done
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
# (b) the multi-type driver against one-type runs
TYPES="trust_d4 current_only safety_mlp no_meta_d16"
python scripts/v5_train_gates.py --level L2 --seed 3 --mode lrsel --types ${TYPES// /,} --root $D --proposer $P --gates-dir $W/b_driver \
  --extra "--max-steps 30 --val-every 10 --limit 6" > $W/b_driver.log 2>&1 || echo "FAILED driver"
for t in $TYPES; do
  a=$(python -c "import sys; sys.path.insert(0, 'scripts'); from v5_train_gates import type_args; print(type_args('$t'))")
  python scripts/train_gate.py $D $a $COMMON --name b_one_$t --out $W/b_one_$t > $W/b_one_$t.log 2>&1 || echo "FAILED one-type $t"
  cmp_ckpt $W/b_driver/lrsel/${t}_lr0.001_s3/gate.pt $W/b_one_$t/gate.pt
done
# (c) the proposer twice
for i in 1 2; do
  python scripts/train_proposer.py --config configs/proposer/tf_l3.yaml $D --name c_$i --out $W/c_$i --lambda-prop 0.3 --seed 2 \
    --limit 8 --dagger-iters 1 --steps 20 --eval-splits val > $W/c_$i.log 2>&1 || echo "FAILED proposer $i"
done
cmp_ckpt $W/c_1/best.pt $W/c_2/best.pt
cmp -s $W/c_1/eval.csv $W/c_2/eval.csv && echo "SAME proposer eval.csv" || echo "DIFFERENT proposer eval.csv"
echo REGRESSION_DONE
