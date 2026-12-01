#!/usr/bin/env bash
# End-to-end test of scripts/v5_eval.py (V5 log sections 15, 17, 21), read only on the development data, CPU only:
# shared mode, an h1 tag and an ablation tag on 20 + 20 ID and mild episodes (val and test) with four tiny v5-type gates
# (trained by tests/v5_gate_regression.sh with the development proposer), then the checks: files and keys present; the
# operating arrays equal their source arrays (candidate or refined); refined arrays only under '|ref|'; at most 15
# candidates; the log has no test-set metric; the ablation tag covers only its families (A2.6), as a subset of the shared
# episodes in the same order, and its gate's E3 on those episodes equals the same gate's in the h1 tag to floating-point
# precision (the same stored behaviour rows); the replayed behaviour risks equal a closed-loop recorder's
# (tests/v5_replay_check.py).
#   bash tests/v5_eval_smoke.sh <work dir> <gate dir with lrsel/<type>_lr0.001_s3/gate.pt>
set -u
source ~/masterC/.venv/bin/activate
W=${1:?work dir}; G=${2:?gate dir}; mkdir -p $W
D=data/raw/m2_munich_v3s_final; P=runs/v3s/m3/tf_l03_s0/best.pt
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4
COMMON="--level L2 --root $D --proposer $P --limit 20 --alpha 0.1310424107142857 --max-copies 8"
python scripts/v5_eval.py $COMMON --families id,mild --mode shared --out $W/L2/shared > $W/shared.log 2>&1; echo "shared exit $?"
GATES=""; for t in trust_d4 current_only safety_mlp no_meta_d16; do GATES="$GATES $t=$G/lrsel/${t}_lr0.001_s3/gate.pt"; done
python scripts/v5_eval.py $COMMON --families id,mild --mode tag --tag s3 --out $W/L2/s3 --gates $GATES > $W/tag.log 2>&1; echo "tag exit $?"
python scripts/v5_eval.py $COMMON --families id --mode tag --group abl --tag s3 --out $W/L2/abl_s3 \
  --gates no_meta_d16=$G/lrsel/no_meta_d16_lr0.001_s3/gate.pt > $W/abl.log 2>&1; echo "abl exit $?"
python - $W <<'PY'
import json, os, sys
import numpy as np, pandas as pd
W = sys.argv[1]
ok = True
for d, gates, learned in (("shared", ["confidence", "heuristic_excess", "heuristic_nack", "heuristic_offset"], False),
                          ("s3", ["trust_d4", "current_only", "safety_mlp", "no_meta_d16"], True),
                          ("abl_s3", ["no_meta_d16"], True)):
    p = os.path.join(W, "L2", d)
    z = np.load(os.path.join(p, "episodes.npz"))
    op = pd.read_csv(os.path.join(p, "operating.csv"))
    meta = json.load(open(os.path.join(p, "meta.json")))
    assert "episode_id" in z.files and len(z["episode_id"]) == len(z["family"]), "episode ids missing"
    for g in gates:
        row = op[op.gate == g].iloc[0]
        src = "ref" if row.kind == "ref" else f"q{int(row.q_index):02d}"
        same = all(np.array_equal(z[f"{g}|op|{k}"], z[f"{g}|{src}|{k}"]) for k in ("n", "se_sum", "trust", "viol_trust"))
        nq = len({k.split("|")[1] for k in z.files if k.startswith(g + "|q")})
        has_ref = any(k.startswith(g + "|ref|") for k in z.files)
        extra = all(f"{g}|{k}" in z.files for k in (["rec|ll_sum", "cal_a|n", "cal_b|n", "cal_c|n", "cal_ts_a|n", "T", "op|loss_sum"] if learned else ["op|loss_sum"]))
        print(f"{d}/{g}: operating {src} (feasible {row.feasible_on_id_val}); op arrays = source {same}; candidates {nq} (<= 15); "
              f"refined arrays {has_ref} (kind {row.kind}); learned-gate arrays present {extra}")
        ok &= same and nq <= 15 and extra and (has_ref == (row.kind == "ref"))
    if d == "shared":
        for r in ("always_safe", "always_ai", "oracle_gate", "salad", "salad_cqi", "lts", "lts_v"):
            ok &= f"{r}|op|n" in z.files
sh = np.load(os.path.join(W, "L2", "shared", "episodes.npz"))
s3 = np.load(os.path.join(W, "L2", "s3", "episodes.npz"))
ab = np.load(os.path.join(W, "L2", "abl_s3", "episodes.npz"))
pos = {e: i for i, e in enumerate(sh["episode_id"])}
sel = np.array([pos.get(e, -1) for e in ab["episode_id"]])
subset = bool((sel >= 0).all() and (np.diff(sel) > 0).all())
fams = sorted(set(ab["family"].tolist()))
e3_rel = float(np.max(np.abs(ab["no_meta_d16|rec|ll_sum"] - s3["no_meta_d16|rec|ll_sum"][sel]) / np.abs(s3["no_meta_d16|rec|ll_sum"][sel])))
# the stored behaviour rows are identical; the gate's forward pass on a smaller batch may differ in the last bits (BLAS
# blocking depends on the batch size; V5 log 17), so equality is to floating-point precision, not bit for bit
print(f"ablation tag: families {fams} (expected ['id']); subset of the shared episodes in order {subset}; "
      f"{len(sel)} of {len(pos)} episodes; max relative E3 difference against the h1 tag on the same rows {e3_rel:.3g}")
ok &= fams == ["id"] and subset and e3_rel <= 1e-8
for lg in ("shared.log", "tag.log", "abl.log"):
    txt = open(os.path.join(W, lg)).read()
    bad = [ln for ln in txt.splitlines() if "test" in ln.lower() and ("viol" in ln.lower() or "se " in ln.lower() or "retention" in ln.lower())]
    print(f"{lg}: lines with a test-set metric: {len(bad)}")
    ok &= not bad and "Traceback" not in txt
print("EVAL SMOKE", "PASSED" if ok else "FAILED")
PY
python tests/v5_replay_check.py --root $D --shared $W/L2/shared --proposer $P --families id,mild --limit 20 \
  --gate trust_d4=$G/lrsel/trust_d4_lr0.001_s3/gate.pt --gate safety_mlp=$G/lrsel/safety_mlp_lr0.001_s3/gate.pt
echo SMOKE_DONE
