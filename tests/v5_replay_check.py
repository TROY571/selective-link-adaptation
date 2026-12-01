"""The replayed behaviour-roll-out risk equals a closed-loop recorder's, bit for bit (V5 log 17; A2.6).

A gate's RecorderLane run alone in closed loop (kappa ~ Bernoulli(0.5), seed 7) against scripts/v5_eval.replay_risk on
the stored behaviour roll-out of the same episodes (shared/behaviour.npz, one lane, one copy). Development data, CPU.
  python tests/v5_replay_check.py --root data/raw/m2_munich_v3s_final --shared <dir>/shared --proposer P --gate name=<gate.pt> --limit 40
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--shared", required=True)
    ap.add_argument("--proposer", required=True)
    ap.add_argument("--gate", action="append", required=True)
    ap.add_argument("--families", default="id")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    from eval_gates import make_gate
    from v5_eval import replay_risk
    from src.eval.batched import RecorderLane, run_lanes, subset_batch
    from src.eval.closed_loop import load_proposer, load_set
    fams = args.families.split(",")
    batch, info, grp = load_set(args.root, fams, ("val", "test"))
    if args.limit:
        seen, keep = {}, np.zeros(len(grp), bool)
        for i, g in enumerate(grp):
            seen[g] = seen.get(g, 0) + 1
            keep[i] = seen[g] <= args.limit
        batch, info = subset_batch(batch, info, keep)
    B = batch.bler.shape[0]
    bz = np.load(os.path.join(args.shared, "behaviour.npz"))
    assert (bz["episode_id"] == np.array(info["episode_ids"])).all(), "episode order differs"
    beh = {k: bz[k] for k in ("features", "u_ai", "u_safe", "conf")}
    prop = load_proposer(args.proposer, int(info["labels_cfg"]["mcs_min"]), "cpu")
    ok = True
    for spec in args.gate:
        g1 = make_gate(spec, prop, "cpu")
        rl = RecorderLane(g1, 0.5, 7)
        r = run_lanes(batch, info, prop, [rl], "cpu", seed=7)[0][0][0]
        closed = np.stack(rl.risks, 1).astype(np.float64)
        same_traj = (np.asarray(r["features"], np.float32) == bz["features"]).all() and (r["u_ai"] == bz["u_ai"]).all()
        g2 = make_gate(spec, prop, "cpu")
        rep = replay_risk(g2, beh, B)
        eq = bool(np.array_equal(closed, rep))
        ok &= eq and same_traj
        print(f"{spec.split('=')[0]}: trajectory identical {bool(same_traj)}; risk identical {eq}; max |diff| {np.max(np.abs(closed - rep)):.3g}")
    print("REPLAY CHECK", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
