#!/usr/bin/env python
"""POST HOC ADDITION BEYOND A2 (V5 log 109). Why OLLA's realised BLER lies above the BLER target on every test family:
OLLA's test episodes split by whether they contain physical outage, on record D3's registered resamples. No hypothesis,
verdict or registered number depends on it or changes. No policy is rolled out and no model is evaluated.

What is computed, per test family (the level-2 evaluation files; OLLA does not depend on the proposer, and the thesis
prints OLLA's rows with the level-2 intervals):
  groups     "without outage": the test episodes whose acceptance statistic outage_frac of record D1 is 0, i.e. no
             post-warm-up opportunity at which even the lowest MCS misses the BLER target (A2.1; oracle TBLER of the
             lowest MCS above the target, src/sim/env.py episode_quality). "with outage": every other test episode
             (the acceptance rule limits its outage to 15 % of the post-warm-up opportunities).
  measures   OLLA's realised BLER (1 - ACKs / opportunities) and the violation rate of its executed actions, pooled
             over the opportunities of a group exactly as the registered metrics are pooled over a family
             (scripts/v5_analysis.py per_seed). d = with - without. The two groups' contributions to the excess of
             the family's BLER over the target, (NACKs of the group - target x opportunities of the group) /
             opportunities of the family; they add up to BLER - target.
  statistic  point: every test episode once. Interval: the two-sided 95 % percentile interval over record D3's
             tile draws (va.Ctx, va.fam_sums, va.ci; src/eval/v5_stats.py). Group membership is a fixed property of
             an episode; a draw resamples start tiles, so a rate of a group is a ratio formed inside each draw (A2.9).
             A draw that holds no episode of a group gives no rate for it (NaN, never 0); the number of
             such draws is written out. No new random number is drawn.
  descriptive, without interval
             corr: Pearson's correlation between the outage share and OLLA's BLER of an episode.
             Offset bookkeeping on the registered mean curves of the baseline run (runs/v5/m1/curves.csv), from the
             update rule of thesis Eq. (3.4) (label eq:olla; configuration key baseline): the offset stored at
             opportunity t has taken the outcome of opportunity t - D_h (src/sim/replay_env.py), a NACK moves it up
             by delta_up, an ACK down by delta_up * beta / (1 - beta), and it is clipped to its bounds. Summed over
             the updates of the post-warm-up opportunities and averaged over the episodes of a family:
               BLER_fb - beta = (1 - beta) / delta_up * (rise + truncated) / n,
             BLER_fb = the NACK rate of the outcomes that these updates took, rise = the offset at the last
             opportunity minus the offset at the last warm-up opportunity, n = the number of updates, truncated =
             the offset steps cut off at the bounds (at the upper bound minus at the lower bound). The script
             writes rise, the part of the excess that rise accounts for, and the rest with the truncated steps it
             implies. This is an identity of the update rule applied to stored means, not a count of the clipped
             updates.

Checks (any failure: exit 1, nothing written):
  0 HEAD is a commit and no tracked file is modified; the outputs do not exist; --tol at most 1e-12;
  1 the shared evaluation file and the meta.json and operating.csv next to it equal the frozen list
    (runs/v5/eval/SHA256_EVAL.csv) by sha256, and the shared file equals record D3's input list;
  2 record D3 fits: the manifest's families and number of resamples, the test episodes of every family in the shared
    order, and every resample draws as many start tiles as the family has;
  3 record D1 fits: every evaluated test episode is one selected and accepted row with the same family and split, its
    start tile is record D3's unit of that episode, every episode has num_slots - warmup_slots opportunities, its
    outage share times that number is a whole number between 0 and the acceptance limit, and each family has episodes
    of both groups;
  4 reproduction of the registered values, point and two-sided interval, 9 values per family: OLLA's SE, BLER and
    violation rate of the executed actions equal main.csv's always_safe row within --tol (absolute); the number of
    values equal bit for bit and the largest difference are recorded. With the analysis's numpy every value must be
    equal bit for bit;
  5 the baseline run is the same OLLA: its per-episode opportunities, ACKs and violations (runs/v5/m1/episodes.npz) equal
    the shared file's always-safe lane exactly for every test episode, the mean of its BLER curve over the
    post-warm-up opportunities equals the family's BLER within 1e-9, and the mean of its offset curve over them equals
    the mean of the episodes' stored offsets within 1e-4 dB;
  6 the stored mean offset follows the update rule of thesis Eq. (3.4) with the family's HARQ delay on its first
    updates, where neither bound can be reached from the initial offset of zero, within 1e-4 dB (V5 log 109.5).
Outputs, written last through .part files and never overwritten: <out>/olla_outage.csv (one row per family; for the
wording rule of V5 log 109.5: d_bler_clear_above0, bler_wo_lo_le_target, share_of_excess_wo; how many start tiles the
group without outage rests on: tiles_wo, largest_tile_share_wo, effective_tiles_wo) and <out>/olla_outage.json
(provenance: commit, numpy versions, threads, inputs with sha256, definitions, check results).

  python scripts/v5_posthoc_olla_outage.py --eval-root <folder holding L2/shared> [--checks-only]
  (--checks-only: checks 0 to 6, no group statistic formed, nothing written: a read-only trial.
   default --eval-root: the manifest's evaluation folder; on the development machine the verified copy of record D3's
   evaluation files. --out default: <manifest out>/posthoc/olla_outage)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

LEVEL = "L2"                                   # the thesis prints OLLA's rows with the level-2 intervals (Table 7.1)
SAFE = "always_safe"                           # OLLA executed at every opportunity
REG_COLS = ("se", "bler", "viol_exec")         # main.csv, always_safe row
VALUES_PER_FAMILY = 3 * len(REG_COLS)          # point, lower and upper bound: 9
TOL_MAX = 1e-12
CURVE_TOL = 1e-9
OFFSET_TOL = 1e-4                              # dB; the offset curve is stored in single precision
RULE_TOL = 1e-4                                # dB; a HARQ delay off by one opportunity gives 0.07 dB or more
CLEAR_MARGIN = 0.05                            # of the interval's width (V5 log 106.5)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def rows_of(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", default=None, help="folder that holds L2/shared with episodes.npz")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tol", type=float, default=TOL_MAX)
    ap.add_argument("--checks-only", action="store_true", help="checks 0 to 6; no group statistic formed, nothing written")
    args = ap.parse_args(argv)
    import v5_analysis as va
    import v5_paths
    from src.eval import v5_stats as st
    t0 = time.time()
    L = LEVEL
    eval_root = os.path.abspath(args.eval_root) if args.eval_root else None   # before the change of directory
    out_arg = os.path.abspath(args.out) if args.out else None
    os.chdir(ROOT)                                                     # the manifest's paths are relative to the repository
    fails = []

    def fail(msg):
        fails.append(msg)
        print(f"FAIL {msg}", flush=True)

    def stopped():
        if fails:
            print(f"OLLA OUTAGE FAILED ({len(fails)} failures); nothing written", flush=True)
        return bool(fails)

    # ------------------------------------------------------------------ check 0
    if not 0.0 <= args.tol <= TOL_MAX:
        fail(f"0 --tol {args.tol!r} is outside [0, {TOL_MAX}]")
    m = v5_paths.load(v5_paths.MANIFEST)
    lv = m["levels"][L]
    repo_eval = lv["eval_dir"]                                         # runs/v5/eval/L2: the keys of the frozen list
    eval_dir = os.path.join(eval_root, L) if eval_root else repo_eval
    out = out_arg or os.path.join(m["out"], "posthoc", "olla_outage")
    csv_path, json_path = os.path.join(out, "olla_outage.csv"), os.path.join(out, "olla_outage.json")
    if not args.checks_only and any(os.path.exists(p) for p in (csv_path, json_path, csv_path + ".part", json_path + ".part")):
        fail(f"0 {csv_path} or its json exists: nothing is overwritten")
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    if len(head) != 40 or dirty:
        fail(f"0 HEAD {head!r}; uncommitted changes to tracked files: {dirty[:300]!r}")
    if stopped():
        return 1
    cfg_path = m["data"]["config"]
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    beta = float(cfg["labels"]["bler_target"])
    N, warm = int(cfg["episode"]["num_slots"]), int(cfg["episode"]["warmup_slots"])
    n_post = N - warm
    max_out = float(cfg["acceptance"]["max_outage_frac"])
    bl = cfg["baseline"]
    delta_up, off_min, off_max = float(bl["delta_up"]), float(bl["offset_min"]), float(bl["offset_max"])
    if not (0.0 < beta < 1.0 and delta_up > 0.0 and 0 < warm < N and bl.get("type") == "olla"):
        fail(f"0 configuration: beta {beta}, delta_up {delta_up}, warm-up {warm} of {N}, baseline {bl.get('type')!r}")
    if stopped():
        return 1
    print(f"{L}: OLLA's test episodes by physical outage; BLER target {beta}, {n_post} post-warm-up opportunities, acceptance "
          f"limit {max_out}; commit {head[:7]}", flush=True)

    # ------------------------------------------------------------------ check 1: the frozen shared evaluation file
    ids, fam, split, src, used = va.load_eval(eval_dir, dict(lv, gates={}, ablations={}))
    ids, fam, split = np.asarray(ids).astype(str), np.asarray(fam).astype(str), np.asarray(split).astype(str)
    frozen = {r["path"]: r["sha256"] for r in rows_of("runs/v5/eval/SHA256_EVAL.csv")}
    rec = os.path.join(repo_eval, "records")                           # record D3, committed with the repository
    with open(os.path.join(rec, "bootstrap.json"), encoding="utf-8") as fh:
        boot = json.load(fh)

    def key(p):
        return os.path.join(repo_eval, os.path.relpath(p, eval_dir)).replace("\\", "/")

    if len(used) != 1:
        fail(f"1 {len(used)} evaluation array files read, expected the shared file only")
    for p, h in used.items():
        if frozen.get(key(p)) != h:
            fail(f"1 {key(p)}: sha256 {h} is not the frozen one ({frozen.get(key(p))})")
        if boot["inputs_sha256"].get(key(p)) != h:
            fail(f"1 {key(p)}: not the file of record D3's input list")
        for n in ("meta.json", "operating.csv"):
            q = os.path.join(os.path.dirname(p), n)
            if frozen.get(key(q)) != sha256(q):
                fail(f"1 {key(q)}: not the frozen file")
    shared_path, shared_sha = next(iter(used.items()))
    if stopped():
        return 1
    print(f"check 1: the shared evaluation file with its meta and operating files is frozen ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------------------------ check 2: record D3
    draws = np.load(os.path.join(rec, "draws.npz"))
    R = int(boot["resamples"])
    families = list(boot["families"])
    if families != list(m["data"]["families"]) or R != int(m["bootstrap"]["resamples"]):
        fail(f"2 record D3 has families {families} and {R} resamples, not the manifest's")
    if stopped():
        return 1
    ctxs = {}
    for f in families:
        base = np.flatnonzero((fam == f) & (split == "test"))
        if not np.array_equal(ids[base], np.asarray(draws[f"tile|{f}|episodes"]).astype(str)):
            fail(f"2 {f}: the test episodes differ from record D3's draws (membership or order)")
            continue
        ctx = va.Ctx(base, draws[f"tile|{f}|unit_of_episode"], draws[f"tile|{f}|counts"], draws[f"tile|{f}|units"])
        if ctx.W.shape != (R + 1, len(base)):
            fail(f"2 {f}: weights {ctx.W.shape}, expected ({R + 1}, {len(base)})")
            continue
        if ctx.counts.shape[1] != len(ctx.unit_keys) or not (ctx.counts.sum(1) == len(ctx.unit_keys)).all():
            fail(f"2 {f}: a resample does not draw as many start tiles as the family has ({len(ctx.unit_keys)})")
            continue
        ctxs[f] = ctx
    if stopped():
        return 1

    # ------------------------------------------------------------------ check 3: record D1 (outage share, start tile)
    safe_arr = src[SAFE].op()                                          # {count: [1, B]}
    d1_path = os.path.join(m["out"], "data", "episodes.csv")
    d1 = pd.read_csv(d1_path, float_precision="round_trip")
    truth = lambda s: s.astype(str).str.lower() == "true"  # noqa: E731
    d1 = d1[truth(d1.selected)]
    if d1.episode_id.duplicated().any():
        fail(f"3 {d1_path}: duplicate selected episode ids")
        stopped()
        return 1
    d1 = d1.set_index("episode_id")
    k_full = np.zeros(len(ids))                                        # outage opportunities of every test episode
    in_test = np.zeros(len(ids), bool)
    n_wo = {}
    for f, ctx in ctxs.items():
        e = ids[ctx.base]
        missing = [x for x in e if x not in d1.index]
        if missing:
            fail(f"3 {f}: {len(missing)} evaluated test episodes are not selected episodes of record D1, e.g. {missing[:3]}")
            continue
        sub = d1.loc[list(e)]
        if not ((sub.family == f).all() and (sub.split == "test").all() and truth(sub.accepted).all()):
            fail(f"3 {f}: family, split or accepted flag of record D1 differ from the evaluated episodes")
        tile = (sub.tile_x.astype(int).astype(str) + "_" + sub.tile_y.astype(int).astype(str)).to_numpy()
        if not np.array_equal(tile, np.asarray(ctx.unit_keys).astype(str)[ctx.uidx]):
            fail(f"3 {f}: the start tiles of record D1 are not record D3's units of these episodes")
        n_ep = safe_arr["n"][0][ctx.base]
        if not (n_ep == n_post).all():
            fail(f"3 {f}: an episode does not have {n_post} post-warm-up opportunities")
        k = sub.outage_frac.to_numpy(np.float64) * n_post
        k_int = np.rint(k)
        if not (np.abs(k - k_int) <= 1e-6).all() or (k_int < 0).any() or (k_int > max_out * n_post + 1e-9).any():
            fail(f"3 {f}: outage shares are not whole numbers of opportunities within the acceptance limit "
                 f"({k_int.min():.0f} to {k_int.max():.0f} of {n_post}, limit {max_out})")
        if not ((k_int == 0).any() and (k_int > 0).any()):
            fail(f"3 {f}: a group is empty ({int((k_int == 0).sum())} episodes without outage of {len(k_int)})")
        k_full[ctx.base], in_test[ctx.base] = k_int, True
        n_wo[f] = int((k_int == 0).sum())
    if stopped():
        return 1
    print(f"check 2 and 3: record D3 fits ({R} resamples, {len(ctxs)} families); record D1 fits (every test episode joined by "
          f"its id, its start tile is the unit of the draws; episodes without outage: "
          f"{', '.join(f'{f} {n_wo[f]}' for f in ctxs)}) ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------------------------ check 5: the baseline run is the same OLLA
    m1_dir = os.path.join(m["out"], "m1")
    z1 = np.load(os.path.join(m1_dir, "episodes.npz"))
    pos = {e: i for i, e in enumerate(ids)}
    ids1 = [str(x)[:-3] if str(x).endswith(".h5") else str(x) for x in z1["file_name"]]
    sel1 = np.array([pos.get(e, -1) for e in ids1])
    off_sum = np.full(len(ids), np.nan)                                # post-warm-up sum of the offset per episode (baseline run)
    if (sel1 < 0).any() or len(set(sel1.tolist())) != len(sel1) or not np.array_equal(np.sort(sel1), np.flatnonzero(in_test)):
        fail("5 the baseline run's episodes are not exactly the evaluated test episodes")
    else:
        for k1, ks in (("n", "n"), ("ack_sum", "ack_sum"), ("viol_sum", "viol_exec")):
            if not np.array_equal(np.asarray(z1[f"olla|{k1}"], np.float64), safe_arr[ks][0][sel1]):
                fail(f"5 the baseline run's olla|{k1} differs from the shared file's always-safe {ks}")
        off_sum[sel1] = np.asarray(z1["olla|offset_sum"], np.float64)
    cv = pd.read_csv(os.path.join(m1_dir, "curves.csv"), float_precision="round_trip")
    curves = {}
    for f, ctx in ctxs.items():
        c = cv[(cv.family == f) & (cv.policy == "olla")].sort_values("t", kind="stable")
        if len(c) != N or not np.array_equal(c.t.to_numpy(), np.arange(N)):
            fail(f"5 {f}: the OLLA curve does not list opportunities 0 to {N - 1} once each")
            continue
        b_curve, o_curve = c.bler.to_numpy(np.float64), c.olla_offset_db.to_numpy(np.float64)
        b_fam = 1.0 - safe_arr["ack_sum"][0][ctx.base].sum() / safe_arr["n"][0][ctx.base].sum()
        if not abs(b_curve[warm:].mean() - b_fam) <= CURVE_TOL:
            fail(f"5 {f}: the BLER curve's post-warm-up mean {b_curve[warm:].mean()!r} is not the family's BLER {b_fam!r}")
        o_fam = off_sum[ctx.base].sum() / safe_arr["n"][0][ctx.base].sum()
        if not np.isfinite(o_curve).all() or not abs(o_curve[warm:].mean() - o_fam) <= OFFSET_TOL:
            fail(f"5 {f}: the offset curve's post-warm-up mean {o_curve[warm:].mean()!r} is not the mean of the episodes' offsets {o_fam!r}")
        # check 6: the update rule of thesis Eq. (3.4) on the first updates, where neither bound can bind
        dh = int(cfg["families"][f]["feedback"]["harq_delay"])
        delta_down = delta_up * beta / (1.0 - beta)
        n_free = int(min(off_max / delta_up, -off_min / delta_down))    # updates before a bound can be reached from offset 0
        if not (0 < dh and 0 < n_free and dh + n_free <= warm):
            fail(f"6 {f}: HARQ delay {dh} and {n_free} free updates do not fit into the warm-up of {warm}")
        else:
            tt = np.arange(dh, dh + n_free)
            gap = np.abs((o_curve[tt] - o_curve[tt - 1]) - (delta_up * b_curve[tt - dh] - delta_down * (1.0 - b_curve[tt - dh])))
            if not ((o_curve[:dh] == 0.0).all() and gap.max() <= RULE_TOL):
                fail(f"6 {f}: the mean offset does not follow the update rule with HARQ delay {dh} on its first {n_free} updates "
                     f"(largest difference {gap.max():.3g} dB, offset before the first outcome {o_curve[:dh].tolist()})")
        curves[f] = (b_curve, o_curve)
    if stopped():
        return 1

    # ------------------------------------------------------------------ check 4 per family, then the split
    main_t = pd.read_csv(os.path.join(m["out"], "analysis", L, "main.csv"), float_precision="round_trip")
    same_numpy = boot.get("numpy") == np.__version__
    worst = {"value": 0.0, "what": "", "compared": 0, "bitwise": 0}
    C1 = np.ones((R + 1, 1))

    def agree(what, got, want):
        got, want = float(got), float(want)
        d = abs(got - want)
        worst["compared"] += 1
        worst["bitwise"] += int(got == want)
        if d > worst["value"]:
            worst["value"], worst["what"] = d, what
        if not (d <= args.tol):                                        # a NaN fails here as well
            fail(f"4 {what}: {got!r} differs from the registered {want!r}")

    def triple(prefix, x):
        lo, hi = va.ci(x)
        return {prefix: float(x[0]), prefix + "_lo": lo, prefix + "_hi": hi}

    def group_sums(mask, ctx):
        """Sums of OLLA's opportunities, ACKs and violations over the episodes of a group, point and every draw [R + 1]."""
        return {k: va.fam_sums(safe_arr[k] * mask[None, :], ctx)[0] for k in ("n", "ack_sum", "viol_exec")}

    rows = []
    for f, ctx in ctxs.items():
        vs, und, _ = va.bundle(safe_arr, ctx, C1)
        if any(int(np.asarray(und[k]).sum()) for k in REG_COLS):
            fail(f"4 {f}: an undefined registered value in a resample")
        reg = main_t[(main_t.family == f) & (main_t.gate == SAFE)]
        if len(reg) != 1:
            fail(f"4 {f}: {len(reg)} always_safe rows in main.csv, expected 1")
            continue
        reg = reg.iloc[0]
        for col in REG_COLS:
            lo, hi = va.ci(vs[col])
            agree(f"{f} {SAFE} {col}", vs[col][0], reg[col])
            agree(f"{f} {SAFE} {col}_lo", lo, reg[col + "_lo"])
            agree(f"{f} {SAFE} {col}_hi", hi, reg[col + "_hi"])
        if args.checks_only:
            rows.append({"family": f})
            continue
        wo, wi = (k_full == 0) & in_test, (k_full > 0) & in_test
        S_all, S_wo, S_wi = group_sums(in_test.astype(np.float64), ctx), group_sums(wo.astype(np.float64), ctx), group_sums(wi.astype(np.float64), ctx)
        n_all = S_all["n"]
        bler = {g: 1.0 - st.ratio(S["ack_sum"], S["n"]) for g, S in (("all", S_all), ("wo", S_wo), ("with", S_wi))}
        viol = {g: st.ratio(S["viol_exec"], S["n"]) for g, S in (("all", S_all), ("wo", S_wo), ("with", S_wi))}
        exc = {g: (S["n"] - S["ack_sum"] - beta * S["n"]) / n_all for g, S in (("all", S_all), ("wo", S_wo), ("with", S_wi))}
        if not (np.array_equal(bler["all"], vs["bler"]) and np.array_equal(viol["all"], vs["viol_exec"])):
            fail(f"4 {f}: the family's BLER or violation rate from the group sums differs from the registered computation")
        if not (np.abs(exc["wo"] + exc["with"] - exc["all"]) <= 1e-12).all() or not (S_wo["n"] + S_wi["n"] == n_all).all():
            fail(f"4 {f}: the two groups do not add up to the family")
        e = ctx.base
        r = {"family": f, "episodes": len(e), "tiles": len(ctx.unit_keys),
             "episodes_wo": int(wo[e].sum()), "episodes_with": int(wi[e].sum()),
             "tiles_wo": len(set(ctx.uidx[wo[e]].tolist())), "tiles_with": len(set(ctx.uidx[wi[e]].tolist())),
             "undefined_draws_wo": int(np.isnan(bler["wo"][1:]).sum()), "undefined_draws_with": int(np.isnan(bler["with"][1:]).sum())}
        r.update(triple("outage_share", va.fam_sums(k_full[None, :], ctx)[0] / n_all))
        for g in ("all", "wo", "with"):
            r.update(triple(f"bler_{g}", bler[g]))
        d = bler["with"] - bler["wo"]
        r.update(triple("d_bler", d))
        r["d_bler_excl0"] = int(r["d_bler_lo"] > 0.0 or r["d_bler_hi"] < 0.0)
        width = r["d_bler_hi"] - r["d_bler_lo"]
        r["d_bler_clear"] = int(r["d_bler_lo"] > CLEAR_MARGIN * width or r["d_bler_hi"] < -CLEAR_MARGIN * width)
        r["d_bler_clear_above0"] = int(r["d_bler_lo"] > CLEAR_MARGIN * width)
        r["bler_wo_lo_le_target"] = int(r["bler_wo_lo"] <= beta)
        cnt_wo = np.bincount(ctx.uidx[wo[e]], minlength=len(ctx.unit_keys)).astype(np.float64)
        r["largest_tile_share_wo"] = float(cnt_wo.max() / cnt_wo.sum())
        r["effective_tiles_wo"] = float(cnt_wo.sum() ** 2 / (cnt_wo ** 2).sum())
        for g in ("all", "wo", "with"):
            r.update(triple(f"viol_{g}", viol[g]))
        r.update(triple("d_viol", viol["with"] - viol["wo"]))
        for g in ("all", "wo", "with"):
            r.update(triple(f"excess_{g}", exc[g]))
        r["share_of_excess_wo"] = float(exc["wo"][0] / exc["all"][0]) if exc["all"][0] != 0 else float("nan")
        x_ep = k_full[e] / n_post
        y_ep = 1.0 - safe_arr["ack_sum"][0][e] / safe_arr["n"][0][e]
        r["corr_outage_bler"] = float(np.corrcoef(x_ep, y_ep)[0, 1])
        # offset bookkeeping on the registered mean curves (an identity of the update rule; see the header)
        b_curve, o_curve = curves[f]
        dh = int(cfg["families"][f]["feedback"]["harq_delay"])
        if not 0 < dh <= warm:
            fail(f"4 {f}: HARQ delay {dh} outside (0, {warm}]")
            continue
        per_db = (1.0 - beta) / delta_up                                # BLER per dB of offset change per update
        rise = float(o_curve[N - 1] - o_curve[warm - 1])
        bler_fb = float(b_curve[warm - dh:N - dh].mean())              # the outcomes that the updates at warm .. N-1 took
        r.update({"harq_delay": dh, "offset_start_db": float(o_curve[warm - 1]), "offset_end_db": float(o_curve[N - 1]),
                  "offset_rise_db": rise, "bler_fb": bler_fb, "excess_fb": bler_fb - beta,
                  "excess_from_rise": per_db * rise / n_post,
                  "excess_truncated": bler_fb - beta - per_db * rise / n_post,
                  "truncated_db_per_episode": (bler_fb - beta) * n_post / per_db - rise})
        if not all(np.isfinite(v) for k, v in r.items() if isinstance(v, float) and not k.startswith(("bler_wo", "bler_with", "d_", "viol_wo", "viol_with"))):
            fail(f"4 {f}: an undefined value among the family's statistics")
        if not (np.isfinite(r["bler_wo"]) and np.isfinite(r["bler_with"]) and np.isfinite(r["d_bler_lo"]) and np.isfinite(r["d_bler_hi"])):
            fail(f"4 {f}: an undefined group rate or interval")
        rows.append(r)
    if len(rows) != len(families) or worst["compared"] != VALUES_PER_FAMILY * len(rows):
        fail(f"4 {len(rows)} families and {worst['compared']} compared values, expected {len(families)} and {VALUES_PER_FAMILY} per family")
    if same_numpy and worst["bitwise"] != worst["compared"]:
        fail(f"4 the analysis's numpy, yet {worst['compared'] - worst['bitwise']} values are not equal bit for bit "
             f"(largest difference {worst['value']!r} at {worst['what']})")
    if stopped():
        return 1
    summary = (f"{worst['compared']} registered values reproduced within {args.tol:g} ({worst['bitwise']} bit for bit; largest "
               f"difference {worst['value']:.3g} at {worst['what'] or 'none'}; numpy {np.__version__}, the analysis's {boot.get('numpy')})")
    if args.checks_only:
        print(f"OLLA OUTAGE CHECKS PASSED ({L}, {len(rows)} families): {summary}; the baseline run is the same OLLA and its offset curve follows the update rule; no group "
              f"statistic formed, nothing written ({time.time() - t0:.0f}s)", flush=True)
        return 0
    tracked = {p: sha256(p) for p in (d1_path, os.path.join(rec, "draws.npz"), os.path.join(rec, "bootstrap.json"),
                                      os.path.join(m["out"], "analysis", L, "main.csv"), os.path.join(m1_dir, "episodes.npz"),
                                      os.path.join(m1_dir, "curves.csv"), cfg_path, "runs/v5/eval/SHA256_EVAL.csv")}
    prov = {"level": L, "script": "scripts/v5_posthoc_olla_outage.py (post hoc addition beyond A2; V5 log 109)",
            "code_version": head,
            "groups": {"without_outage": "record D1 outage_frac == 0 (no post-warm-up opportunity with the oracle TBLER of the lowest MCS above the target)",
                       "with_outage": "record D1 outage_frac > 0", "episodes_without_outage": n_wo},
            "configuration": {"bler_target": beta, "num_slots": N, "warmup_slots": warm, "max_outage_frac": max_out,
                              "olla": {"delta_up": delta_up, "offset_min": off_min, "offset_max": off_max},
                              "harq_delay": {f: int(cfg["families"][f]["feedback"]["harq_delay"]) for f in families}},
            "analysis": {k: boot.get(k) for k in ("code_version", "generator", "seed", "resamples", "numpy", "analysis_out")},
            "numpy": np.__version__, "pandas": pd.__version__, "eval_dir": str(eval_dir).replace("\\", "/"),
            "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
            "inputs": {"shared_evaluation_file": {"path": key(shared_path), "sha256": shared_sha, "frozen_list": "runs/v5/eval/SHA256_EVAL.csv"},
                       "tracked_files_sha256": {p.replace("\\", "/"): h for p, h in tracked.items()}},
            "checks": {"0_clean_tree_and_configuration": True, "1_frozen_shared_file": True, "2_record_d3_fits": True,
                       "3_record_d1_fits": True, "4_registered_values_reproduced": True, "5_baseline_run_is_the_same_olla": True,
                       "6_offset_curve_follows_update_rule": True,
                       "4_values_compared": worst["compared"], "4_values_bitwise_equal": worst["bitwise"],
                       "4_largest_abs_difference": worst["value"], "4_largest_at": worst["what"], "4_tolerance": args.tol,
                       "5_curve_tolerance": CURVE_TOL, "5_offset_tolerance_db": OFFSET_TOL, "6_rule_tolerance_db": RULE_TOL},
            "interval": "two-sided 95 % percentile interval over record D3's tile draws of the level-2 analysis; a rate of a group is "
                        "formed inside each draw; draws without an episode of a group are left out and counted (undefined_draws_*)",
            "descriptive_without_interval": ["largest_tile_share_wo", "effective_tiles_wo", "share_of_excess_wo",
                                             "corr_outage_bler", "harq_delay", "offset_start_db", "offset_end_db", "offset_rise_db",
                                             "bler_fb", "excess_fb", "excess_from_rise", "excess_truncated", "truncated_db_per_episode"],
            "offset_bookkeeping": "BLER_fb - beta = (1 - beta) / delta_up * (rise + truncated) / n, from the update rule of thesis "
                                  "Eq. (3.4) applied to the registered mean curves; not a count of the clipped updates",
            "clear_margin": CLEAR_MARGIN, "elapsed_s": round(time.time() - t0)}
    texts = {json_path: json.dumps(prov, indent=1) + "\n", csv_path: pd.DataFrame(rows).to_csv(index=False, lineterminator="\n")}
    os.makedirs(out, exist_ok=True)
    for p, t in texts.items():
        with open(p + ".part", "w", encoding="utf-8", newline="\n") as fh:
            fh.write(t)
    for p in texts:
        os.replace(p + ".part", p)
    print(f"OLLA OUTAGE PASSED ({L}, {len(rows)} families): {summary} -> {csv_path} ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
