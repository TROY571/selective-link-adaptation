"""Read and check the confirmatory study's manifest (configs/v5/study.yaml) before anything runs (A2 revision 1;
V5 log section 4).

Every v5 chain starts with
    python scripts/v5_paths.py --check [--require data,proposers,gates,thresholds,alpha]
and stops on exit 1. Checks:
  * the manifest itself: every v5 folder lies under `out` (runs/v5); every H1 size, the reference, the anchor and the
    H2-H4 gate are gate types; the H1 sequence lies below the reference;
  * with --require: the new data set has every accepted size (data); each level's selection record names exactly one
    proposer and its checkpoint exists (proposers); every gate checkpoint <gates_dir>/<type>_s<k> exists (gates);
    every evaluation folder of scripts/v5_eval.py (shared, s<k>, abl_s<k>) holds episodes.npz, operating.csv and
    meta.json (thresholds); alpha has been written (alpha).
The proposer is never written as a path: `--proposer L2` resolves it from the selection record.
`--list L2` prints "type<TAB>seeds" lines for the chains.
"""
import argparse
import glob
import os
import sys

import yaml

MANIFEST = "configs/v5/study.yaml"


def load(path=MANIFEST):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def gate_types(m, level, ablations=True):
    lv = m["levels"][level]
    out = dict(lv["gates"])
    if ablations:
        out.update(lv.get("ablations") or {})
    return out


def proposer(m, level):
    """The selected proposer's checkpoint, from the selection record ("SELECTED <name>"); raises if not unique."""
    lv = m["levels"][level]
    sel = [ln.split()[1] for ln in open(lv["selection"], encoding="utf-8") if ln.startswith("SELECTED ")]
    if len(sel) != 1:
        raise ValueError(f"{lv['selection']}: expected exactly one SELECTED line, found {sel}")
    return os.path.join(lv["proposers"], sel[0], "best.pt")


def check_manifest(m):
    errs = []
    out = m["out"].rstrip("/")
    if out != "runs/v5":
        errs.append(f"out must be runs/v5, is {out}")
    if not m["alpha_file"].startswith(out + "/"):
        errs.append(f"alpha_file outside {out}")
    if "proposer_table" in m and not str(m["proposer_table"]).startswith(out + "/"):
        errs.append(f"proposer_table outside {out}")
    h1 = m["h1"]
    ref_d = int(h1["reference"].split("_d")[1])
    if any(d >= ref_d for d in h1["sequence"]):
        errs.append(f"every H1 size must lie below the reference size {ref_d}")
    if h1["sequence"] != sorted(h1["sequence"], reverse=True):
        errs.append("the H1 sequence must be in descending order")
    for lv, L in m["levels"].items():
        for key in ("proposers", "selection", "gates_dir", "eval_dir"):
            if not str(L[key]).startswith(out + "/"):
                errs.append(f"{lv}: {key} = {L[key]} lies outside {out}")
        g = L["gates"]
        for d in h1["sequence"]:
            if f"trust_d{d}" not in g:
                errs.append(f"{lv}: H1 size {d} has no gate entry")
        for t in (h1["reference"], h1["anchor"], m["gate_h2_h3_h4"]):
            if t not in g:
                errs.append(f"{lv}: {t} has no gate entry")
    return errs


def check_files(m, require):
    errs = []
    if "data" in require:
        root = m["data"]["root"]
        for fam, splits in m["data"]["sizes"].items():
            for sp, n in splits.items():
                d = os.path.join(root, fam, sp)
                k = len(glob.glob(os.path.join(d, "*.h5")))
                if k != int(n):
                    errs.append(f"data: {d} holds {k} episodes, expected {n}")
    for lv, L in m["levels"].items():
        if "proposers" in require:
            try:
                p = proposer(m, lv)
                if not os.path.isfile(p):
                    errs.append(f"{lv}: selected proposer checkpoint missing: {p}")
            except (OSError, ValueError) as e:
                errs.append(f"{lv}: {e}")
        if "gates" in require:
            for gtype, n in gate_types(m, lv).items():
                miss = [k for k in range(int(n)) if not os.path.isdir(os.path.join(L["gates_dir"], f"{gtype}_s{k}"))]
                if miss:
                    errs.append(f"{lv}: {gtype}: {len(miss)} of {n} checkpoint folders missing (first s{miss[0]})")
        if "thresholds" in require:                         # the folders of scripts/v5_eval.py; meta.json is written last
            E = L["eval_dir"]
            n = max((int(v) for v in L["gates"].values()), default=0)
            na = max((int(v) for v in (L.get("ablations") or {}).values()), default=0)
            need = ["shared"] + [f"s{k}" for k in range(n)] + [f"abl_s{k}" for k in range(na)]
            miss = [d for d in need if not all(os.path.isfile(os.path.join(E, d, f)) for f in ("episodes.npz", "operating.csv", "meta.json"))]
            if miss:
                errs.append(f"{lv}: {len(miss)} of {len(need)} evaluation folders incomplete in {E} (first {miss[0]})")
    if "alpha" in require and not os.path.isfile(m["alpha_file"]):
        errs.append(f"alpha not written: {m['alpha_file']}")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--require", default="", help="comma list of: data, proposers, gates, thresholds, alpha")
    ap.add_argument("--list", default=None, help="level: print 'type<TAB>seeds' lines")
    ap.add_argument("--proposer", default=None, help="level: print the selected proposer's checkpoint")
    ap.add_argument("--get", default=None, help="dotted manifest key, e.g. data.config: print its value")
    args = ap.parse_args()
    m = load(args.manifest)
    if args.list:
        for gtype, n in gate_types(m, args.list).items():
            print(f"{gtype}\t{n}")
        return 0
    if args.get:
        v = m
        for k in args.get.split("."):
            v = v[k]
        print(v)
        return 0
    if args.proposer:
        print(proposer(m, args.proposer))
        return 0
    errs = check_manifest(m) + check_files(m, tuple(x for x in args.require.split(",") if x))
    for x in errs:
        print("MANIFEST CHECK:", x)
    n = sum(len(gate_types(m, lv)) for lv in m["levels"])
    print(("V5 MANIFEST OK" if not errs else f"V5 MANIFEST FAILED ({len(errs)} problems)")
          + f": {n} gate types over {list(m['levels'])}; required: {args.require or 'manifest only'}")
    return 0 if not errs else 1


if __name__ == "__main__":
    sys.exit(main())
