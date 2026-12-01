"""Build configs/data/m2_munich_v5.yaml for the confirmatory study (plan amendment A2.1, revision 1: completely new data).

The v3s configuration (the development study's data) with
  * a new experiment name and base seed (--seed; A2.1: the first of 20261016, 20261017, ... without a seed collision,
    found by scripts/v5_seed_check.py --search) -> every episode seed, route and draw is new;
  * id / mild / hard exactly as in v3s (train / val / test, ID val topped up to 500);
  * the four single-factor families of configs/data/m2_munich_v4.yaml (test only);
  * a new split salt (revision 2: an independent tile partition) and a new frozen-routes file; everything else identical
    (scene, drops, network, acceptance rules, tile size and split fractions, labels).
Checks after writing: the YAML parses; exactly the expected keys differ from v3s; the families equal their sources.
    python scripts/make_v5_config.py --seed 20261016
"""
import argparse
import sys

import yaml

V3S, V4, OUT = "configs/data/m2_munich_v3s.yaml", "configs/data/m2_munich_v4.yaml", "configs/data/m2_munich_v5.yaml"
NL = chr(10)


def replace_once(text, old, new):
    assert text.count(old) == 1, (old[:60], text.count(old))
    return text.replace(old, new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    v3s, v4 = open(V3S, encoding="utf-8").read(), open(V4, encoding="utf-8").read()
    t = v3s
    t = replace_once(t, "  name: m2_munich_v3s     # v3 SCALE-UP",
                     "  name: m2_munich_v5     # A2 confirmatory study (completely new data, revision 1); was m2_munich_v3s = v3 SCALE-UP")
    t = replace_once(t, "  seed: 20261003          # v3s: new base seed",
                     f"  seed: {args.seed}          # A2.1: the first base seed from 20261016 upward without a seed collision (scripts/v5_seed_check.py --search); was v3s: new base seed")
    t = replace_once(t, "routes_file: data/processed/routes/m2_munich_v3s.npz",
                     "routes_file: data/processed/routes/m2_munich_v5.npz")
    t = replace_once(t, "  split_salt: 0",
                     "  split_salt: 1           # A2.1 revision 2: a new tile partition, independent of the development" + NL
                     + "                          # study's test tiles (measured: 15 % of the new test tiles were old test tiles = chance)")
    j = v4.index("  # V4 single-factor shift families")
    t = t.rstrip(NL) + NL + v4[j:].rstrip(NL) + NL
    open(OUT, "w", encoding="utf-8", newline=NL).write(t)

    # ---- checks
    a, b, c = (yaml.safe_load(open(p, encoding="utf-8")) for p in (V3S, V4, OUT))
    assert set(c["families"]) == {"id", "mild", "hard", "f_delay", "f_cqi", "f_mobility", "f_load"}, set(c["families"])
    for f in ("id", "mild", "hard"):
        assert c["families"][f] == a["families"][f], f
    for f in ("f_delay", "f_cqi", "f_mobility", "f_load"):
        assert c["families"][f] == b["families"][f], f
    expect = {("experiment", "name"), ("experiment", "seed"), ("episode", "routes_file"), ("route", "split_salt")}
    diffs = set()
    for k in set(a) | set(c):
        if k == "families":
            continue
        if isinstance(a.get(k), dict) and isinstance(c.get(k), dict):
            for kk in set(a[k]) | set(c[k]):
                if a[k].get(kk) != c[k].get(kk):
                    diffs.add((k, kk))
        elif a.get(k) != c.get(k):
            diffs.add((k,))
    assert diffs == expect, sorted(diffs)
    sizes = {f: c["families"][f]["splits"] for f in c["families"]}
    print(f"wrote {OUT}: seed {c['experiment']['seed']}; splits {sizes}; other keys identical to v3s except {sorted(expect)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
