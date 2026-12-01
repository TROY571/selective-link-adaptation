"""YAML-driven experiment configs for the training / evaluation scripts (plan 7.6).

``python scripts/train_proposer.py --config configs/proposer/tf_l3.yaml`` loads the YAML mapping and
uses it as the argparse defaults (keys = argument names with underscores); explicit command-line
arguments still override it. The resolved configuration is stored with every run (config.json).
"""
from __future__ import annotations

import argparse
import sys

import yaml


def parse_with_config(ap: argparse.ArgumentParser, argv=None):
    argv = sys.argv[1:] if argv is None else argv
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    known, _ = pre.parse_known_args(argv)
    ap.add_argument("--config", default=None, help="YAML file with defaults for the arguments of this script")
    if known.config:
        cfg = yaml.safe_load(open(known.config)) or {}
        dests = {a.dest for a in ap._actions}
        unknown = sorted(set(cfg) - dests)
        if unknown:
            raise SystemExit(f"{known.config}: unknown keys {unknown}; valid keys: {sorted(dests)}")
        ap.set_defaults(**cfg)
        for a in ap._actions:           # a required / positional argument given in the YAML is satisfied
            if a.dest in cfg:
                a.required = False
                if not a.option_strings:
                    a.nargs = "?"
    return ap.parse_args(argv)
