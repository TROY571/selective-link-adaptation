#!/usr/bin/env python
"""M7 additional analysis B (M7 log 9.2, beyond the plan): the arithmetic floor of every gate call on one CPU thread.

The PyTorch numbers of M7 log 8 are dominated by framework dispatch. Here the same per-call function (the network of
the gate call, weights of the seed-0 checkpoints) is exported to ONNX and run with ONNX Runtime on one thread:
  T_floor_net   session.run on the already normalised input of the step (state carried through the session);
  T_floor_call  numpy normalisation of the step's raw inputs + session.run + sigmoid (the deployed call without PyTorch);
  T_compile     torch.compile of the same module on the CPU, if it compiles without graph breaks (recorded either way);
  MAC           the analytic multiply-accumulate count of one call, checked against torch.utils.flop_counter on an
                unfused re-implementation of the same arithmetic (which must also reproduce the module to 1e-5).
Parity gate (must pass before a timing counts): the ONNX session reproduces the gate's own risk() / the proposer's act()
on the replayed ID-test episode, step by step, max |difference| <= 1e-5. A gate failing parity gets no floor.

  python scripts/profile_floor.py runs/v3s_meta/l_main/eval --tag s0 --out runs/v3s_meta/m7/floor --repeat 0
  python scripts/profile_floor.py --tables runs/v3s_meta/m7/floor --latency runs/v3s_meta/m7/latency.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

import profile_gate as pg  # noqa: E402
from src.gate.gates import LearnedGate, StatefulGate  # noqa: E402
from src.gate.models import GRUGate, TrustStateGate, WindowMLPGate, apply_regime  # noqa: E402
from src.profiling.timing import quantiles, versions  # noqa: E402
from src.proposer.learned import TorchProposer  # noqa: E402
from src.proposer.models import MLPProposer, TransformerProposer  # noqa: E402

PARITY_TOL = 1e-5              # gates: |risk_ORT - risk_torch| over the episode
PARITY_TOL_PROP = 1e-4         # proposers: the action must match at every step; the confidence (softmax maximum) to 1e-4


# ----------------------------------------------------------------------------- export wrappers (the per-call function)
class TrustStep(nn.Module):
    """TrustStateGate.step: (x_t [B, 18], h [1, B, d]) -> (violation logit [B], h')."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, h):
        out, h2 = self.m.step(x, h)
        return out["viol"], h2


class NoMemStep(nn.Module):
    """TrustStateGate.step without recurrence (the no-memory gate): x_t [B, 18] -> violation logit [B]."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m.step(x, None)[0]["viol"]


class WindowNet(nn.Module):
    """GRUGate / WindowMLPGate: x [B, L, 18] -> violation logit [B]."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)["viol"]


class ProposerNet(nn.Module):
    """Proposer network: h [B, L, F] -> logits [B, 26]."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, h):
        return self.m(h)


def wrap(obj):
    """(wrapper module on the CPU in eval mode, example inputs, kind, state dimension or None)."""
    if isinstance(obj, StatefulGate):
        m = obj.model
        if isinstance(m, GRUGate):                                    # V4 raw_full: GRUGate.step, state [layers, B, d]
            return TrustStep(m).cpu().eval(), (torch.zeros(1, 18), torch.zeros(m.gru.num_layers, 1, m.d)), "step", m.d
        if m.recurrent:
            return TrustStep(m).cpu().eval(), (torch.zeros(1, 18), torch.zeros(1, 1, m.d)), "step", m.d
        return NoMemStep(m).cpu().eval(), (torch.zeros(1, 18),), "nomem", None
    if isinstance(obj, LearnedGate):
        return WindowNet(obj.model).cpu().eval(), (torch.zeros(1, obj.L, 18),), "window", None
    if isinstance(obj, TorchProposer):
        return ProposerNet(obj.model).cpu().eval(), (torch.zeros(1, obj.L, obj.model.mask.numel()),), "proposer", None
    raise TypeError(type(obj))


def export_onnx(wrapper, args, path):
    """torch.onnx.export with the dynamo exporter (the default of torch 2.11); the TorchScript exporter as the
    recorded fallback. Returns the exporter name."""
    names = ["x", "h"][:len(args)] if not isinstance(wrapper, ProposerNet) else ["h"]
    outs = ["viol", "h_out"] if isinstance(wrapper, TrustStep) else (["logits"] if isinstance(wrapper, ProposerNet) else ["viol"])
    try:
        torch.onnx.export(wrapper, args, path, dynamo=True, input_names=names, output_names=outs, external_data=False)
        return "dynamo"
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {str(e)[:200]}"
        torch.onnx.export(wrapper, args, path, dynamo=False, opset_version=17, input_names=names, output_names=outs)
        return f"torchscript (dynamo failed: {err})"


def session(path):
    """ONNX Runtime on one thread: the settings of M7 log 9.2 step 3 (ORT threading documentation)."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    so.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


# ----------------------------------------------------------------------------- the inputs of every step, as risk()/act() build them
def _np(t):
    return None if t is None else t.detach().cpu().numpy().astype(np.float32)


def raw_step(rep, t):
    """The raw gate input of step t before the regime and the normalisation: [1, 18]."""
    return np.concatenate([rep["features"][:, t], rep["u_ai"][:, t, None].astype(np.float32),
                           rep["conf"][:, t, None].astype(np.float32)], -1)


def norm_step(gate, x):
    return ((apply_regime(x, gate.regime_kmh) - _np(gate.mean)) / _np(gate.std)).astype(np.float32)


def raw_window(rep, t, L):
    """The raw window input of LearnedGate.risk at step t (last L steps, zero-padded at the episode start): [1, L, 18]."""
    lo = max(0, t + 1 - L)
    f = rep["features"][:, lo:t + 1]
    extra = np.stack([rep["u_ai"][:, lo:t + 1].astype(np.float32), rep["conf"][:, lo:t + 1].astype(np.float32)], -1)
    x = np.concatenate([f, extra], -1)
    if x.shape[1] < L:
        x = np.concatenate([np.zeros((x.shape[0], L - x.shape[1], x.shape[2]), np.float32), x], 1)
    return x


def norm_window(gate, x):
    return ((apply_regime(x, gate.regime_kmh) - _np(gate.mean)) / _np(gate.std)).astype(np.float32)


def raw_hist(rep, t, L):
    """The feature history input of TorchProposer.act at step t: [1, L, F], zero-padded at the start."""
    h = rep["features"][:, max(0, t + 1 - L):t + 1]
    if h.shape[1] < L:
        h = np.concatenate([np.zeros((h.shape[0], L - h.shape[1], h.shape[2]), np.float32), h], 1)
    return h.astype(np.float32)


def norm_hist(prop, h):
    if prop.mean is None:
        return h
    return ((h - _np(prop.mean)) / _np(prop.std)).astype(np.float32)


def sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


# ----------------------------------------------------------------------------- parity and timing
def torch_risks(gate, prop, rep, N):
    """The gate's own risk() on the replayed episode (the evaluated path), on the CPU."""
    gate.reset(1)
    out = np.zeros(N, np.float32)
    for t in range(N):
        prop.last_conf = rep["conf"][:, t]
        ctx = {"t": t, "features": rep["features"][:, t], "feature_hist": rep["features"][:, :t + 1]}
        out[t] = gate.risk(ctx, rep["u_ai"][:, t], rep["u_safe"][:, t])[0]
    return out


def ort_risks(sess, kind, gate, rep, N, d):
    """The ONNX session over the episode, state carried in the session: the risks per step."""
    out = np.zeros(N, np.float32)
    layers = gate.model.gru.num_layers if isinstance(getattr(gate, "model", None), GRUGate) else 1   # raw_full: [layers, 1, d]
    h = np.zeros((layers, 1, d), np.float32) if kind == "step" else None
    for t in range(N):
        if kind == "step":
            v, h = sess.run(None, {"x": norm_step(gate, raw_step(rep, t)), "h": h})
        elif kind == "nomem":
            v = sess.run(None, {"x": norm_step(gate, raw_step(rep, t))})[0]
        else:
            v = sess.run(None, {"x": norm_window(gate, raw_window(rep, t, gate.L))})[0]
        out[t] = sigmoid(v)[0]
    return out


def ort_proposer(sess, prop, rep, N):
    a = np.zeros(N, np.int32)
    conf = np.zeros(N, np.float32)
    for t in range(N):
        logits = sess.run(None, {"h": norm_hist(prop, raw_hist(rep, t, prop.L))})[0]
        e = np.exp(logits - logits.max(-1, keepdims=True))
        p = e / e.sum(-1, keepdims=True)
        a[t], conf[t] = int(logits.argmax(-1)[0]) + prop.mcs_min, p.max(-1)[0]
    return a, conf


def torch_proposer(prop, rep, N):
    a = np.zeros(N, np.int32)
    conf = np.zeros(N, np.float32)
    for t in range(N):
        aa, cc = prop.act({"feature_hist": rep["features"][:, :t + 1]})
        a[t], conf[t] = aa[0], cc[0]
    return a, conf


def time_loop(fn, n, warmup):
    for _ in range(warmup):
        fn()
    w = np.empty(n, np.float64)
    for i in range(n):
        t0 = time.perf_counter_ns()
        fn()
        w[i] = (time.perf_counter_ns() - t0) / 1e6
    return w.tolist()


def floor_closures(sess, kind, obj, rep, N, d):
    """(net_fn, call_fn): net = session.run on precomputed normalised inputs; call = normalisation + run + sigmoid.
    Both cycle through the episode's steps and reset the state at t = 0."""
    st = {"t": 0, "h": None}
    layers = obj.model.gru.num_layers if isinstance(getattr(obj, "model", None), GRUGate) else 1
    if kind == "step":
        pre = [norm_step(obj, raw_step(rep, t)) for t in range(N)]

        def net():
            t = st["t"]
            if t == 0:
                st["h"] = np.zeros((layers, 1, d), np.float32)
            _, st["h"] = sess.run(None, {"x": pre[t], "h": st["h"]})
            st["t"] = (t + 1) % N

        def call():
            t = st["t"]
            if t == 0:
                st["h"] = np.zeros((layers, 1, d), np.float32)
            v, st["h"] = sess.run(None, {"x": norm_step(obj, raw_step(rep, t)), "h": st["h"]})
            sigmoid(v)
            st["t"] = (t + 1) % N
    elif kind == "nomem":
        pre = [norm_step(obj, raw_step(rep, t)) for t in range(N)]

        def net():
            t = st["t"]
            sess.run(None, {"x": pre[t]})
            st["t"] = (t + 1) % N

        def call():
            t = st["t"]
            sigmoid(sess.run(None, {"x": norm_step(obj, raw_step(rep, t))})[0])
            st["t"] = (t + 1) % N
    elif kind == "window":
        pre = [norm_window(obj, raw_window(rep, t, obj.L)) for t in range(N)]

        def net():
            t = st["t"]
            sess.run(None, {"x": pre[t]})
            st["t"] = (t + 1) % N

        def call():
            t = st["t"]
            sigmoid(sess.run(None, {"x": norm_window(obj, raw_window(rep, t, obj.L))})[0])
            st["t"] = (t + 1) % N
    else:
        pre = [norm_hist(obj, raw_hist(rep, t, obj.L)) for t in range(N)]

        def net():
            t = st["t"]
            sess.run(None, {"h": pre[t]})
            st["t"] = (t + 1) % N

        def call():
            t = st["t"]
            logits = sess.run(None, {"h": norm_hist(obj, raw_hist(rep, t, obj.L))})[0]
            e = np.exp(logits - logits.max(-1, keepdims=True))
            (e / e.sum(-1, keepdims=True)).max(-1)
            logits.argmax(-1)
            st["t"] = (t + 1) % N
    return net, call


def compile_timing(wrapper, args, kind, d, N, n, warmup):
    """torch.compile on the CPU (inductor): graph breaks counted first; timed only without breaks."""
    import torch._dynamo
    import torch._inductor.config as icfg
    icfg.cpp_cache_precompile_headers = False      # the header cache shells out to an openssl binary lab245 lacks
    torch._dynamo.reset()
    res = {"graph_breaks": None, "compiled": False, "error": None, "compile_s": None}
    try:
        ex = torch._dynamo.explain(wrapper)(*args)
        res["graph_breaks"] = int(ex.graph_break_count)
        res["break_reasons"] = [str(getattr(b, "reason", b))[:200] for b in getattr(ex, "break_reasons", [])]
        if ex.graph_break_count:
            return res, None
        cm = torch.compile(wrapper)
        t0 = time.time()
        with torch.no_grad():
            cm(*args)
        res["compile_s"] = time.time() - t0
        st = {"t": 0, "h": None}
        x0 = args[0]

        def call():
            t = st["t"]
            if kind == "step":
                if t == 0:
                    st["h"] = torch.zeros(1, 1, d)
                _, st["h"] = cm(x0, st["h"])
            else:
                cm(*args)
            st["t"] = (t + 1) % N
        with torch.no_grad():
            w = time_loop(call, n, warmup)
        res["compiled"] = True
        return res, w
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        return res, None
    finally:
        torch._dynamo.reset()


# ----------------------------------------------------------------------------- operation count: analytic, verified by the counter
def mac_analytic(obj):
    """Multiply-accumulates of one call of the decision path (linear / matmul parts; LayerNorm, tanh, sigmoid, softmax
    are listed as 'other'). The gates' gain and defer heads are not part of the decision (the gate scores with the
    violation head) and the ONNX export drops them, so they are not counted."""
    m = getattr(obj, "model", obj)
    if isinstance(m, TrustStateGate):
        proj, head, emb, d = m.phi[0].out_features, m.mlp[0].out_features, m.emb.embedding_dim, m.d
        parts = {"phi": 16 * proj, "gru_step" if m.recurrent else "lin": (3 * d * (proj + d)) if m.recurrent else proj * d,
                 "head_mlp": (d + emb) * head, "viol_head": head}       # the decision uses the violation head only
        other = f"LayerNorm({proj}), tanh({proj}), GRU gates sigmoid/tanh({3 * d}), ReLU({head}), sigmoid(1), embedding lookup"
    elif isinstance(m, GRUGate):
        L, hid, layers = (1 if isinstance(obj, StatefulGate) else obj.L), m.gru.hidden_size, m.gru.num_layers   # raw_full: one step per call
        parts = {"inp": L * 18 * hid, "gru": L * layers * 3 * hid * (hid + hid), "out": hid * hid, "viol_head": hid}
        other = f"ReLU, GRU gates over {L} steps x {layers} layers"
    elif isinstance(m, WindowMLPGate):
        hid, W = m.net[0].out_features, m.window
        parts = {"net": 18 * W * hid + hid * hid, "viol_head": hid}
        other = "ReLU"
    elif isinstance(m, TransformerProposer):
        L, d, layers, Fn = m.pos.shape[0], m.inp.out_features, len(m.enc.layers), m.inp.in_features
        ff = m.enc.layers[0].linear1.out_features
        parts = {"inp": L * Fn * d, "attention_proj": layers * 4 * L * d * d, "attention_scores": layers * 2 * L * L * d,
                 "feed_forward": layers * 2 * L * d * ff, "head": d * m.head.out_features}
        other = f"LayerNorm x {2 * layers + 1}, softmax({layers} x {m.enc.layers[0].self_attn.num_heads} x {L}x{L}), ReLU"
    elif isinstance(m, MLPProposer):
        hid = m.net[0].out_features
        parts = {"net": m.net[0].in_features * hid + hid * m.net[2].out_features + m.net[2].out_features * m.net[4].out_features}
        other = "ReLU x 2"
    else:
        raise TypeError(type(m))
    return {"parts": parts, "mac": int(sum(parts.values())), "other": other}


def unfused_forward(obj, args):
    """The same arithmetic as the module with explicit linear / matmul calls (so that the FLOP counter sees every
    multiply-accumulate); used only for the count check. Returns the module's main output."""
    m = getattr(obj, "model", obj)
    if isinstance(m, TrustStateGate):
        x, h = args[0], (args[1] if len(args) > 1 else None)
        z = torch.tanh(F.layer_norm(F.linear(x[:, :16] * m.mask, m.phi[0].weight, m.phi[0].bias), (m.phi[1].normalized_shape[0],),
                                    m.phi[1].weight, m.phi[1].bias, m.phi[1].eps))
        if m.recurrent:
            g = m.gru
            hp = h[0]
            gi = F.linear(z, g.weight_ih_l0, g.bias_ih_l0)
            gh = F.linear(hp, g.weight_hh_l0, g.bias_hh_l0)
            i_r, i_z, i_n = gi.chunk(3, -1)
            h_r, h_z, h_n = gh.chunk(3, -1)
            r, zg = torch.sigmoid(i_r + h_r), torch.sigmoid(i_z + h_z)
            n = torch.tanh(i_n + r * h_n)
            xi = (1 - zg) * n + zg * hp
        else:
            xi = torch.tanh(F.linear(z, m.lin.weight, m.lin.bias))
        e = m.emb(m._action(x))
        hh = torch.relu(F.linear(torch.cat([xi, e], -1), m.mlp[0].weight, m.mlp[0].bias))
        return F.linear(hh, m.heads.viol.weight, m.heads.viol.bias).squeeze(-1)
    if isinstance(m, GRUGate):
        x = args[0]
        x = x[:, None] if x.dim() == 2 else x                                   # raw_full step: x_t [1, 18] -> [1, 1, 18]
        h = torch.relu(F.linear(x * m.mask, m.inp.weight, m.inp.bias))          # [1, L, hid]
        g = m.gru
        for layer in range(g.num_layers):
            w_ih, w_hh = getattr(g, f"weight_ih_l{layer}"), getattr(g, f"weight_hh_l{layer}")
            b_ih, b_hh = getattr(g, f"bias_ih_l{layer}"), getattr(g, f"bias_hh_l{layer}")
            hp = args[1][layer] if len(args) > 1 else torch.zeros(x.shape[0], g.hidden_size)   # carried state (raw_full)
            outs = []
            for t in range(h.shape[1]):
                gi, gh = F.linear(h[:, t], w_ih, b_ih), F.linear(hp, w_hh, b_hh)
                i_r, i_z, i_n = gi.chunk(3, -1)
                h_r, h_z, h_n = gh.chunk(3, -1)
                r, zg = torch.sigmoid(i_r + h_r), torch.sigmoid(i_z + h_z)
                n = torch.tanh(i_n + r * h_n)
                hp = (1 - zg) * n + zg * hp
                outs.append(hp)
            h = torch.stack(outs, 1)
        o = torch.relu(F.linear(h[:, -1], m.out[0].weight, m.out[0].bias))
        return F.linear(o, m.heads.viol.weight, m.heads.viol.bias).squeeze(-1)
    if isinstance(m, WindowMLPGate):
        x = (args[0] * m.mask)[:, -m.window:]
        return m.heads.viol(m.net(x.reshape(x.shape[0], -1))).squeeze(-1)     # linear layers only; violation head only
    if isinstance(m, TransformerProposer):
        x = args[0]
        h = F.linear(x * m.mask, m.inp.weight, m.inp.bias) + m.pos[-x.shape[1]:]
        for layer in m.enc.layers:                                             # pre-norm encoder block, explicit attention
            a = layer.self_attn
            y = F.layer_norm(h, (h.shape[-1],), layer.norm1.weight, layer.norm1.bias, layer.norm1.eps)
            qkv = F.linear(y, a.in_proj_weight, a.in_proj_bias)
            q, k, v = qkv.chunk(3, -1)
            B, L, D = q.shape
            nh = a.num_heads
            q, k, v = (t.reshape(B, L, nh, D // nh).transpose(1, 2) for t in (q, k, v))
            att = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) / (D // nh) ** 0.5, -1)
            o = torch.matmul(att, v).transpose(1, 2).reshape(B, L, D)
            h = h + F.linear(o, a.out_proj.weight, a.out_proj.bias)
            y = F.layer_norm(h, (D,), layer.norm2.weight, layer.norm2.bias, layer.norm2.eps)
            h = h + F.linear(torch.relu(F.linear(y, layer.linear1.weight, layer.linear1.bias)), layer.linear2.weight, layer.linear2.bias)
        return F.linear(F.layer_norm(h[:, -1], (h.shape[-1],), m.norm.weight, m.norm.bias, m.norm.eps), m.head.weight, m.head.bias)
    if isinstance(m, MLPProposer):
        return m(args[0])
    raise TypeError(type(m))


def flop_check(obj, wrapper, args):
    """{'mac', 'parts', 'counter_flops', 'check', 'unfused_max_diff'}: counter FLOPs of the unfused arithmetic against
    2 x the analytic MAC, and the unfused output against the module's."""
    from torch.utils.flop_counter import FlopCounterMode
    a = mac_analytic(obj)
    with torch.no_grad():
        ref = wrapper(*args)
        ref = ref[0] if isinstance(ref, tuple) else ref
        with FlopCounterMode(display=False) as fc:
            out = unfused_forward(obj, args)
        flops = int(fc.get_total_flops())
    diff = float((out - ref).abs().max())
    a.update({"counter_flops": flops, "check": "exact" if flops == 2 * a["mac"] else f"counter {flops} != 2 x {a['mac']}",
              "unfused_max_diff": diff})
    return a


# ----------------------------------------------------------------------------- main
def profile_floor(name, obj, prop, rep, N, args, out_dir):
    t0 = time.time()
    wrapper, ex, kind, d = wrap(obj)
    path = os.path.join(out_dir, f"{name}.onnx")
    res = {"gate": name, "kind": kind, "repeat": args.repeat, "n": args.n, "warmup": args.warmup, "threads": torch.get_num_threads()}
    try:
        res["exporter"] = export_onnx(wrapper, ex, path)
        sess = session(path)
        if kind == "proposer":
            a_t, c_t = torch_proposer(obj, rep, N)
            a_o, c_o = ort_proposer(sess, obj, rep, N)
            res["parity"] = {"max_abs_diff": float(np.abs(c_t - c_o).max()), "action_mismatches": int((a_t != a_o).sum()), "steps": N}
            ok = res["parity"]["max_abs_diff"] <= PARITY_TOL_PROP and res["parity"]["action_mismatches"] == 0
        else:
            r_t = torch_risks(obj, prop, rep, N)
            r_o = ort_risks(sess, kind, obj, rep, N, d)
            res["parity"] = {"max_abs_diff": float(np.abs(r_t - r_o).max()), "steps": N}
            ok = res["parity"]["max_abs_diff"] <= PARITY_TOL
        res["parity"]["ok"] = bool(ok)
        res["onnx_bytes"] = os.path.getsize(path)
        if ok:
            net, call = floor_closures(sess, kind, obj, rep, N, d)
            wn, wc = time_loop(net, args.n, args.warmup), time_loop(call, args.n, args.warmup)
            res["T_floor_net"], res["T_floor_call"] = quantiles(wn), quantiles(wc)
            if getattr(args, "raw", False):                      # record D4 (V5 log 38): the raw per-call times
                res["_raw"] = {"T_floor_net": wn, "T_floor_call": wc}
        else:
            res["T_floor_net"] = res["T_floor_call"] = None
        if not args.no_compile:
            c, w = compile_timing(wrapper, ex, kind, d, N, args.n, args.warmup)
            res["compile"] = c
            res["T_compile"] = quantiles(w) if w is not None else None
            if w is not None and getattr(args, "raw", False):
                res.setdefault("_raw", {})["T_compile"] = w
        res["flops"] = flop_check(obj, wrapper, ex)
    except Exception:  # noqa: BLE001
        res["error"] = traceback.format_exc()[-1500:]
    res["seconds"] = time.time() - t0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("m5_eval_dir", nargs="?")
    ap.add_argument("--tag", default="s0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--gates", nargs="*", default=None, help="subset (default: every learned gate of the tag + the proposer)")
    ap.add_argument("--label", default=None, help="name under which the proposer is stored (proposer_lvl1 for the level-1 folder)")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--tables", default=None, help="aggregate <dir>/floor_*.json into floor.csv, parity.csv, flops.csv, table_floor.txt")
    ap.add_argument("--latency", default=None, help="M7 latency.csv (PyTorch T_gate on the CPU) for the comparison column of the table")
    ap.add_argument("--raw", action="store_true", help="also write every per-call time to rawfloor_<label>_r<repeat>.npz (record D4, V5 log 38)")
    args = ap.parse_args()
    if args.tables:
        return tables(args.tables, args.latency)
    assert args.m5_eval_dir and args.out
    from src.utils.proc import set_title
    set_title(f"m7floor-r{args.repeat}")
    torch.set_num_threads(args.threads)
    device = "cpu"
    meta5 = json.load(open(os.path.join(args.m5_eval_dir, f"meta_{args.tag}.json")))
    a5 = meta5["args"]
    files = pg.list_files(a5["root"], "id", "test")
    batch, info = pg.load_episodes([files[args.episode]])
    N = batch.bler.shape[1]
    prop = pg.load_proposer(a5["proposer"], int(info["labels_cfg"]["mcs_min"]), device)
    rep, _ = pg.replay_inputs(batch, info, prop, device)
    specs = list(a5["gates"])
    names = [s.split("=")[0] for s in specs]
    learned = [n for n, s in zip(names, specs) if "=" in s]
    wanted = args.gates or (learned + ["proposer"])
    os.makedirs(args.out, exist_ok=True)
    code = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    import onnxruntime as ort
    import onnx
    prov = {"m5_eval_dir": args.m5_eval_dir, "tag": args.tag, "proposer": a5["proposer"], "episode": os.path.basename(files[args.episode]),
            "code_version": code, "versions": {**versions(), "onnxruntime": ort.__version__, "onnx": onnx.__version__},
            "ort_providers": ["CPUExecutionProvider"], "args": vars(args), "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    for name in wanted:
        if name == "proposer":
            label = args.label or "proposer"
            res = profile_floor(label, prop, prop, rep, N, args, args.out)
            res["checkpoint"] = a5["proposer"]
        else:
            if name not in names or "=" not in specs[names.index(name)]:
                print(f"[m7b] {name}: no network to export (rule or confidence gate); skipped", flush=True)
                continue
            spec = specs[names.index(name)]
            gate = pg.make_gate(spec, prop, device)
            if gate.score != "viol":
                print(f"[m7b] {name}: score {gate.score} not exported; skipped", flush=True)
                continue
            res = profile_floor(name, gate, prop, rep, N, args, args.out)
            res["checkpoint"] = spec.split("=", 1)[1]
            label = name
        res["provenance"] = prov
        raw = res.pop("_raw", None)
        json.dump(res, open(os.path.join(args.out, f"floor_{label}_r{args.repeat}.json"), "w"), indent=1, default=str)
        if raw:
            np.savez_compressed(os.path.join(args.out, f"rawfloor_{label}_r{args.repeat}.npz"),
                                **{k: np.asarray(v, np.float64) for k, v in raw.items()})
        if "error" in res:
            print(f"[m7b] {label:14s} r{args.repeat}: ERROR {res['error'].strip().splitlines()[-1][:160]}", flush=True)
            continue
        p = res["parity"]
        q = res["T_floor_call"]
        c = res.get("compile", {})
        print(f"[m7b] {label:14s} r{args.repeat}: {res['exporter'][:11]}; parity max|d| {p['max_abs_diff']:.1e} {'ok' if p['ok'] else 'FAILED'}; "
              + (f"T_floor_call median {q['median']:.4f} ms p99 {q['p99']:.4f}; net {res['T_floor_net']['median']:.4f}; " if q else "no timing; ")
              + f"compile {'ok %.4f' % res['T_compile']['median'] if res.get('T_compile') else 'breaks=%s' % c.get('graph_breaks')}; "
              f"MAC {res['flops']['mac']} ({res['flops']['check']}); {res['seconds']:.0f}s", flush=True)


def tables(d, latency_csv):
    rows, prow, frow = [], [], []
    for f in sorted(glob.glob(os.path.join(d, "floor_*.json"))):
        r = json.load(open(f))
        if "error" in r:
            prow.append({"gate": r["gate"], "repeat": r["repeat"], "error": r["error"].strip().splitlines()[-1][:200]})
            continue
        for key in ("T_floor_net", "T_floor_call", "T_compile"):
            q = r.get(key)
            if q:
                rows.append({"gate": r["gate"], "quantity": key, "repeat": r["repeat"], **q})
        prow.append({"gate": r["gate"], "repeat": r["repeat"], "exporter": r["exporter"], "onnx_bytes": r["onnx_bytes"],
                     **{f"parity_{k}": v for k, v in r["parity"].items()},
                     "compile_graph_breaks": r.get("compile", {}).get("graph_breaks"), "compile_error": r.get("compile", {}).get("error")})
        if r["repeat"] == 0 or not any(x["gate"] == r["gate"] for x in frow):
            fl = r["flops"]
            frow.append({"gate": r["gate"], "mac": fl["mac"], "counter_flops": fl["counter_flops"], "check": fl["check"],
                         "unfused_max_diff": fl["unfused_max_diff"], "other": fl["other"], **{f"mac_{k}": v for k, v in fl["parts"].items()}})
    t = pd.DataFrame(rows)
    agg = t.groupby(["gate", "quantity"]).agg(
        repeats=("repeat", "nunique"), n=("n", "first"),
        median=("median", "median"), median_min=("median", "min"), median_max=("median", "max"),
        p95=("p95", "median"), p95_min=("p95", "min"), p95_max=("p95", "max"),
        p99=("p99", "median"), p99_min=("p99", "min"), p99_max=("p99", "max"), mean=("mean", "median")).reset_index()
    order = {g: i for i, g in enumerate(pg.GATE_ORDER)}
    agg["order"] = agg.gate.map(order).fillna(99)
    agg = agg.sort_values(["order", "quantity"]).drop(columns="order")
    agg.to_csv(os.path.join(d, "floor.csv"), index=False)
    pd.DataFrame(prow).to_csv(os.path.join(d, "parity.csv"), index=False)
    fl = pd.DataFrame(frow)
    fl["order"] = fl.gate.map(order).fillna(99)
    fl = fl.sort_values("order").drop(columns="order")
    fl.to_csv(os.path.join(d, "flops.csv"), index=False)
    lat = {}
    if latency_csv and os.path.isfile(latency_csv):
        L = pd.read_csv(latency_csv)
        L = L[(L.device == "cpu") & (L.quantity == "T_gate") & (L.clock == "wall")]
        lat = {r.gate: float(r["median"]) for _, r in L.iterrows()}
    lines = ["M7 log 9.2 (beyond the plan): the arithmetic floor on one CPU thread; ms per call, median over repeats of the per-call",
             "median [p99] of N calls; PyTorch = M7 log 8 (T_gate, CPU one thread); ORT = ONNX Runtime one thread; MAC = multiply-accumulates per call",
             f"{'gate':14s} {'MAC':>10s} | {'PyTorch':>8s} | {'ORT call':>8s} {'[p99]':>8s} | {'ORT net':>8s} | {'compile':>8s} | {'PyTorch/ORT call':>16s} | parity"]
    for g in pg.ordered(agg.gate):
        def q(key):
            s = agg[(agg.gate == g) & (agg.quantity == key)]
            return (float(s.iloc[0]["median"]), float(s.iloc[0].p99)) if len(s) else (np.nan, np.nan)
        call, net, comp = q("T_floor_call"), q("T_floor_net"), q("T_compile")
        mac = int(fl[fl.gate == g].iloc[0].mac) if (fl.gate == g).any() else -1
        pt = lat.get(g, np.nan)
        par = pd.DataFrame(prow)
        pm = par[par.gate == g].parity_max_abs_diff.max() if "parity_max_abs_diff" in par else np.nan
        lines.append(f"{g:14s} {mac:10d} | {pt:8.4f} | {call[0]:8.4f} {call[1]:8.4f} | {net[0]:8.4f} | {comp[0]:8.4f} | {pt / call[0] if call[0] else np.nan:16.1f} | {pm:.1e}")
    lines.append("references (M7 log 3.6): PDSCH slot 0.5 ms; transmission opportunity 5 ms. Descriptive; beyond the plan (M7 log 9).")
    open(os.path.join(d, "table_floor.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[m7b] wrote {d}/floor.csv, parity.csv, flops.csv, table_floor.txt")


if __name__ == "__main__":
    main()
