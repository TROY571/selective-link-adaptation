"""V4 (plan amendment A1.3): the refined operating point by bisection on ID val (V4 log 2.8).

bisect_eta(passes, eta_pass, eta_fail, rounds): the 15 quantile candidates give the highest-SE passing candidate
eta_pass (Viol_trust <= alpha) and the next candidate eta_fail. Each round tests the midpoint with one closed-loop
roll-out (the `passes` callable) and keeps the half that still brackets the alpha crossing. Returns (the finest passing
threshold, the midpoints tried). Zero rounds return eta_pass: the first study's operating point.
"""
from __future__ import annotations


def bisect_eta(passes, eta_pass: float, eta_fail: float, rounds: int = 3):
    lo, hi, tried = float(eta_pass), float(eta_fail), []
    for _ in range(int(rounds)):
        mid = 0.5 * (lo + hi)
        tried.append(mid)
        if passes(mid):
            lo = mid
        else:
            hi = mid
    return lo, tried
