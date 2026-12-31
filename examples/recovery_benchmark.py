"""Compare recovery_calls=0/4 on analytic saddles. No DFT or checkpoint files.

Use --stress for the additional families, including rapid rotations. These are
parameter sweeps on synthetic surfaces, not independent reaction samples.
"""
import argparse
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from numpy.linalg import norm

from scheme_c import Controls, core, run


SEED = 20261231
T = core.basis(3)
I = np.eye(6)


def rotating(a, b, w, W):
    """Rotate the unstable plane by w @ z[2:]. Only the origin is stationary."""
    def potential(z):
        x, y = z[:2]
        theta = w @ z[2:]
        c, s = np.cos(theta), np.sin(theta)
        u, v = c*x+s*y, -s*x+c*y
        grad = np.r_[-a*u*c-b*v*s, -a*u*s+b*v*c, W@z[2:]-(a+b)*w*u*v]
        return .5*(-a*u*u+b*v*v+z[2:]@W@z[2:]), grad
    return potential


def sweep(offset):
    for angle in range(0, 91, 3):
        w = np.array([np.deg2rad(angle)/.8, 0., 0., 0.])
        x = np.array([offset, -offset, 1.55, 0., 0., 0.])
        yield rotating(1., 3., w, 2*I[2:, 2:]), x, I[:, :2]


def quadratics():
    rng = np.random.default_rng(SEED)
    for _ in range(80):
        Q = np.linalg.qr(rng.normal(size=(6, 6)))[0]
        eig = np.exp(rng.uniform(np.log(.5), np.log(20), 6))
        eig[0] *= -1
        H = (Q*eig) @ Q.T
        x = rng.normal(size=6)*.12
        D = Q[:, :2].copy()
        D[:, 0] += rng.normal(size=6)*.15
        yield (lambda z, H=H: (.5*z@(H@z), H@z)), x, D


def variants():
    rng = np.random.default_rng(SEED)
    for _ in range(240):
        a, b, c = np.exp(rng.uniform(np.log(.45), np.log(15), 3))
        w = np.r_[rng.uniform(.1, 1.9), 0., 0., 0.]
        x = np.r_[rng.normal(size=2)*.05, rng.uniform(.5, 1.5), 0., 0., 0.]
        yield rotating(a, b, w, c*I[2:, 2:]), x, I[:, :2]


def anisotropic(count, lo, hi, spin_min, spin_max, scale):
    rng = np.random.default_rng(SEED)
    for _ in range(count):
        curvatures = np.exp(rng.uniform(np.log(lo), np.log(hi), 6))
        w = rng.normal(size=4)
        w = w/norm(w)*rng.uniform(spin_min, spin_max)
        f = rotating(*curvatures[:2], w, np.diag(curvatures[2:]))
        yield f, rng.normal(size=6)*scale, I[:, :2]


def double_well(Q, a, width, k, bend):
    """In the Q basis the two minima are at (+/-width, bend*width**2).

    Stationarity in the five stable directions forces v=bend*u**2.
    The remaining derivative has just three roots. Only zero is a saddle.
    """
    def potential(z):
        q = Q.T @ z
        u = q[0]
        residual = q[1:] - bend*u**2
        dv = k*residual
        energy = a*u**2*(.25*(u/width)**2-.5) + .5*residual@dv
        du = a*u*((u/width)**2-1.) - 2*u*(bend@dv)
        return energy, Q @ np.r_[du, dv]
    return potential


def held_out_wells():
    """Separate nonlinear family, with fixed settings and a separate seed."""
    rng = np.random.default_rng(SEED+1)
    for _ in range(128):
        Q = np.linalg.qr(rng.normal(size=(6, 6)))[0]
        a, width = np.exp(rng.uniform(np.log(.5), np.log(8))), rng.uniform(.6, 1.4)
        k = np.exp(rng.uniform(np.log(.5), np.log(10), 5))
        bend = rng.normal(size=5)*.25
        potential = double_well(Q, a, width, k, bend)
        u = rng.uniform(-.3, .3)
        x = Q @ np.r_[u, bend*u**2 + rng.normal(size=5)*.1]
        D = Q[:, :2] + rng.normal(size=(6, 2))*.1
        step = 1e-6
        fd = [(potential(x+step*d)[0]-potential(x-step*d)[0])/(2*step) for d in I]
        np.testing.assert_allclose(potential(x)[1], fd, rtol=1e-6, atol=1e-8)
        yield potential, x, D


def trial(potential, x, D, cap):
    trace = []

    def evaluate(p):
        z = T.T @ p.ravel()
        energy, gradient = potential(z)
        trace.append(z)
        return energy, -(T@gradient).reshape(-1, 3)

    controls = Controls(recovery_calls=cap, max_calls=100, ftol=1e-6)
    r = run((T@x).reshape(-1, 3), T@D, evaluate, prior=2*I, controls=controls)
    charged = sum(e["kind"].startswith("recovery_") for e in r["events"])
    assert charged == r.get("recovery_calls", 0) <= cap
    assert len(trace) == r["confirmed"] == r["new_calls"] == len(r["events"])
    assert len(trace) == 5+r["accepted"]+r["rejected"]+r["probes"]
    ok = r["reason"] == "candidate_unverified"
    if ok:
        end = r["events"][-1]
        assert end["kind"] == "refresh" and end["terminal"] and end["curvature_eVA2"] < -.05
        assert norm(r["positions"]) < 2e-5
    return ok, np.array(trace), charged, r["reason"], r["detail"]


def compare(cases):
    stats = dict(cases=0, baseline=0, enabled=0, gained=0, unchanged_success=0,
                 calls=[0, 0], retained_calls=[0, 0], recovery_calls=0, losses=[])
    for i, case in enumerate(cases):
        a, left, _, _, _ = trial(*case, 0)
        b, right, charged, reason, detail = trial(*case, 4)
        stats["cases"] += 1
        stats["baseline"] += int(a)
        stats["enabled"] += int(b)
        stats["recovery_calls"] += charged
        stats["gained"] += int(b and not a)
        for j, seq in enumerate((left, right)):
            stats["calls"][j] += len(seq)
            if a and b:
                stats["retained_calls"][j] += len(seq)
        if a and not b:
            stats["losses"].append(dict(index=i, reason=reason, detail=detail))
        if a and b and left.shape == right.shape and np.max(abs(left-right)) < 1e-10:
            stats["unchanged_success"] += 1
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress", action="store_true")
    groups = dict(axial=sweep(0.), offset=sweep(.025), quadratic=quadratics())
    if parser.parse_args().stress:
        groups.update(variants=variants(), coupled=anisotropic(260, .45, 20, .1, 2.5, .22),
                      rapid=anisotropic(350, .22, 35, 2.5, 5., .19),
                      held_out_wells=held_out_wells())
    print(json.dumps({k: compare(v) for k, v in groups.items()}, indent=2))
