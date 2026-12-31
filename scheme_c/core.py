"""Scheme C in the translation-free orthonormal frame. Units: eV and Angstrom."""
from dataclasses import dataclass

import numpy as np
from numpy.linalg import norm
from scipy.linalg import cholesky, eigh, helmert, solve_triangular
from scipy.optimize import brentq


class ModelError(ValueError):
    """The single-mode model or the measurements need reassessment."""


def basis(n_atoms):
    if n_atoms < 2:
        raise ValueError("at least two atoms")
    return np.kron(helmert(n_atoms, full=False).T, np.eye(3))


def _sym(a):
    return .5 * (a + a.T)


def _check_matrix(a, d):
    if a.shape != (d, d) or not np.isfinite(a).all():
        raise ModelError("invalid matrix")
    if norm(a-a.T) > 1e-11 * max(1., norm(a)):
        raise ModelError("asymmetric matrix")


def _positive(a, label):
    try:
        cholesky(a, check_finite=True)
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise ModelError(label + " not positive definite") from exc


@dataclass(frozen=True)
class Model:
    B: np.ndarray
    q: np.ndarray        # locked probe (initially the lowest measured Ritz vector)
    hq: np.ndarray       # entire compatible response, held independently of B
    eig: np.ndarray
    vec: np.ndarray

    @property
    def n(self):
        return self.vec[:, 0]


def inspect_model(B, q, hq):
    B, q, hq = (np.array(a, dtype=float, copy=True) for a in (B, q, hq))
    if q.ndim != 1 or q.size < 2 or hq.shape != q.shape or not np.isfinite([q, hq]).all():
        raise ModelError("invalid lock")
    _check_matrix(B, q.size)
    if abs(norm(q)-1) > 1e-10 or norm(B@q-hq) > 1e-9 * max(1., norm(hq)):
        raise ModelError("lock length or response mismatch")
    if q@hq >= -.05:
        raise ModelError("unresolved locked curvature")
    B = _sym(B)
    w, V = eigh(B, driver="evd")
    eps = max(1e-10, 64 * len(w) * np.finfo(float).eps * max(abs(w[0]), abs(w[-1])))
    if w[0] >= -.05 or w[1] <= eps:
        raise ModelError(f"invalid inertia or near zero root: {w[:2]}")
    # Pi B Pi + qq^T has the compressed spectrum plus 1.
    h = B@q
    stable = B - np.outer(h, q) - np.outer(q, h) + (1 + q@h) * np.outer(q, q)
    _positive(_sym(stable) - eps*np.eye(len(q)), "lock complement")
    if V[:, 0]@q < 0:
        V[:, 0] *= -1
    for a in (B, q, hq, w, V):
        a.setflags(write=False)
    return Model(B, q, hq, w, V)


def projected(S, Y, reciprocity_tol=.05, curvature_error=0.):
    """Check compatibility and form the Ritz problem without accepting a mode."""
    S, Y = np.asarray(S, float), np.asarray(Y, float)
    if (S.ndim != 2 or S.shape != Y.shape or not 2 <= S.shape[1] <= S.shape[0]
            or not np.isfinite([S, Y]).all()):
        raise ModelError("invalid probe columns")
    if not np.isfinite([reciprocity_tol, curvature_error]).all() or min(reciprocity_tol, curvature_error) < 0:
        raise ModelError("invalid measurement tolerances")
    Q, R = np.linalg.qr(S)
    if np.linalg.cond(R) > 1e5 or norm(R) < 1e-10:
        raise ModelError("dependent or tiny probes")
    A = solve_triangular(R.T, Y.T, lower=True).T
    K0 = Q.T@A
    K = _sym(K0)
    repair = float(norm(K-K0))
    if repair > reciprocity_tol:
        raise ModelError(f"incompatible measurements: repair {repair:.6g}")
    w, V = eigh(K)
    return Q, A + Q@(K-K0), w, V, repair


def measured(S, Y, reciprocity_tol=.05, curvature_error=0.):
    """Return Q, compatible HQ, Ritz values/vectors and repair norm."""
    result = projected(S, Y, reciprocity_tol, curvature_error)
    w = result[2]
    if w[0] >= -max(.05, curvature_error):
        raise ModelError(f"unresolved negative Ritz root: {w[0]:.6g}")
    if w[1] <= max(.10, curvature_error):
        raise ModelError(f"multiple negative or unresolved positive Ritz roots: {w[:2]}")
    return result


def residual_probe(Q, A, V, prior=None, *, noise=0.):
    """Propose one unit vector outside span(Q), using only measured responses.

    Work through Ritz vectors in ascending order if the lowest is invariant.
    With an SPD prior, minimize 1/2 u.T M u + r.T u subject to Q.T u = 0.
    The predicted displacement is a probe, never a measured curvature.
    """
    if Q.shape[1] == Q.shape[0]:
        return None
    floor = max(noise, 1e-10 * max(1., norm(A)))
    for i, v in enumerate(V.T):
        r = A @ v
        r -= Q @ (Q.T @ r)
        if norm(r) <= floor:
            continue
        u = -r
        if prior is not None:
            # Eliminate the multipliers in the small measured subspace.
            Z = np.linalg.solve(prior, np.column_stack((Q, u)))
            W, z = Z[:, :-1], Z[:, -1]
            u = z - W @ np.linalg.solve(Q.T @ W, Q.T @ z)
        u -= Q @ (Q.T @ u)
        if norm(u) > 0 and np.isfinite(u).all():
            u /= norm(u)
            # Fix the phase for deterministic +/- request order on replay.
            if u[np.argmax(abs(u))] < 0:
                u = -u
            return u, i, float(norm(r))
    return None


def initialize(S, Y, M, method="conditional", *, reciprocity_tol=.05, curvature_error=0.):
    Q, A, w, V, _ = measured(S, Y, reciprocity_tol, curvature_error)
    X, L = Q@V, A@V
    q, h = X[:, 0].copy(), L[:, 0].copy()
    # Pin phase to the dominant input projection for a reproducible forward probe.
    dots = q@np.asarray(S)
    if dots[np.argmax(abs(dots))] < 0:
        q, h = -q, -h
    d = len(q)
    if method == "conditional":
        M = np.asarray(M, float)
        _check_matrix(M, d)
        _positive(M, "prior")
        # Compress M to q-perp. Block BFGS there preserves its Schur complement.
        u = M@q
        B = M - np.outer(u, q) - np.outer(q, u) + (q@u)*np.outer(q, q)
        P = X[:, 1:]
        W = B@P
        B -= W@np.linalg.solve(P.T@W, W.T)
        B += (L[:, 1:]/w[1:]) @ L[:, 1:].T
        B += np.outer(q, h) + np.outer(h, q) - w[0]*np.outer(q, q)
    elif method == "schur":
        # Original O50 control, kappa=10. Reject ambiguous columns before inversion.
        C = L - X*w
        B = 10*(np.eye(d) - X@X.T) + L@X.T + X@C.T + (C/abs(w))@C.T
    else:
        raise ValueError("unknown completion")
    model = inspect_model(B, q, h)
    if norm(model.B@Q-A) > 1e-9 * max(1., norm(A)):
        raise ModelError("compatible columns lost")
    return model


def update(model, s, y):
    """Powell damping on q-perp. The caller decides whether to commit the model."""
    B, q, h = model.B, model.q, model.hq
    s, y = np.asarray(s, float), np.asarray(y, float)
    if s.shape != q.shape or y.shape != q.shape or not np.isfinite([s, y]).all():
        raise ModelError("invalid secant")
    b = q@s
    z = s-b*q
    info = dict(theta=None, z_norm=float(norm(z)), defect=float(abs(q@y-h@s)),
                along_lock=float(b), reduced_curvature=None)
    if norm(z) <= max(1e-8, 1e-6*norm(s)):
        return model, info
    f = y-b*h
    f -= q*(q@f)
    v = B@z
    v -= q*(q@v)
    zv, zf = z@v, z@f
    if zv <= 0:
        raise ModelError("positive complement lost")
    theta = .8*zv/(zv-zf) if zf < .2*zv else 1.
    f = theta*f + (1-theta)*v
    if z@f <= 0:
        raise ModelError("damping failed")
    info.update(theta=float(theta), reduced_curvature=float(zf/(z@z)))
    Bnew = B - np.outer(v, v)/zv + np.outer(f, f)/(z@f)
    return inspect_model(Bnew, q, h), info


def refresh(model, direction, response, *, curvature_error=0.):
    """Overwrite the *observed* unit direction. Offline it may differ from n."""
    d, h = np.asarray(direction, float), np.asarray(response, float)
    if (d.shape != model.q.shape or h.shape != d.shape or not np.isfinite([d, h]).all()
            or abs(norm(d)-1) > 1e-10 or not np.isfinite(curvature_error) or curvature_error < 0):
        raise ModelError("invalid refresh")
    if d@h >= -max(.05, curvature_error):
        raise ModelError("negative direction unconfirmed")
    A = model.B - 2*model.eig[0]*np.outer(model.n, model.n)
    r = h-A@d
    B = A + np.outer(r, d) + np.outer(d, r) - (d@r)*np.outer(d, d)
    return inspect_model(B, d, h)


def _block(mu, g, alpha):
    # Adapted from 06_O50_C/controller.py. The sign is set by the caller.
    if not np.any(g):
        return np.zeros_like(g)
    square = g*g
    def secular(t):
        return t-alpha*(square@(1./(mu+t)))
    t = brentq(secular, 0., np.sqrt(alpha)*norm(g)+1e-12, xtol=1e-13)
    return g/(mu+t)


def step(model, g, radius=.05):
    g = np.asarray(g, float)
    if (g.shape != model.q.shape or not np.isfinite(g).all()
            or not np.isfinite(radius) or radius <= 0):
        raise ValueError("invalid gradient or radius")
    a = model.vec.T@g
    mu = np.maximum(abs(model.eig), .1)
    def proposed(alpha):
        return np.concatenate((_block(mu[:1], a[:1], alpha), -_block(mu[1:], a[1:], alpha)))
    z = proposed(1.)
    if norm(z) > radius:
        alpha = brentq(lambda t: norm(proposed(t))-radius, 1., 2.01/radius**2, xtol=1e-10)
        z = proposed(alpha)
    s = model.vec@z
    if norm(s) > radius+1e-10 or not np.isfinite(s).all():
        raise ModelError("P-RFO step outside trust region")
    return s
