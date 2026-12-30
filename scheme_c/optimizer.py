"""Energy/force callback driver. No file format, scheduler or electronic solver."""
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib

import numpy as np
from numpy.linalg import norm

from . import core
from .journal import Journal, StopRun, fingerprint, save, validate


@dataclass(frozen=True)
class Controls:
    ftol: float = .05
    radius: float = .05
    h: float = .01
    interval: int = 8
    max_calls: int = 100        # cumulative NEW calls, including pending requests
    pause_after: int | None = None
    gradient_noise: float = 0.  # floor for the gradient-difference diagnostic
    curvature_error: float = 0.  # optional known spectral/Rayleigh error bound
    reciprocity_tol: float = .05
    require_info: bool = False

    def __post_init__(self):
        if (type(self.interval) is not int or self.interval < 1 or type(self.require_info) is not bool
                or any(isinstance(v,bool) for v in (self.radius,self.h,self.ftol,self.gradient_noise,
                                                   self.curvature_error,self.reciprocity_tol))
                or type(self.max_calls) is not int or self.max_calls < 0
                or not .002 <= self.radius <= .10 or min(self.ftol, self.h) <= 0
                or min(self.curvature_error, self.gradient_noise, self.reciprocity_tol) < 0
                or not np.isfinite([self.radius, self.ftol, self.h, self.curvature_error,
                                    self.gradient_noise, self.reciprocity_tol]).all()):
            raise ValueError("invalid optimizer settings")
        if self.pause_after is not None and (type(self.pause_after) is not int
                or self.pause_after < 1 or self.pause_after % self.interval):
            raise ValueError("pause must follow a scheduled refresh")


def max_force(F):
    return float(norm(F, axis=1).max())


def has_cost(meta):
    return (type(meta.get("scf")) is int and meta["scf"] >= 1
            and type(meta.get("elapsed_s")) in (float, int)
            and np.isfinite(meta["elapsed_s"]) and meta["elapsed_s"] >= 0)


def trust(radius, length, error):
    if error > .75:
        return False, max(.002, .5*min(radius, length)), "reject_energy"
    if error > .35:
        return True, max(.002, .5*radius), "accept_shrink"
    if error < .15 and length > .8*radius:
        return True, min(.10, radius*np.sqrt(2.)), "accept_expand"
    return True, radius, "accept_keep"


def prediction(model, g, s, y, de, noise):
    bs = model.B@s
    dg_error = y-bs
    linear, quadratic = g@s, .5*(s@bs)
    scale = max(abs(linear)+abs(quadratic), 1e-7)
    den = max(norm(y), norm(bs))
    parallel = model.n@dg_error
    return dict(dE_eV=de, predicted_dE_eV=linear+quadratic,
                e_E=abs(de-linear-quadratic)/scale,
                e_g=norm(dg_error)/den if den > noise else None,
                dg_error_norm=norm(dg_error), dg_error_up=abs(parallel),
                dg_error_down=norm(dg_error-parallel*model.n),
                actual_dg=y, predicted_dg=bs, dg_error=dg_error)


def diagnostics(model):
    return dict(eig_eVA2=model.eig[:6], lock_mode_overlap=abs(model.q@model.n),
                locked_curvature=model.q@model.hq,
                lock_residual=norm(model.hq-(model.q@model.hq)*model.q),
                column_error=norm(model.B@model.q-model.hq),
                lock=model.q, mode=model.n)


@dataclass(frozen=True)
class Seed:
    """An independently verified center and two paired finite-difference columns."""
    x: np.ndarray
    energy: float
    forces: np.ndarray
    S: np.ndarray
    Y: np.ndarray
    info: dict
    h: float = .01


@dataclass(frozen=True)
class Restart:
    """An independently budgeted refinement starting after a successful refresh."""
    x: np.ndarray
    energy: float
    forces: np.ndarray
    model: core.Model
    calls: int
    radius: float


def _write_model(directory, model):
    target = Path(directory)/"model.npz"
    tmp = target.with_suffix(".partial.npz")
    np.savez(tmp, B=model.B, q=model.q, hq=model.hq)
    tmp.replace(target)
    return hashlib.sha256(target.read_bytes()).hexdigest()


def run(positions, directions, evaluate, *, prior, method="conditional", seed=None, restart=None,
        controls=Controls(), checkpoint=None, identity="", observe=None):
    """Use evaluate(x) -> (energy in eV, raw forces in eV/A). Optionally read last_info.

    seed is a verified five-point record. For a fresh start
    supply two Cartesian direction columns. A checkpoint has a single writer.
    """
    c = controls
    x = np.array(positions, float, copy=True)
    D = np.asarray(directions, float)
    if (x.ndim != 2 or x.shape[1] != 3 or D.shape != (x.size, 2)
            or not np.isfinite(D).all() or not np.isfinite(x).all()):
        raise ValueError("expected finite (N,3) positions and (3N,2) directions")
    T = core.basis(len(x))
    M = np.asarray(prior, float)
    if method not in ("conditional", "schur") or not callable(evaluate):
        raise ValueError("unknown completion or missing calculator")
    if method == "conditional":
        core._check_matrix(M, T.shape[1])
        core._positive(M, "prior")
    S = T.T@D
    if min(norm(S, axis=0)) < 1e-10 or np.linalg.cond(S) > 1e5:
        raise ValueError("dependent or translational directions")
    arrays = [x, D, M]
    reused = 0
    if restart is not None:
        if (seed is not None or not np.array_equal(x, restart.x) or restart.calls < 1
                or c.radius != restart.radius or len(restart.model.q) != T.shape[1]):
            raise ValueError("inconsistent refinement state")
        reused = restart.calls
        arrays.extend([restart.energy, restart.forces, restart.model.B,
                       restart.model.q, restart.model.hq, reused])
    if seed is not None:
        if (c.h != seed.h or not np.array_equal(x, seed.x)
                or seed.S.shape != S.shape or seed.Y.shape != S.shape
                or not np.allclose(seed.S, S, rtol=0, atol=1e-10)):
            raise ValueError("cache geometry, directions or probe length mismatch")
        reused = 5
        arrays.extend([seed.S, seed.Y, seed.forces, seed.energy])
    if checkpoint is not None and not identity:
        raise ValueError("checkpoint needs a fixed calculation identity")
    fixed = asdict(c)
    for key in ("max_calls", "pause_after"):
        fixed.pop(key)
    signature = fingerprint(["scheme-c-portable-v1", identity, method, fixed], *arrays)
    journal = Journal(checkpoint, signature, c.max_calls, evaluate)
    events = []
    energy = F = model = None
    accepted = rejected = bad = probes = last = 0
    radius, distance = c.radius, 0.

    def cart(s):
        return (T@s).reshape(x.shape)

    def geometry(p, axis):
        return observe(p, axis) if observe else {}

    def record(kind, p, e, f, meta, number):
        event = dict(kind=kind, call=number, at_step=accepted, radius_A=radius,
                     energy_eV=e, max_force_eVA=max_force(f), scf=meta.get("scf"),
                     elapsed_s=meta.get("elapsed_s"), info=meta,
                     geometry=geometry(p, cart(model.n) if model else None))
        events.append(event)
        if meta.get("scf_converged") is False or meta.get("electronic_ok") is False:
            raise StopRun("electronic_failure", kind)
        if c.require_info and number:
            if (meta.get("scf_converged") is not True or meta.get("electronic_ok") is not True
                    or not has_cost(meta)):
                raise StopRun("missing_electronic_evidence", kind)
        return e, f, -(T.T@f.ravel()), event

    def call(kind, p, *, final=False):
        e, f, meta = journal.request(kind, p, final=final)
        return record(kind, p, e, f, meta, journal.cursor)

    def finish(reason, detail=""):
        if journal.cursor < len(journal.records) and reason != "needs_reconciliation":
            raise ValueError("stop precedes saved trajectory; check pause settings or numerical drift")
        used = len(journal.records)
        out = dict(reason=reason, detail=detail, method=method, controls=asdict(c),
                   identity=identity, new_calls=used, confirmed=journal.cursor,
                   reused=reused, search_calls=used+reused,
                   accepted=accepted, rejected=rejected, probes=probes, radius_A=radius,
                   positions=x, energy_eV=energy, forces=F, max_force_eVA=max_force(F) if F is not None else None,
                   model=diagnostics(model) if model else None, events=events)
        if journal.directory:
            if reason == "candidate_unverified":
                out["model_sha256"] = _write_model(journal.directory, model)
            save(journal.directory / "run.json", out)
        return out

    session = getattr(evaluate, "scheme_c_session", None)
    with session(c.max_calls-len(journal.records)) if session else nullcontext():
        try:
            if restart is not None:
                model = core.inspect_model(restart.model.B, restart.model.q, restart.model.hq)
                e0, f0 = validate(x, restart.energy, restart.forces)
                energy, F, g, center = record("restored_center", x, e0, f0, {}, 0)
                center.update(after=diagnostics(model))
            elif seed is None:
                energy, F, g, center = call("center", x)
                S = S/norm(S, axis=0)
                cols = []
                for i, d in enumerate(S.T):
                    gp = call(f"plus_{i+1}", x+c.h*cart(d))[2]
                    gm = call(f"minus_{i+1}", x-c.h*cart(d))[2]
                    cols.append((gp-gm)/(2*c.h))
                Y = np.column_stack(cols)
            else:
                e0, f0 = validate(x, seed.energy, seed.forces)
                meta = seed.info.get("points", {}).get("center", {})
                energy, F, g, center = record("cached_center", x, e0, f0, meta, 0)
                S, Y = seed.S, seed.Y
            if restart is None:
                opts = dict(curvature_error=c.curvature_error, reciprocity_tol=c.reciprocity_tol)
                _, _, ritz, _, repair = core.measured(S, Y, **opts)
                model = core.initialize(S, Y, M, method, **opts)
                center.update(ritz=ritz, repair=repair, after=diagnostics(model),
                              geometry=geometry(x, cart(model.n)))
            while True:
                small = max_force(F) <= c.ftol
                due = accepted-last == c.interval
                if small or due:
                    n = model.n
                    ep, _, gp, row = call("refresh", x+c.h*cart(n),
                                          final=small or accepted == c.pause_after)
                    probes += 1
                    response = (gp-g)/c.h
                    k = n@response
                    row.update(before=diagnostics(model), measured_direction=n,
                               scheduled=due, terminal=small, step_A=c.h, max_atom_A=max_force(c.h*cart(n)),
                               curvature_eVA2=k, residual_eVA2=norm(response-k*n),
                               response_error_eVA2=norm(response-model.B@n),
                               center_geometry=geometry(x, cart(n)), since_lock_A=distance,
                               **prediction(model, g, c.h*n, gp-g, ep-energy, c.gradient_noise))
                    fresh = core.refresh(model, n, response, curvature_error=c.curvature_error)
                    overlap = abs(n@fresh.n)
                    model = fresh
                    last, distance = accepted, 0.
                    row.update(after=diagnostics(model), mode_overlap=overlap,
                               refreshed_geometry=geometry(x, cart(model.n)))
                    if overlap < .65:
                        return finish("mode_lost")
                    if small:
                        return finish("candidate_unverified")
                    if accepted == c.pause_after:
                        return finish("pilot_pause")
                s = core.step(model, g, radius)
                length = norm(s)
                if length < 1e-12:
                    return finish("stalled", "nonzero raw force but vanishing step")
                trial = x+cart(s)
                et, ft, gt, row = call("trial", trial)
                y = gt-g
                row.update(prediction(model, g, s, y, et-energy, c.gradient_noise))
                accept, radius, decision = trust(radius, length, row["e_E"])
                up = s@model.n
                row.update(before=diagnostics(model), step_A=length, max_atom_A=max_force(cart(s)),
                           up_A=abs(up), down_A=norm(s-up*model.n), accepted=accept,
                           lock_age=accepted-last,
                           decision=decision, next_radius_A=radius, since_lock_A=distance,
                           defect=abs(model.q@y-model.hq@s))
                if not accept:
                    rejected += 1
                    bad += 1
                    if bad >= 2:
                        return finish("two_rejections")
                    continue
                accepted += 1
                distance += length
                bad = 0
                x, energy, F, g = trial, et, ft, gt
                updated, info = core.update(model, s, y)
                overlap = abs(model.n@updated.n)
                model = updated
                row.update(update=info, mode_overlap=overlap, after=diagnostics(model),
                           geometry=geometry(x, cart(model.n)))
                if overlap < .65:
                    return finish("mode_lost")
        except core.ModelError as exc:
            return finish("needs_reassessment", str(exc))
        except StopRun as stop:
            return finish(stop.reason, stop.detail)
