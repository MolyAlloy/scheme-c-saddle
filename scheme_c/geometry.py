"""Build Scheme C probes and reduced-coordinate priors from an ASE Atoms.

Indices in specs count from 1. Distances are in Å, angles in radians, energies
in eV. All interatomic directions use the cell and periodic axes of the input.
"""
from itertools import combinations
from numbers import Integral, Real

import numpy as np
from numpy.linalg import norm
from ase.geometry import find_mic
from ase.units import Bohr, Hartree

from . import core


# Stretch T–O, bend O–T–O, bend T–O–T. Used to set the framework trace only.
ZEOLITE_REFERENCE = (25.914456204550394, 5.992273305719712, .47072234648467615)


def _kind(spec, fields):
    if not isinstance(spec, dict) or not isinstance(spec.get("type"), str) or spec["type"] not in fields:
        raise ValueError(f"expected a spec with type in {list(fields)}")
    key = spec["type"]
    extra = spec.keys() - {"type"} - fields[key]
    if extra:
        raise ValueError(f"unknown {key} fields: {extra}")
    return key


def _ids(atoms, numbers, count=None):
    if not isinstance(numbers, (list, tuple, range, np.ndarray)):
        raise ValueError("expected a list of 1-based atom IDs")
    if not len(numbers) or (count is not None and len(numbers) != count):
        raise ValueError(f"wrong number of atom IDs: {numbers!r}")
    if any(not isinstance(i, Integral) or isinstance(i, bool) or not 1 <= i <= len(atoms)
           for i in numbers) or len(set(numbers)) != len(numbers):
        raise ValueError(f"expected distinct integer atom IDs in 1..{len(atoms)}: {numbers!r}")
    return tuple(int(i)-1 for i in numbers)


def _positive(value, name):
    if not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _mic(atoms, d):
    if not np.any(atoms.pbc):
        return d
    return find_mic(d.reshape(-1, 3), atoms.cell, pbc=atoms.pbc)[0].reshape(d.shape)


def _leg(atoms, i, j):
    d = _mic(atoms, atoms.positions[i] - atoms.positions[j])
    r = norm(d, axis=-1)
    if not np.all(np.isfinite(r) & (r > 1e-8)):
        raise ValueError("coincident or invalid atoms in a direction or an internal coordinate")
    return d / r[..., None], r


def directions(atoms, specs):
    """Two unit Cartesian columns (3N,2), before translation removal."""
    if not isinstance(specs, (list, tuple)) or len(specs) != 2:
        raise ValueError("Scheme C requires exactly two probe specs")
    q = np.zeros((len(atoms), 3, 2))
    for k, spec in enumerate(specs):
        kind = _kind(spec, {"transfer": {"atom", "donor", "acceptor"},
                            "bond": {"atoms", "sense"}, "cartesian": {"vector"}})
        if kind == "transfer":
            h, i, j = _ids(atoms, [spec.get(key) for key in ("atom", "donor", "acceptor")])
            q[h, :, k] = _leg(atoms, j, i)[0]
        elif kind == "bond":
            i, j = _ids(atoms, spec.get("atoms"), 2)
            sense = spec.get("sense", "shorten")
            if sense not in ("shorten", "lengthen"):
                raise ValueError("bond sense must be shorten or lengthen")
            sign = 1 if sense == "shorten" else -1
            q[i, :, k] = sign * _leg(atoms, j, i)[0] / np.sqrt(2)
            q[j, :, k] = -q[i, :, k]
        else:
            v = np.asarray(spec.get("vector"), dtype=float)
            size = norm(v)
            if v.shape not in ((len(atoms), 3), (3*len(atoms),)) or not np.isfinite(size) or size == 0:
                raise ValueError("expected a finite nonzero Cartesian vector of shape (N,3) or (3N,)")
            q[:, :, k] = v.reshape(-1, 3) / size
    D = q.reshape(-1, 2)
    S = core.basis(len(atoms)).T @ D
    if min(norm(S, axis=0)) < 1e-10 or np.linalg.cond(S) > 1e5:
        raise ValueError("probes are translational or dependent after removing translation")
    return D


def _framework(atoms, spec):
    t = _ids(atoms, spec.get("t_atoms"))
    o = _ids(atoms, spec.get("o_atoms"))
    if set(t) & set(o):
        raise ValueError("t_atoms and o_atoms overlap")
    cutoff = _positive(spec.get("cutoff", 2.1), "cutoff")
    d = _mic(atoms, atoms.positions[list(t), None] - atoms.positions[None, list(o)])
    ii, jj = np.where(norm(d, axis=2) < cutoff)
    edges = [(t[i], o[j]) for i, j in zip(ii, jj)]
    neighbors = {i: [] for i in t + o}
    for i, j in edges:
        neighbors[i].append(j)
        neighbors[j].append(i)
    for group, degree in ((t, 4), (o, 2)):
        for i in group:
            if len(neighbors[i]) != degree:
                raise ValueError(f"atom {i+1} has {len(neighbors[i])} framework neighbors, expected {degree}")
    angles = [(i, j, k) for j, ns in neighbors.items() for i, k in combinations(ns, 2)]
    return edges, angles


def _jacobian(atoms, coords):
    """Cartesian internal coordinate gradients; keep the specified row order."""
    J = np.zeros((len(coords), len(atoms), 3))
    lengths = np.zeros((len(coords), 2))
    for n in (2, 3):
        rows = [r for r, q in enumerate(coords) if len(q) == n]
        if not rows:
            continue
        i, j, *tail = np.array([coords[r] for r in rows]).T
        u, a = _leg(atoms, i, j)
        lengths[rows, 0] = a
        if n == 2:
            J[rows, i], J[rows, j] = u, -u
            continue
        k, = tail
        v, b = _leg(atoms, k, j)
        lengths[rows, 1] = b
        cos = (u*v).sum(axis=1, keepdims=True)
        sin = norm(np.cross(u, v), axis=1)
        if sin.min() <= 1e-3:
            raise ValueError("nearly linear angle: change angle list or use a matrix prior")
        J[rows, i] = (cos*u - v) / (a*sin)[:, None]
        J[rows, k] = (cos*v - u) / (b*sin)[:, None]
        J[rows, j] = -J[rows, i] - J[rows, k]
    return J.reshape(len(coords), 3*len(atoms)), lengths


def _internal(atoms, spec, T, info):
    edges, angles = _framework(atoms, spec) if spec["type"] == "zeolite" else ([], [])
    coords = edges + angles
    nb, nf = len(edges), len(coords)
    seen = {min(q, q[::-1]) for q in coords}
    extra = []
    for field, count in (("bonds", 2), ("angles", 3)):
        entries = spec.get(field, [])
        if not isinstance(entries, (list, tuple)):
            raise ValueError(f"{field} must be a list of rows")
        for row in entries:
            if not isinstance(row, (tuple, list)) or len(row) != count + 1:
                raise ValueError(f"{field} rows need {count} atom IDs and a force constant")
            q = _ids(atoms, row[:-1], count)
            key = min(q, q[::-1])
            if key in seen:
                raise ValueError(f"duplicate internal coordinate {row[:-1]}")
            seen.add(key)
            coords.append(q)
            extra.append(_positive(row[-1], field))
    if not coords:
        raise ValueError("internal prior needs at least one bond or angle")
    J, lengths = _jacobian(atoms, coords)
    Z = J @ T
    weights = np.empty(len(coords))
    weights[nf:] = extra
    if nf:
        ref = spec.get("reference", ZEOLITE_REFERENCE)
        if not isinstance(ref, (tuple, list)) or len(ref) != 3:
            raise ValueError("reference needs T-O, O-T-O, T-O-T stiffnesses")
        counts = [nb, 6*len(spec["t_atoms"]), len(spec["o_atoms"])]
        reference = np.repeat([_positive(v, "reference") for v in ref], counts)
        rho = np.exp(.28*(3.4**2 - (lengths[:nf]/Bohr)**2))
        weights[:nb] = .45*rho[:nb, 0]*Hartree/Bohr**2
        weights[nb:nf] = .15*rho[nb:, 0]*rho[nb:, 1]*Hartree
        traces = (Z[:nf]**2).sum(axis=1)
        target = reference @ traces
        scale = target / _positive(weights[:nf] @ traces, "framework trace")
        weights[:nf] *= scale
        info.update(trace_scale=float(scale), framework_trace=float(target),
                    framework_bonds=nb, framework_angles=nf-nb)
    info["rows"] = len(coords)
    return Z.T @ (weights[:, None]*Z)


def prior(atoms, spec, info=None):
    """Return a positive-definite (3N-3,3N-3) prior in the core Helmert basis."""
    fields = {"ridge", "bonds", "angles"}
    kind = _kind(spec, {"isotropic": {"ridge"}, "internal": fields, "matrix": {"matrix"},
                        "zeolite": fields | {"t_atoms", "o_atoms", "cutoff", "reference"}})
    T = core.basis(len(atoms))
    n, d = T.shape
    stats = {"type": kind, "rows": 0}
    if kind == "matrix":
        M = np.asarray(spec.get("matrix"), dtype=float)
        if M.shape == (n, n):
            core._check_matrix(M, n)
            M = T.T @ M @ T
        elif M.shape != (d, d):
            raise ValueError(f"expected ({n},{n}) Cartesian or ({d},{d}) reduced matrix")
    else:
        ridge = _positive(spec.get("ridge", 5.), "ridge")
        stats["delta_eVA2"] = ridge
        M = ridge*np.eye(d)
        if kind != "isotropic":
            M += _internal(atoms, spec, T, stats)
    core._check_matrix(M, d)
    M = .5*(M + M.T)
    core._positive(M, "prior")
    if info is not None:
        info.update(stats)
    return M
