"""Adapters for numerical callbacks, persistent ASE calculators and file exchange."""
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from .core import basis
from .journal import save, validate


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


class ASEEvaluator:
    """Use the calculator for many calls. It may own a persistent solver session."""
    def __init__(self, atoms, calculator, *, identity, force_consistent=True, metadata=None):
        if atoms.constraints:
            raise ValueError("fixed atoms/constraints are not part of this search space")
        if not isinstance(identity,str) or not identity.strip():
            raise ValueError("supply an ASE calculator identity")
        self.atoms = atoms.copy()
        self._current = atoms.copy()
        self._current.calc = calculator
        self.identity = f"ase/{identity}/force-consistent={force_consistent}"
        self.force_consistent = force_consistent
        self.metadata = metadata

    def __call__(self, x):
        tic = time.perf_counter()
        self._current.set_positions(x, apply_constraint=False)
        forces = self._current.get_forces(apply_constraint=False)
        energy = self._current.get_potential_energy(force_consistent=self.force_consistent,
                                                   apply_constraint=False)
        self.last_info = dict(self.metadata(self._current.calc) if self.metadata else {})
        self.last_info.setdefault("elapsed_s", time.perf_counter()-tic)
        return energy, forces


def response(request, data):
    """Validate the job binding, units, electronic verdict and Cartesian output."""
    if data.get("id") != request["id"]:
        raise ValueError("result does not match this request ID")
    info = data.get("info", {})
    if info.get("electronic_ok") is not True or info.get("scf_converged") is not True:
        raise ValueError("result needs affirmative scf_converged and electronic_ok flags")
    e, f = validate(np.asarray(request["x"]), data["energy_eV"], data["forces_eVA"])
    return e, f, info


class Exchange:
    """One standalone command per request, or request export for external execution."""
    def __init__(self, atoms, workdir, *, identity, argv=None, timeout=None):
        self.atoms = atoms.copy()
        self.root = Path(workdir).resolve()
        self.identity = identity
        self.argv = argv
        self.timeout = timeout

    def __call__(self, x):
        points = load(self.root/"points.json")["records"]
        rec = points[-1]
        if rec["status"] != "pending" or not np.array_equal(rec["x"], x):
            raise RuntimeError("pending point mismatch")
        step = self.root/"calls"/f"{len(points):05d}"
        step.mkdir(parents=True)
        request = dict(id=rec["id"], kind=rec["kind"], x=x, unit="angstrom",
                       symbols=self.atoms.get_chemical_symbols(),
                       cell_A=self.atoms.cell.array, pbc=self.atoms.pbc,
                       identity=self.identity)
        save(step/"request.json", request)
        if self.argv is None:
            raise RuntimeError("external calculation requested at "+str(step/"request.json"))
        tic = time.perf_counter()
        with (step/"stdout.log").open("xb") as out, (step/"stderr.log").open("xb") as err:
            subprocess.run(self.argv, cwd=step, timeout=self.timeout, check=True,
                           stdin=subprocess.DEVNULL, stdout=out, stderr=err)
        e, f, self.last_info = response(request, load(step/"result.json"))
        self.last_info.setdefault("elapsed_s", time.perf_counter()-tic)
        return e, f


class Demo:
    """Synthetic double well. Two label atoms encode three translation-free coordinates."""
    identity = "scheme-c/bent-demo-v1"

    def __call__(self, x):
        if x.shape != (2, 3):
            raise ValueError("the demo represents exactly three internal coordinates")
        T = basis(2)
        a,b,c = T.T@x.ravel()
        t = c - 1.1*a*a
        g = np.array([-3*a + 4*a**3 - 13.2*a*t, 4*b, 6*t])
        return -1.5*a*a + a**4 + 2*b*b + 3*t*t, -(T@g).reshape(2,3)
