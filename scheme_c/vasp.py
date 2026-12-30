"""VASP template and force checks shared by single points and interactive sessions."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import mkdtemp
from time import monotonic

import numpy as np
from ase.geometry import find_mic
from ase.io import read
from ase.io.vasp import write_vasp


def _digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _species(text):
    # PAW_PBE Cu_pv, PAW H.5, etc. Preserve duplicate element groups.
    labels = re.findall(r"(?m)^[ \t]*TITEL\s*=\s*\S+\s+([A-Z][a-z]?)(?=[_.\s]|$)", text)
    if not labels:
        raise ValueError("cannot verify element order from POTCAR TITEL lines")
    return labels


def _structure(template, *, geometry_only=False):
    lines = (template / "POSCAR").read_text("utf-8", errors="replace").splitlines()
    if len(lines) < 8 or not lines[5].split():
        raise ValueError("incomplete POSCAR header")
    v5 = not lines[5].split()[0].isdigit()
    if geometry_only and not v5:
        raise ValueError("geometry-only check requires a POSCAR element line")
    symbols = (lines[5].split() if geometry_only
               else _species((template / "POTCAR").read_text("latin-1")))
    if not v5:
        lines.insert(5, " ".join(symbols))
    counts = list(map(int, lines[6].partition("!")[0].split()))
    if (lines[5].split() != symbols or len(counts) != len(symbols)
            or min(counts) < 1 or lines[7].strip().lower()[:1] not in ("d", "c", "k")):
        raise ValueError("require matching POSCAR/POTCAR groups and unconstrained coordinates")
    n = sum(counts)
    tail = [s.split() for s in lines[8+n:] if s.strip()]
    if tail and len(tail) > 1 and tail[0][0].lower() in ("cartesian", "direct"):
        tail = tail[1:]
    if tail and (len(tail) != n or any(len(row) != 3 for row in tail) or np.any(np.array(tail, float))):
        raise ValueError("extra POSCAR data: remove Dimer axis, velocities or extra frames")
    atoms = read(StringIO("\n".join(lines[:8+n]) + "\n"), format="vasp")
    if (not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell).all()
            or np.linalg.det(atoms.cell.array) <= 0):
        raise ValueError("invalid positions or periodic cell")
    return atoms, list(zip(symbols, counts)), v5


def _incar(template):
    text = (template / "INCAR").read_text("utf-8", errors="replace")
    tags = {}
    for line in re.sub(r"[#!].*", "", text).splitlines():
        for field in line.split(";"):
            key, _, value = field.partition("=")
            if value.strip():
                tags[key.strip().upper()] = value.strip().upper()
    return tags


def _check_mode(template, names, *, interactive=False):
    """Keep the input-only single-point check used by existing staging scripts."""
    fields = _incar(template)
    tags = {key: val.split()[0] for key, val in fields.items()}
    if not interactive:
        nsw = int(tags.get("NSW", 0))
        ibrion = int(tags.get("IBRION", 0 if nsw else -1))
        if (nsw not in (0, 1) or (nsw and ibrion != -1) or ibrion in (5, 6, 7, 8, 11, 44)
                or tags.get("INTERACTIVE", "").strip(".").startswith("T")):
            raise ValueError("template must request a single self-consistent force evaluation")
    if int(tags.get("IMAGES", 0)) > 0 or int(tags.get("ICHARG", 2)) >= 10:
        raise ValueError("expected one self-consistent calculation, without images")
    for key, value, name in (("ISTART", 1, "WAVECAR"), ("ICHARG", 1, "CHGCAR")):
        setting = int(tags.get(key, 0))
        if (setting == value or (key == "ISTART" and setting > 1)) and name not in names:
            raise ValueError(f"{key} requires explicit {name} in extra_files")
    return fields


def _float(value):
    a = float(value.replace("D", "E").replace("d", "e"))
    if not np.isfinite(a):
        raise ValueError("nonfinite OUTCAR value")
    return a


def read_outcar(path, atoms):
    """Check one complete standard OUTCAR against the exact ASE atoms requested.

    Return the final free energy TOTEN (eV), raw forces (eV/Å) and SCF evidence.
    """
    path = Path(path)
    raw = path.read_bytes()
    energy, forces, info = _read_frame(raw.decode("latin-1"), atoms, 1, single=True)
    info["outcar_sha256"] = sha256(raw).hexdigest()
    return energy, forces, info


def _read_frame(text, atoms, index, *, single=False):
    """Read a header plus exactly one electronic sequence and ionic result."""
    blocks = list(re.finditer(r"(?im)^[ \t]*POSITION\s+TOTAL-FORCE\s*\(eV/Ang", text))
    if len(blocks) != 1:
        raise ValueError(f"expected one POSITION/TOTAL-FORCE block, got {len(blocks)}")
    head, tail = text[:blocks[0].start()], text[blocks[0].start():]
    reached = list(re.finditer(r"(?i)aborting\s+loop\s+because\s+EDIFF\s+is\s+reached", head))
    steps = re.findall(r"Iteration\s+(\d+)\s*\(\s*(\d+)\s*\)", head)
    if (len(reached) != 1 or not steps or any(int(k) != index for k, _ in steps)
            or re.search(r"Iteration\s+\d+\s*\(", head[reached[0].end():])
            or re.search(r"Iteration\s+\d+\s*\(", tail) or "EDIFF was not reached" in text):
        raise ValueError("no unique completed electronic loop with EDIFF convergence")
    counts = re.findall(r"(?im)^[ \t]*ions per type\s*=\s*([\d \t]+)", head)
    if len(counts) != 1:
        raise ValueError("ambiguous OUTCAR ion counts")
    numbers = list(map(int, counts[0].split()))
    elements = _species(head)
    if (len(elements) != len(numbers)
            or [s for s, n in zip(elements, numbers) for _ in range(n)] != atoms.get_chemical_symbols()):
        raise ValueError("OUTCAR species/count mismatch")
    cell_marker = list(re.finditer(r"(?i)direct lattice vectors\s+reciprocal lattice vectors", head))
    if not cell_marker:
        raise ValueError("missing OUTCAR cell")
    vectors = head[cell_marker[-1].end():].strip().splitlines()[:3]
    cell = np.array([list(map(_float, row.split()[:3])) for row in vectors])
    if cell.shape != (3, 3) or not np.allclose(cell, atoms.cell.array, rtol=0, atol=1e-6):
        raise ValueError("OUTCAR cell changed")
    lines = tail.splitlines()
    rows = lines[2:2+len(atoms)]
    if len(lines) < len(atoms)+3 or not lines[2+len(atoms)].strip().startswith("---"):
        raise ValueError("incomplete or unexpected force block length")
    data = np.array([list(map(_float, row.split())) for row in rows])
    if data.shape != (len(atoms), 6):
        raise ValueError("malformed force block")
    delta = find_mic(data[:, :3] - atoms.positions, atoms.cell, pbc=True)[1]
    if delta.max() > 1e-5:
        raise ValueError("OUTCAR position/order mismatch")
    # Iteration energies before the force block can omit energy corrections.
    energy = re.findall(r"(?im)^[ \t]*free\s+energy\s+TOTEN\s*=\s*(\S+)\s+eV", tail)
    if len(energy) != 1:
        raise ValueError("missing or ambiguous final TOTEN")
    info = dict(scf=len(steps), scf_converged=True, electronic_ok=True,
                coordinate_error_A=float(delta.max()), source="OUTCAR/TOTEN")
    if single:
        clock = re.findall(r"(?i)Elapsed time\s*\(sec\)\s*:\s*(\S+)", tail)
        if len(clock) != 1 or _float(clock[0]) < 0:
            raise ValueError("missing or ambiguous timing footer")
        info["elapsed_s"] = _float(clock[0])
    elif [int(i) for _, i in steps] != list(range(1, len(steps)+1)):
        raise ValueError("non-sequential SCF iterations")
    return _float(energy[0]), data[:, 3:].copy(), info


class _VaspTemplate:
    """Validate once, then write the first actual request of each new process."""

    def __init__(self, template, command, directory, *, timeout=None, extra_files=(), interactive=False):
        if not isinstance(command, (list, tuple)) or not command or not all(
                isinstance(s, str) and s for s in command):
            raise ValueError("command must be a nonempty list of strings")
        if timeout is not None and (not np.isfinite(timeout) or timeout <= 0):
            raise ValueError("timeout must be positive")
        self.template = Path(template).resolve()
        self.directory = Path(directory).resolve()
        self.command = tuple(command)
        self.timeout = timeout
        self.last_info = {}
        self.last_directory = None
        names = ["INCAR", "POTCAR", "POSCAR"]
        if (self.template / "KPOINTS").is_file():
            names.append("KPOINTS")
        if not isinstance(extra_files, (list, tuple)):
            raise ValueError("extra_files must be a list of template filenames")
        for name in extra_files:
            if (not isinstance(name, str) or not name or Path(name).name != name or name.upper() in
                    ("INCAR", "POTCAR", "POSCAR", "KPOINTS", "STOPCAR", "OUTCAR", "OSZICAR",
                     "STDOUT", "STDERR", "VASP.LOG", "MPI.ERR", "SESSION.JSON")):
                raise ValueError(f"not an additional template input: {name}")
            names.append(name)
        self.tags = _check_mode(self.template, names, interactive=interactive)
        self._hashes = {name: _digest(self.template / name) for name in sorted(set(names))}
        self._atoms, self._groups, self._v5 = _structure(self.template)

    @property
    def atoms(self):
        return self._atoms.copy()

    def _requested(self, positions):
        xyz = np.asarray(positions, float)
        if xyz.shape != (len(self._atoms), 3) or not np.isfinite(xyz).all():
            raise ValueError("expected finite Cartesian coordinates (N,3) in Å")
        atoms = self.atoms
        atoms.positions[:] = xyz
        return atoms

    def _stage(self, atoms, prefix):
        self.directory.mkdir(parents=True, exist_ok=True)
        work = Path(mkdtemp(dir=self.directory, prefix=prefix))
        self.last_directory = work
        for name, digest in self._hashes.items():
            target = self.template / name
            if name != "POSCAR":
                target = Path(shutil.copyfile(target, work / name))
            if _digest(target) != digest:
                raise ValueError(f"template changed: {name}")
        write_vasp(str(work / "POSCAR"), atoms, sort=False, symbol_count=self._groups,
                   vasp5=self._v5)
        return work


class VaspSinglePoint(_VaspTemplate):
    """One command per point. The caller supplies a trusted synchronous argv."""

    def __init__(self, template, command, directory, *, timeout=None, extra_files=()):
        super().__init__(template, command, directory, timeout=timeout, extra_files=extra_files)
        spec = json.dumps(["vasp-single-v1", self.command, self._hashes], sort_keys=True)
        self.identity = "vasp-single:" + sha256(spec.encode()).hexdigest()

    def __call__(self, positions):
        self.last_info = {}
        self.last_directory = None
        atoms = self._requested(positions)
        try:
            work = self._stage(atoms, "point-")
            start = monotonic()
            with (work / "stdout").open("xb") as out, (work / "stderr").open("xb") as err:
                subprocess.run(self.command, cwd=work, stdin=subprocess.DEVNULL, stdout=out,
                               stderr=err, check=True, timeout=self.timeout)
            wall = monotonic() - start
            energy, forces, info = read_outcar(work / "OUTCAR", atoms)
            self.last_info = dict(info, directory=str(work), process_wall_s=wall,
                                  identity=self.identity, poscar_sha256=_digest(work / "POSCAR"))
            return energy, forces
        except Exception as exc:
            raise RuntimeError(f"VASP point failed in {self.last_directory}: {exc}") from exc
