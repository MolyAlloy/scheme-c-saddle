"""Inspect a VASP search geometry locally, without loading a potential or solver."""
import json
from pathlib import Path

from .backends import load
from .journal import _plain
from .vasp import _digest, _incar, _structure
from .workflow import prepare


def check_geometry(path):
    """Check the template POSCAR, probes, prior and tracked pairs only."""
    path = Path(path).resolve()
    cfg = load(path)
    backend = cfg["backend"]
    if backend["type"] not in ("vasp", "vasp_interactive"):
        raise ValueError("geometry-only inspection requires a VASP template")
    if "structure" in cfg or "format" in cfg:
        raise ValueError("the VASP template POSCAR supplies the initial geometry; omit structure and format")
    template = path.parent / backend["template"]
    atoms, groups, _ = _structure(template, geometry_only=True)
    _, _, report = prepare(atoms, cfg["probes"], cfg["prior"], track=cfg.get("track", []))
    report.update(status="geometry_only", calculator_calls=0, backend=backend["type"],
                  poscar_sha256=_digest(template / "POSCAR"), species_counts=groups,
                  not_checked=["POTCAR", "electronic settings", "KPOINTS", "launch command",
                               "optimizer controls", "saddle index", "connectivity"])
    if (template / "INCAR").is_file():
        tags = _incar(template)
        report["declared_spin"] = {k: tags[k] for k in
                                   ("ISPIN", "NUPDOWN", "MAGMOM", "LNONCOLLINEAR", "LSORBIT")
                                   if k in tags}
    return json.loads(json.dumps(report, default=_plain, allow_nan=False))
