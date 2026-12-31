"""Offline regression on O50 (verified five-point seed + search + refine) and O74.
No electronic solver, external task, or network. Files live in a temporary directory
unless --keep NEW_DIR is supplied. All archived elapsed times are historical LOOP+.
"""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from ase.io import read

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if (HERE.parent / "scheme_c").is_dir():
    sys.path.insert(0, str(HERE.parent))

from replay_o50 import replay
from scheme_c.cli import case
from scheme_c.workflow import search


class ArchivedForces:
    """No interpolation. Never use a stored force at a different requested geometry."""
    def __init__(self, filename):
        with np.load(filename, allow_pickle=False) as f:
            self.data = dict(f)
        self.errors = []

    def __call__(self, x):
        i = len(self.errors)
        archive = self.data
        if i >= len(archive["x"]):
            raise ValueError("no more archived points")
        error = float(np.max(np.abs(x - archive["x"][i])))
        if not np.isfinite(error) or error > 1e-9:
            raise ValueError(f"request {i+1} disagrees with archive by {error} angstrom")
        self.errors.append(error)
        self.last_info = dict(scf=int(archive["scf"][i]), elapsed_s=float(archive["seconds"][i]),
                              scf_converged=True, electronic_ok=True, source="archived LOOP+")
        return float(archive["energy"][i]), archive["forces"][i]


def run_case(name, directory, parent=None, *, adaptive=False):
    a, p, m, _, controls, track, method = case(HERE/name/"case.json", directory)
    if adaptive:
        controls = replace(controls, extra_probe_pairs=2, recovery_calls=4)
    calc = ArchivedForces(HERE/name/"reference_002.npz")
    stats = search(a, p, m, calc, directory, controls=controls, track=track, method=method,
                   identity=f"offline-{name}-replay", refine_from=parent)
    expected = (7, 35, 761, 6, 1) if name == "o50" else (27, 27, 496, 19, 3)
    if stats["reason"] != "candidate_unverified":
        raise RuntimeError(f"{name}: {stats['reason']} {stats['detail']}")
    for key, value in zip(("confirmed","search_calls","cumulative_scf","accepted","probes"),expected):
        if stats[key] != value:
            raise ValueError(f"{name} {key}: {stats[key]} != {value}")
    d = calc.data
    if (stats["rejected"] or stats["pending"] or stats["index_verified"] or stats["connectivity_verified"]
            or len(calc.errors) != len(d["x"]) or stats["max_force_eVA"] > .02):
        raise ValueError("unexpected final state")
    run = json.loads((directory/"run.json").read_text("utf8"))
    records = json.loads((directory/"points.json").read_text("utf8"))["records"]
    if [r["kind"] for r in records] != d["kind"].tolist() or not run["events"][-1]["terminal"]:
        raise ValueError("request sequence or terminal probe mismatch")
    # Both cases save the second-to-last point. The last force belongs to a probe.
    np.testing.assert_allclose(run["positions"], d["x"][-2], atol=1e-9, rtol=0)
    np.testing.assert_allclose(run["forces"], d["forces"][-2], atol=1e-12, rtol=0)
    np.testing.assert_allclose(read(directory/"center.extxyz").positions,d["x"][-2],atol=1e-8,rtol=0)
    np.testing.assert_allclose(stats["last_curvature_eVA2"],d["k"],atol=1e-7,rtol=0)
    np.testing.assert_allclose(run["model"]["mode"],d["mode"],atol=1e-8,rtol=0)
    np.testing.assert_allclose(stats["max_force_eVA"],d["fmax"],atol=1e-10,rtol=0)
    return dict(stage_matches=len(calc.errors), max_error_A=max(calc.errors),
                history_calls=stats["search_calls"], history_scf=stats["cumulative_scf"],
                max_force_eVA=stats["max_force_eVA"], curvature_eVA2=stats["last_curvature_eVA2"],
                reason=stats["reason"])


def verify(root, *, adaptive=False):
    parent = root/"o50_005"
    first = replay(parent, adaptive=adaptive)
    second = run_case("o50",root/"o50_002",parent,adaptive=adaptive)
    third = run_case("o74",root/"o74_002",adaptive=adaptive)
    return {"o50_cached":5,"o50_005":first,"o50_002":second,"o74_002":third,
            "new_DFT_calls":0,"verification":"PASS"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adaptive", action="store_true",
                        help="also enable extra_probe_pairs=2 and recovery_calls=4 in all stages")
    parser.add_argument("--keep", type=Path, help="preserve results in a new directory")
    opt = parser.parse_args()
    if opt.keep is None:
        with TemporaryDirectory() as temp:
            result = verify(Path(temp), adaptive=opt.adaptive)
    else:
        opt.keep.mkdir(parents=True, exist_ok=False)
        result = verify(opt.keep, adaptive=opt.adaptive)
    if opt.adaptive:
        result["adaptive"] = dict(extra_probe_pairs=2, recovery_calls=4)
    print(json.dumps(result, indent=2, allow_nan=False))
