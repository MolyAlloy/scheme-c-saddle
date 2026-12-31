"""One fixed-cell run per directory. Calls to a calculator only happen in search()."""
from contextlib import contextmanager
from dataclasses import replace
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from ase.io import write
from ase.geometry import find_mic

from . import core
from .backends import load, response
from .geometry import directions, prior
from .journal import confirm_pending, fingerprint, save, _plain
from .optimizer import Controls, Restart, run


@contextmanager
def writer(directory):
    """OS releases the advisory lock on process exit, including an interrupted run."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/".writer").open("a+b") as stream:
        if not stream.tell():
            stream.write(b"1")
            stream.flush()
        stream.seek(0)
        try:
            import sys
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("cannot take exclusive run lock: "+str(directory)) from exc
        yield


def prepare(atoms, probes, prior_spec, *, track=()):
    if atoms.constraints:
        raise ValueError("constraints would change the search space; use an unconstrained structure")
    if len(atoms)<2 or not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
        raise ValueError("invalid fixed-cell structure")
    periodic = atoms.cell.array[atoms.pbc]
    if len(periodic) and np.linalg.matrix_rank(periodic) < len(periodic):
        raise ValueError("missing or singular periodic cell")
    if not all(len(p)==2 and p[0]!=p[1] and
               all(type(i) is int and 1<=i<=len(atoms) for i in p) for p in track):
        raise ValueError("track needs pairs of distinct one-based atom IDs")
    D = directions(atoms, probes)
    S = core.basis(len(atoms)).T @ D
    info = {}
    M = prior(atoms, prior_spec, info)
    lengths = np.linalg.norm(S,axis=0)
    if min(lengths)<1.e-10 or np.linalg.cond(S)>1.e5:
        raise ValueError("dependent or translational probes")
    report = dict(atoms=len(atoms), dimension=M.shape[0], projected_lengths=lengths,
                  condition_number=float(np.linalg.cond(S)), prior=info)
    if track:
        observe=_observe(atoms,track)
        columns=core.basis(len(atoms))@(S/lengths)
        report["initial_distances_A"]=observe(atoms.positions,None)["distances_A"]
        report["probe_derivatives"]=[observe(atoms.positions,v.reshape(-1,3)).get("derivatives")
                                     for v in columns.T]
    return D, M, report


def _observe(atoms, track):
    pairs = np.array(track,dtype=int)-1
    names = [f"{atoms[i].symbol}{i+1}-{atoms[j].symbol}{j+1}" for i,j in pairs]
    def observe(x, axis):
        i,j = pairs.T
        u,r = find_mic(x[i]-x[j], atoms.cell, pbc=atoms.pbc)
        data = dict(distances_A=dict(zip(names,r)))
        if axis is not None and np.all(r>1.e-12):
            data["derivatives"] = dict(zip(names, np.sum(u*(axis[i]-axis[j]),axis=1)/r))
        return data
    return observe


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _restart(parent, identity, settings):
    p = Path(parent)
    old = load(p/"run.json")
    summary = load(p/"summary.json")
    if (old["reason"] != "candidate_unverified" or old["identity"] != identity
            or summary["run_sha256"] != _hash(p/"run.json")
            or summary["points_sha256"] != _hash(p/"points.json")
            or old["model_sha256"] != _hash(p/"model.npz")):
        raise ValueError("refinement needs a matching, complete candidate and calculator")
    if settings.ftol >= old["max_force_eVA"]:
        raise ValueError("parent center already meets requested tolerance")
    with np.load(p/"model.npz", allow_pickle=False) as data:
        model = core.inspect_model(data["B"],data["q"],data["hq"])
    if np.linalg.norm(model.n-old["model"]["mode"]) > 1.e-8:
        raise ValueError("restored mode mismatch")
    state = Restart(np.asarray(old["positions"]),old["energy_eV"],np.asarray(old["forces"]),
                    model,old["search_calls"],old["radius_A"])
    return state, summary


def _sum(rows, key, offset=0):
    if offset is None or any(r.get(key) is None for r in rows):
        return None
    return offset+sum(r[key] for r in rows)


def _report(directory, atoms, start, out, earlier, invoked, elapsed, session=None):
    """Only confirmed trial centers are exported. Never append a displaced probe."""
    points = directory/"points.json"
    records = load(points)["records"] if points.exists() else []
    rows = [q["info"] for q in records if q["status"]=="confirmed"]
    summary = {k:out[k] for k in ("reason","detail","accepted","rejected","probes","confirmed",
                                 "reused","search_calls","max_force_eVA","energy_eV")}
    if out["controls"].get("extra_probe_pairs"):
        summary["extra_probe_calls"] = sum(
            r["kind"].startswith(("plus_", "minus_")) and int(r["kind"].split("_")[1]) > 2
            for r in records)
    if out["controls"].get("recovery_calls"):
        summary.update(recovery_calls=out["recovery_calls"], recoveries=out["recoveries"])
    if session is not None:
        summary["interactive_session"] = session
    summary.update(issued_in_stage=out["new_calls"],issued_this_invocation=out["new_calls"]-invoked,
                   pending=len(records)-len(rows),stage_scf=_sum(rows,"scf"),
                   stage_eval_s=_sum(rows,"elapsed_s"),invocation_wall_s=elapsed,
                   cumulative_scf=_sum(rows,"scf",earlier.get("cumulative_scf",0)),
                   cumulative_eval_s=_sum(rows,"elapsed_s",earlier.get("cumulative_eval_s",0)),
                   points_sha256=_hash(points) if points.exists() else None,
                   run_sha256=_hash(directory/"run.json"),index_verified=False,connectivity_verified=False)
    fields = ["call","kind","at_step","accepted","decision","energy_eV","max_force_eVA","scf",
              "elapsed_s","step_A","radius_A","e_E","e_g","mode_overlap","curvature_eVA2","terminal",
              "eta_parallel","persistent_eta_parallel","trigger","retry_model",
              "temporary_model","persistent_overlap","original_overlap",
              "rebuilt_overlap","repair","recovered"]
    frames = []
    with (directory/"events.csv").open("w",newline="",encoding="utf8") as f:
        table=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        table.writeheader()
        for row in out["events"]:
            table.writerow(row)
            kind=row["kind"]
            if kind in ("center","cached_center","restored_center") or row.get("accepted"):
                frame=atoms.copy()
                frame.info = {"center":len(frames),"energy_eV":row["energy_eV"],
                              "max_force_eVA":row["max_force_eVA"]}
                frame.positions[:]=start if not frames else records[row["call"]-1]["x"]
                frames.append(frame)
    if out["forces"] is not None:
        if not frames or not np.allclose(frames[-1].positions,out["positions"],rtol=0,atol=1e-10):
            raise ValueError("inconsistent accepted center")
        write(directory/"centers.extxyz",frames,format="extxyz",write_results=False)
        write(directory/"center.extxyz",frames[-1],format="extxyz",write_results=False)
    if out["model"] is not None:
        axis = core.basis(len(atoms)) @ out["model"]["mode"]
        np.savetxt(directory/"mode.txt",axis.reshape(-1,3),fmt="%.17g")
    if out["events"] and out["events"][-1]["kind"] in ("refresh","recovery_check"):
        summary["last_curvature_eVA2"] = out["events"][-1].get("curvature_eVA2")
    if (directory/"calls"/f"{len(records):05d}"/"request.json").exists() and summary["pending"]:
        summary["pending_request"]=f"calls/{len(records):05d}/request.json"
    save(directory/"summary.json",summary)
    return summary


def search(atoms, probes, prior_spec, evaluate, directory, *, identity=None, controls=Controls(),
           track=(), resume=False, refine_from=None, seed=None, method="conditional"):
    """Run, replay, or refine with a fixed structure definition and explicit calculator identity."""
    builtin = getattr(evaluate,"identity",None)
    label = identity or builtin
    if not isinstance(label,str) or not label.strip():
        raise ValueError("specify a stable calculator identity, including the physical settings")
    directory = Path(directory).resolve()
    D,M,report=prepare(atoms,probes,prior_spec,track=track)
    if method not in ("conditional","schur"):
        raise ValueError("unknown completion")
    if hasattr(evaluate,"atoms"):
        ref=evaluate.atoms
        if (not np.array_equal(atoms.numbers,ref.numbers) or not np.array_equal(atoms.pbc,ref.pbc)
                or not np.allclose(atoms.cell.array,ref.cell.array,atol=1.e-10,rtol=0)
                or not np.allclose(atoms.positions,ref.positions,atol=1.e-10,rtol=0)):
            raise ValueError("calculator atom order, initial positions, cell or periodicity mismatch")
    # Bind the exact input, but never treat roundoff in a recomputed BLAS product
    # as a new calculation. Use the original numerical columns for journal replay.
    spec=json.dumps([probes,prior_spec],sort_keys=True,default=_plain,allow_nan=False)
    identity=fingerprint(["portable-1",label,builtin,atoms.get_chemical_symbols(),atoms.pbc.tolist(),method,spec],
                         atoms.cell.array,atoms.positions)
    start=atoms.positions
    restart=None
    earlier={}
    if refine_from is not None:
        if seed is not None or directory==Path(refine_from).resolve():
            raise ValueError("use a new refinement directory, without a seed")
        restart,earlier=_restart(refine_from,identity,controls)
        controls=replace(controls,radius=restart.radius)
        start=restart.x
    elif seed is not None:
        initial=list(seed.info.get("points",{}).values())
        for k,field in (("scf","cumulative_scf"),("elapsed_s","cumulative_eval_s")):
            earlier[field]=_sum(initial,k) if len(initial)==5 else None
    with writer(directory):
        plan=directory/"plan.json"
        points=directory/"points.json"
        fixed=controls.fixed_settings()
        stage_id=fingerprint([identity,fixed,earlier.get("run_sha256"),seed is not None])
        archive=directory/"basis.npz"
        if resume:
            if not plan.exists() or load(plan)["stage_id"]!=stage_id:
                raise ValueError("resume needs the same plan, calculator and stage")
            if _hash(archive)!=load(plan)["basis_sha256"]:
                raise ValueError("changed initial matrices")
            with np.load(archive,allow_pickle=False) as initial:
                if not (np.allclose(initial["D"],D,rtol=0,atol=1e-12)
                        and np.allclose(initial["M"],M,rtol=1e-13,atol=1e-12)):
                    raise ValueError("reconstructed prior or probes differ from initial plan")
                D,M=initial["D"],initial["M"]
            if not points.exists() and (directory/"run.json").exists() and load(directory/"run.json")["new_calls"]:
                raise ValueError("missing point journal")
        else:
            if any(p.name!=".writer" for p in directory.iterdir()):
                raise FileExistsError("use an empty directory, or resume the existing stage explicitly")
            np.savez(archive,D=D,M=M)
            save(plan,dict(stage_id=stage_id,identity=identity,calculator=label,basis_sha256=_hash(archive),
                           settings=fixed,method=method,probes=probes,prior=prior_spec,
                           symbols=atoms.get_chemical_symbols(),cell_A=atoms.cell.array,pbc=atoms.pbc,
                           start_A=start,report=report,track=track,parent=earlier.get("run_sha256")))
        before=len(load(points)["records"]) if points.exists() else 0
        tic=time.perf_counter()
        out=run(start,D,evaluate,prior=M,controls=controls,checkpoint=directory,identity=identity,
                observe=_observe(atoms,track) if track else None,method=method,seed=seed,restart=restart)
        session=evaluate.last_session if hasattr(evaluate,"scheme_c_session") else None
        return _report(directory,atoms,start,out,earlier,before,time.perf_counter()-tic,session)


def reconcile(directory,result):
    """Only import an independently verified result for the unique pending request."""
    d=Path(directory).resolve()
    with writer(d):
        records=load(d/"points.json")["records"]
        if not records or records[-1]["status"] != "pending":
            raise ValueError("no pending request")
        last=records[-1]
        e,f,info=response(last,load(result))
        if load(d/"plan.json")["settings"]["require_info"]:
            from .optimizer import has_cost
            if not has_cost(info):
                raise ValueError("this calculation requires SCF and elapsed time")
        confirm_pending(d,last["id"],e,f,info)
        return dict(confirmed_id=last["id"],resume_required=True)
