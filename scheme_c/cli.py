"""Command line entry point. check and status never launch a calculator."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

from ase import Atoms
from ase.io import read
import numpy as np

from .backends import Demo, Exchange, load
from .journal import _plain, fingerprint
from .optimizer import Controls
from .workflow import prepare, reconcile, search, _hash


def _only(spec, allowed):
    extra = set(spec)-set(allowed.split())
    if extra:
        raise ValueError("unknown settings: "+", ".join(sorted(extra)))


def _argv(base, values):
    if not isinstance(values,list) or not values or not all(isinstance(s,str) and s for s in values):
        raise ValueError("command must be a nonempty argument list")
    return [s.replace("{python}",sys.executable).replace("{config_dir}",str(base)) for s in values]


def case(path, directory):
    path=Path(path).resolve()
    cfg=load(path)
    _only(cfg,"structure format probes prior backend controls method track")
    base=path.parent
    spec=cfg["backend"]
    kind=spec["type"]
    if kind in ("vasp","vasp_interactive"):
        from .vasp import VaspSinglePoint
        allowed="type template command timeout extra_files"
        backend=VaspSinglePoint
        if kind=="vasp_interactive":
            from .interactive import VaspInteractive
            backend=VaspInteractive
            allowed+=" moment_ranges"
        _only(spec,allowed)
        options={k:v for k,v in spec.items() if k not in ("type","template","command")}
        calc=backend(base/spec["template"],_argv(base,spec["command"]),directory/"calls",**options)
        atoms=calc.atoms
        if "structure" in cfg or "format" in cfg:
            raise ValueError("the VASP template POSCAR supplies the initial geometry; omit structure and format")
    else:
        if isinstance(cfg["structure"],dict):
            obj=cfg["structure"]
            _only(obj,"symbols positions cell pbc")
            if "symbols" not in obj or "positions" not in obj:
                raise ValueError("include symbols and Cartesian positions")
            atoms=Atoms(**obj)
        else:
            frames=read(base/cfg["structure"],format=cfg.get("format"),index=":",parallel=False,
                        do_not_split_by_at_sign=True)
            if len(frames)!=1:
                raise ValueError("specify exactly one initial structure")
            atoms=frames[0]
        if kind=="demo":
            _only(spec,"type")
            if len(atoms)!=2:
                raise ValueError("the synthetic demo requires two atoms")
            calc=Demo()
        elif kind in ("command","external"):
            _only(spec,"type identity command timeout" if kind=="command" else "type identity")
            if not isinstance(spec.get("identity"),str) or not spec["identity"].strip():
                raise ValueError("backend.identity must name this calculation and its settings")
            argv=_argv(base,spec["command"]) if kind=="command" else None
            timeout=spec.get("timeout")
            if timeout is not None and (not np.isfinite(timeout) or timeout<=0):
                raise ValueError("timeout must be positive")
            calc=Exchange(atoms,directory,identity=fingerprint([kind,spec["identity"],spec.get("command")]),
                          argv=argv,timeout=timeout)
        else:
            raise ValueError("unknown backend: "+str(kind))
    options=Controls(**cfg.get("controls",{}))
    method=cfg.get("method","conditional")
    if method not in ("conditional","schur"):
        raise ValueError("method must be conditional or schur")
    return atoms,cfg["probes"],cfg["prior"],calc,options,cfg.get("track",[]),method


def status(d):
    out=load(d/"summary.json") if (d/"summary.json").exists() else {}
    if not (d/"plan.json").is_file():
        raise ValueError("missing run directory or plan")
    points=d/"points.json"
    if points.exists() and out.get("points_sha256")!=_hash(points):
        rows=load(points)["records"]
        out=dict(reason="interrupted_or_updated",issued_in_stage=len(rows),
                 confirmed=sum(r["status"]=="confirmed" for r in rows),
                 pending=sum(r["status"]=="pending" for r in rows))
    return out or dict(reason="not_started")


def main(argv=None):
    parser=argparse.ArgumentParser(prog="scheme-c",description="Scheme C saddle search (fixed cell, eV, Å)")
    group=parser.add_subparsers(dest="action",required=True)
    check=group.add_parser("check",help="validate input without evaluating forces")
    check.add_argument("config",type=Path)
    check.add_argument("--geometry-only",action="store_true",
                       help="VASP POSCAR with element labels, no POTCAR or electronic checks")
    for action in ("run","refine"):
        cmd=group.add_parser(action,help="run a search" if action=="run" else "start a tighter stage from a candidate")
        cmd.add_argument("config",type=Path)
        if action=="refine":
            cmd.add_argument("parent",type=Path)
        cmd.add_argument("directory",type=Path)
        cmd.add_argument("--resume",action="store_true",help="explicitly replay and continue this stage")
        cmd.add_argument("--max-calls",type=int,help="total request budget for this stage")
        cmd.add_argument("--ftol",type=float,required=action=="refine")
        pause=cmd.add_mutually_exclusive_group()
        pause.add_argument("--pause-after",type=int,help="pause after a scheduled refresh")
        pause.add_argument("--no-pause",action="store_true")
    group.add_parser("status",help="read local results").add_argument("directory",type=Path)
    accept=group.add_parser("confirm",help="import the independently verified answer to a pending request")
    accept.add_argument("directory",type=Path)
    accept.add_argument("result",type=Path)
    args=parser.parse_args(argv)
    def emit(value):
        print(json.dumps(value,default=_plain,ensure_ascii=False,indent=2,allow_nan=False))
    try:
        if args.action=="status":
            emit(status(args.directory))
            return 0
        if args.action=="confirm":
            emit(reconcile(args.directory,args.result))
            return 0
        if args.action=="check" and args.geometry_only:
            from .geometry_check import check_geometry
            emit(check_geometry(args.config))
            return 0
        d=getattr(args,"directory",Path.cwd()).resolve()
        a,p,m,calc,c,track,method=case(args.config,d)
        if args.action=="check":
            _,_,report=prepare(a,p,m,track=track)
            if hasattr(calc,"interactive_settings"):
                report["interactive"]=calc.interactive_settings
            emit(dict(status="valid_input",calculator_calls=0,settings=asdict(c),method=method,
                      calculator=calc.identity,**report))
            return 0
        updates={k:getattr(args,k) for k in ("max_calls","ftol","pause_after") if getattr(args,k) is not None}
        if args.no_pause:
            updates["pause_after"]=None
        result=search(a,p,m,calc,d,controls=replace(c,**updates),method=method,track=track,
                      resume=args.resume,refine_from=getattr(args,"parent",None))
        emit(result)
        return {"candidate_unverified":0,"pilot_pause":3,"budget":3,"needs_reconciliation":4}.get(result["reason"],5)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, IndexError, np.linalg.LinAlgError) as exc:
        print(f"scheme-c: {exc}",file=sys.stderr)
        return 2
