"""Verify Scheme C proposals against O50-C1 and O50-C2. No DFT or network."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import json
import numpy as np

if __package__ in (None,"") and (Path(__file__).resolve().parents[1]/"scheme_c").is_dir():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scheme_c import Controls, Seed, core
from scheme_c.cli import case
from scheme_c.workflow import search

HERE=Path(__file__).resolve().parent/"o50"


def replay(parent, *, adaptive=False):
    with np.load(HERE/"reference.npz",allow_pickle=False) as data:
        obs=dict(data)
    atoms,probes,spec,_,_,track,_=case(HERE/"case.json",parent)
    xs=obs["x"]
    fs=obs["forces"]
    T=core.basis(len(atoms))
    def info(i):
        return dict(scf=int(obs["scf"][i]),elapsed_s=float(obs["seconds"][i]),
                    scf_converged=True,electronic_ok=True,source="historical LOOP+")
    # Historical five-point stencil: use the projected lengths of the actual
    # displacements. Do not normalize a column of S without rescaling Y.
    S=T.T@np.stack([(xs[i]-xs[i+1]).ravel()/.02 for i in (1,3)],axis=1)
    Y=T.T@np.stack([(fs[i+1]-fs[i]).ravel()/.02 for i in (1,3)],axis=1)
    seed=Seed(xs[0],float(obs["energy"][0]),fs[0],S,Y,
              dict(points={key:info(i) for i,key in enumerate(
                  ("center","H+","H-","NN+","NN-"))}))
    errors=[]
    def archived(x):
        i=5+len(errors)
        delta=float(np.max(abs(x-xs[i])))
        errors.append(delta)
        if delta>1.e-9:
            raise ValueError(f"proposal #{i+1} not in archive: {delta}")
        archived.last_info=info(i)
        return obs["energy"][i],fs[i]
    controls=Controls(ftol=.05,require_info=True,extra_probe_pairs=2 if adaptive else 0,
                      recovery_calls=4 if adaptive else 0)
    result=search(atoms,probes,spec,archived,parent,identity="offline-o50-replay",
                  track=track,seed=seed,controls=controls)
    if result["reason"]!="candidate_unverified":
        raise RuntimeError(result)
    for key,want in dict(accepted=20,rejected=0,probes=3,confirmed=23,reused=5,search_calls=28,
                         cumulative_scf=628).items():
        if result[key]!=want:
            raise ValueError(f"{key}: {result[key]} != {want}")
    out=json.loads((parent/"run.json").read_text("utf8"))
    np.testing.assert_allclose(result["cumulative_eval_s"],6117.6054,rtol=0,atol=1.e-7)
    np.testing.assert_allclose(result["max_force_eVA"],.04939130616819118,rtol=0,atol=1.e-12)
    np.testing.assert_allclose(result["last_curvature_eVA2"],obs["k"],rtol=0,atol=1.e-7)
    np.testing.assert_allclose(out["positions"],xs[-2],rtol=0,atol=1.e-9)
    np.testing.assert_allclose(out["model"]["mode"],obs["mode"],rtol=0,atol=1.e-8)
    # Independently check the first *unevaluated* proposal for the .02 stage.
    with np.load(parent/"model.npz",allow_pickle=False) as model:
        m=core.inspect_model(**dict(model))
    dx=T@core.step(m,-T.T@fs[-2].ravel(),float(out["radius_A"]))
    error=np.max(abs(out["positions"]+dx.reshape(-1,3)-obs["trial21"]))
    if error>1.e-9:
        raise ValueError("different first refinement point")
    return dict(verified_proposals=len(errors),max_error_A=max(errors),refinement_error_A=float(error),
                search_calls=result["search_calls"],accepted=result["accepted"],
                last_curvature_eVA2=result["last_curvature_eVA2"],
                historical_LOOPplus_s=result["cumulative_eval_s"],force_calls_launched=0)


if __name__=="__main__":
    with TemporaryDirectory() as root:
        print(json.dumps(replay(Path(root)),indent=2))
