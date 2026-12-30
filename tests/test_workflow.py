"""Offline integration tests. All outputs are under temporary directories."""
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
import io
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from ase.constraints import FixAtoms
from ase.io import read

from scheme_c.cli import case, main, status
from scheme_c import core, Controls, run
from scheme_c.backends import load, Demo, ASEEvaluator
from scheme_c.workflow import search, writer
from scheme_c.journal import save
from examples.demo_ase import DoubleWell
from examples.replay_o50 import replay

EX=Path(__file__).resolve().parents[1]/"examples"


class Workflow(TestCase):
    def setUp(self):
        work=TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.base=Path(work.name)
        self.d=self.base/"run with spaces"
        self.src=EX/"demo.json"
        self.a,self.p,self.m,self.calc,self.c,_,_=case(self.src,self.d)

    def invoke(self,*args,want=0):
        out=io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code=main([str(a) for a in args])
        self.assertEqual(code,want,out.getvalue())
        return json.loads(out.getvalue()) if code!=2 else out.getvalue()

    def test_cli_and_centers(self):
        info=self.invoke("check",self.src)
        self.assertEqual(info["calculator_calls"],0)
        self.assertFalse(self.d.exists())
        result=self.invoke("run",self.src,self.d)
        records=load(self.d/"points.json")["records"]
        self.assertEqual(result["confirmed"],len(records))
        self.assertEqual(result["search_calls"],5+result["accepted"]+result["rejected"]+result["probes"])
        self.assertGreater(result["rejected"],0)
        self.assertEqual(result["reason"],"candidate_unverified")
        self.assertFalse(result["index_verified"])
        self.assertEqual(self.invoke("status",self.d),result)
        centers=read(self.d/"centers.extxyz", index=":")
        self.assertEqual(len(centers),1+result["accepted"])
        self.assertEqual(records[-1]["kind"],"refresh")
        np.testing.assert_allclose(centers[-1].positions,records[-2]["x"],atol=1.e-8)
        self.assertAlmostEqual(np.linalg.norm(centers[-1].positions-records[-1]["x"]),.01,places=7)
        self.assertEqual(self.invoke("run",self.src,self.d,"--resume")["issued_this_invocation"],0)
        self.invoke("run",self.src,self.d,want=2)

    def test_all_budget_boundaries_and_relocation(self):
        d=self.d
        for i in (1,2,4,5,8,12):
            res=self.invoke("run",self.src,d,"--max-calls",i,*(["--resume"] if i>1 else []),want=3)
            self.assertEqual(res["confirmed"],i)
            self.assertEqual(res["reason"],"budget")
        d2=self.base/"copy"
        shutil.copytree(d,d2)
        result=self.invoke("run",self.src,d2,"--resume")
        self.assertEqual(result["issued_this_invocation"],result["confirmed"]-12)

    def test_pause(self):
        r=self.invoke("run",self.src,self.d,"--pause-after",8,want=3)
        self.assertEqual(r["reason"],"pilot_pause")
        self.assertEqual(r["accepted"],8)
        self.assertEqual(r["probes"],1)
        self.invoke("run",self.src,self.d,"--resume","--no-pause")

    def test_refine(self):
        a=self.invoke("run",self.src,self.d,"--ftol",.05)
        p=self.base/"tight"
        args=("refine",self.src,self.d,p,"--ftol",1e-7)
        self.invoke(*args,"--max-calls",1,want=3)
        record=load(p/"points.json")["records"][0]
        self.assertEqual(record["kind"],"trial")
        b=self.invoke(*args,"--resume")
        self.assertLessEqual(b["max_force_eVA"],1.e-7)
        self.assertEqual(a["search_calls"]+b["confirmed"],b["search_calls"])
        self.assertEqual(self.invoke("status",self.d),a)
        self.invoke("refine",self.src,self.d,self.base/"other","--ftol",.05,want=2)
        (self.d/"model.npz").write_bytes(b"changed")
        self.invoke(*args,"--resume",want=2)

    def test_external_handshake(self):
        obj=load(self.src)
        obj["backend"]=dict(type="external",identity="demo-test")
        config=self.base/"manual.json"
        save(config,obj)
        r=self.invoke("run",config,self.d,want=4)
        self.assertEqual(r["pending"],1)
        request=load(self.d/"calls/00001/request.json")
        self.assertEqual(r["confirmed"],0)
        self.assertEqual(self.invoke("run",config,self.d,"--resume",want=4)["issued_this_invocation"],0)
        e,f=self.calc(np.array(request["x"]))
        answer=self.base/"answer.json"
        info=dict(scf_converged=True,electronic_ok=True)
        resp=dict(id="mismatch",energy_eV=e,forces_eVA=f,info=info)
        save(answer,resp)
        self.invoke("confirm",self.d,answer,want=2)
        resp["id"]=request["id"]
        info["electronic_ok"]=False
        save(answer,resp)
        self.invoke("confirm",self.d,answer,want=2)
        info["electronic_ok"]=True
        save(answer,resp)
        self.invoke("confirm",self.d,answer)
        self.invoke("confirm",self.d,answer,want=2)
        self.assertEqual(status(self.d)["confirmed"],1)
        r=self.invoke("run",config,self.d,"--resume",want=4)
        self.assertEqual(r["confirmed"],1)
        self.assertEqual(load(self.d/"calls/00002/request.json")["kind"],"plus_1")

    def test_command_in_spaces(self):
        src=EX/"demo_command.json"
        r=self.invoke("run",src,self.d)
        self.assertEqual(r["reason"],"candidate_unverified")
        self.assertEqual(len(list((self.d/"calls").iterdir())),r["confirmed"])
        for f in (self.d/"calls").iterdir():
            self.assertEqual(load(f/"request.json")["id"],load(f/"result.json")["id"])

    def test_ase(self):
        calculator=ASEEvaluator(self.a,DoubleWell(),identity="test")
        out=search(self.a,self.p,self.m,calculator,self.d,controls=self.c)
        self.assertLess(out["max_force_eVA"],1.e-7)
        other=self.a.copy()
        other.positions[0,0]+=.1
        with self.assertRaisesRegex(ValueError,"mismatch"):
            search(other,self.p,self.m,calculator,self.base/"bad")

    def test_raw_mismatch_and_duplicate_writer(self):
        with writer(self.d):
            with self.assertRaises(RuntimeError):
                with writer(self.d):
                    self.fail("duplicate writer")
        self.invoke("run",self.src,self.d,"--max-calls",1,want=3)
        self.invoke("run",self.src,self.d,"--resume","--ftol",.01,want=2)
        cfg=load(self.src)
        cfg["structure"]["symbols"]="He2"
        path=self.base/"change.json"
        save(path,cfg)
        self.invoke("run",path,self.d,"--resume",want=2)
        (self.d/"basis.npz").write_bytes(b"changed")
        self.invoke("run",self.src,self.d,"--resume",want=2)

    def test_replay_rounding(self):
        self.invoke("run",self.src,self.d,"--max-calls",5,want=3)
        with patch("scheme_c.workflow.prior",return_value=np.eye(3)*(5+7.e-15)):
            self.invoke("run",self.src,self.d,"--resume")

    def test_electronic_failure_and_invalid_force(self):
        def bad(x):
            return 1., np.ones((3,3))
        outcome=search(self.a,self.p,self.m,bad,self.d,identity="malformed")
        self.assertEqual(outcome["reason"],"needs_reconciliation")
        self.assertEqual(outcome["pending"],1)
        def wrong(x):
            return 1., np.zeros_like(x)
        wrong.last_info={"electronic_ok":False}
        outcome=search(self.a,self.p,self.m,wrong,self.base/"failure",identity="failed")
        self.assertEqual(outcome["reason"],"electronic_failure")
        self.assertIsNone(outcome["max_force_eVA"])

    def test_constraints(self):
        self.a.set_constraint(FixAtoms(indices=[0]))
        with self.assertRaisesRegex(ValueError,"constraints"):
            search(self.a,self.p,self.m,self.calc,self.d)
        self.assertFalse(self.d.exists())

    def test_model_only_counterexample(self):
        T=core.basis(2)
        for eig,reason in (([-2,-1,1],"needs_reassessment"),([-2,3,-1],"candidate_unverified")):
            def quadratic(x):
                u=T.T@x.ravel()
                return .5*(u@(eig*u)), -(T@(eig*u)).reshape(2,3)
            result=run(np.zeros((2,3)),T[:,:2],quadratic,prior=5*np.eye(3))
            self.assertEqual(result["reason"],reason)

    def test_archived_o50(self):
        out=replay(self.d)
        self.assertEqual(out["verified_proposals"],23)
        self.assertEqual(out["force_calls_launched"],0)
