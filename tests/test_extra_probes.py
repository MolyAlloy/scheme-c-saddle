"""The callback sees only positions. All extra responses must come from it."""
from dataclasses import asdict
from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose

from scheme_c import Controls, Seed, core, run


class Expansion(TestCase):
    def setUp(self):
        self.T = core.basis(3)
        self.x = np.zeros((3,3))
        self.M = np.diag([1.,2.,4.,6.,9.,10.])
        self.H = np.diag([1.,3.,1.,3.,4.,10.])
        self.H[0,2] = self.H[2,0] = 2.
        self.S = np.eye(6)[:,:2]
        self.points = []

    def force(self, x):
        self.points.append(x.copy())
        v = self.T.T @ x.ravel()
        return .5*v@self.H@v, -(self.T@self.H@v).reshape(x.shape)

    def solve(self, pairs=2, **kw):
        return run(self.x,self.T@self.S,self.force,prior=self.M,
                   controls=Controls(extra_probe_pairs=pairs),**kw)

    def test_default_off_and_legacy_identity(self):
        c=Controls()
        old=asdict(c)
        old.pop("extra_probe_pairs")
        old.pop("recovery_calls")
        self.assertEqual(c.settings(),old)
        self.assertEqual(c.fixed_settings(),
                         {k:v for k,v in old.items() if k not in ("pause_after","max_calls")})
        out=self.solve(0)
        self.assertEqual((out["reason"],len(self.points)),("needs_reassessment",5))
        for cap in (-1,True,1.5):
            with self.assertRaises(ValueError):
                Controls(extra_probe_pairs=cap)

    def test_seed_no_repeat_and_symmetric_extra(self):
        seed=Seed(self.x,0.,self.x,self.S,self.H@self.S,{})
        out=self.solve(seed=seed)
        self.assertEqual((out["reason"],out["reused"],out["new_calls"]),
                         ("candidate_unverified",5,3))
        self.assertEqual([e["columns"] for e in out["events"][0]["initial_subspaces"]],[2,3])
        assert_allclose(self.points[0],-self.points[1])
        self.assertAlmostEqual(np.linalg.norm(self.points[0]),.01)
        self.assertAlmostEqual(out["events"][-1]["curvature_eVA2"],-1.)

    def test_incompatible_or_multiple_roots_are_not_rescued(self):
        for i,j in ((0,1),(0,2)):
            self.points.clear()
            self.H[i,j] += .8
            out=self.solve()
            self.H[i,j] -= .8
            self.assertIn("incompatible measurements",out["detail"])
            self.assertEqual(len(self.points),5 if j==1 else 7)
        self.points.clear()
        self.H[:2,:2]=-np.eye(2)
        self.assertIn("multiple negative",self.solve()["detail"])
        self.assertEqual(len(self.points),5)

    def test_orthogonal_unseen_mode_and_noise_floor(self):
        self.H[0,2]=self.H[2,0]=0.
        self.H[2,2]=-1.
        self.assertEqual(self.solve()["reason"],"needs_reassessment")
        self.assertEqual(len(self.points),5)
        self.H[0,2]=self.H[2,0]=.001
        self.points.clear()
        res=run(self.x,self.T@self.S,self.force,prior=self.M,
                controls=Controls(extra_probe_pairs=2,gradient_noise=.0001))
        self.assertEqual(res["confirmed"],5)

    def test_use_second_residual_if_first_is_invariant(self):
        self.H[0,2]=self.H[2,0]=0.
        self.H[1,2]=self.H[2,1]=4.
        out=self.solve(method="schur")
        self.assertEqual(out["reason"],"candidate_unverified")
        self.assertEqual(out["events"][0]["initial_subspaces"][0]["source_root"],1)

    def test_second_pair_and_second_root_stop(self):
        self.H[0,2]=self.H[2,0]=.5
        self.H[2,3]=self.H[3,2]=4.
        self.assertEqual(self.solve(1)["confirmed"],7)
        out=self.solve(2)
        self.assertEqual((out["confirmed"],out["reason"]),(10,"candidate_unverified"))
        self.H[0,0]=self.H[1,1]=.03
        self.assertEqual(self.solve(2)["confirmed"],5)

    def test_nonlinear_saddle_away_from_stationary_point(self):
        q=np.linalg.eigh(self.H)[1][:,0]
        x=(self.T@np.arange(1.,7.)*.02).reshape(3,3)
        def quartic(p):
            y=self.T.T@p.ravel()
            energy=.5*(y@self.H@y)+2*(q@y)**4
            return energy,-(self.T@(self.H@y+8*q*(q@y)**3)).reshape(3,3)
        def solve(cap):
            return run(x,self.T@self.S,quartic,prior=np.eye(6),
                       controls=Controls(extra_probe_pairs=cap,ftol=1e-5))
        self.assertEqual(solve(0)["reason"],"needs_reassessment")
        result=solve(1)
        self.assertEqual(result["reason"],"candidate_unverified")
        self.assertGreater(result["accepted"],0)
        self.assertEqual(result["events"][-1]["kind"],"refresh")
        self.assertLess(np.linalg.norm(result["positions"]),1.e-5)
        self.assertLess(result["events"][-1]["curvature_eVA2"],-.9)

    def test_electronic_failure_before_new_column_is_not_used(self):
        def callback(x):
            result=self.force(x)
            callback.last_info={"electronic_ok":len(self.points)!=6}
            return result
        out=run(self.x,self.T@self.S,callback,prior=self.M,controls=Controls(extra_probe_pairs=2))
        self.assertEqual((out["reason"],out["detail"],out["confirmed"]),
                         ("electronic_failure","plus_3",6))
        self.assertIsNone(out["model"])

    def test_orthogonality_and_covariance_under_rotation_and_probe_mixing(self):
        rng=np.random.default_rng(727)
        W=np.linalg.qr(rng.normal(size=(6,6)))[0]
        self.H[3,0]=self.H[0,3]=1.5
        def direction(H,S,M):
            Q,A,w,V,_=core.projected(S,H@S)
            u=core.residual_probe(Q,A,V,M)[0]
            assert_allclose(Q.T@u,0.,atol=1e-12)
            return u
        u=direction(self.H,self.S,self.M)
        other=direction(W@self.H@W.T,W@self.S@[[2.,1.],[-1.,.3]],W@self.M@W.T)
        self.assertAlmostEqual(abs(other@W@u),1.)
