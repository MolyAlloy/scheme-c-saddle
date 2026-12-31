"""Analytic surfaces, stale directions, and exact prefix replay. No electronic solver."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from ase import Atoms
from ase.io import read
from numpy.testing import assert_allclose

from scheme_c import Controls, core, run
from scheme_c.optimizer import Restart
from scheme_c.workflow import search


class Recovery(TestCase):
    def setUp(self):
        self.T = core.basis(3)
        self.x = np.array([0., 0., .3, 0., 0., 0.])
        self.B = np.diag([-1., 1., 4., 3., 3., 3.])
        self.H = self.B.copy()
        self.H[0, 0] = 1.
        self.H[0, 1] = self.H[1, 0] = 2.
        self.points = []

    def cart(self, u):
        return (self.T @ u).reshape(-1, 3)

    def evaluate(self, x):
        self.points.append(x.copy())
        v = self.T.T @ x.ravel()
        return .5*v@self.H@v, -self.cart(self.H@v)

    def solve(self, cap=4, interval=1, callback=None, checkpoint=None, **kwargs):
        m = core.inspect_model(self.B, np.eye(6)[0], self.B[:, 0])
        x = self.cart(self.x)
        restart = Restart(x, .5*self.x@self.H@self.x, -self.cart(self.H@self.x), m, 1, .05)
        return run(x, self.T[:, :2], callback or self.evaluate, prior=np.eye(6),
                   restart=restart, checkpoint=checkpoint, identity="quadratic",
                   controls=Controls(interval=interval, recovery_calls=cap, **kwargs))

    def test_settings_and_terminal_boundary(self):
        for cap in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                Controls(recovery_calls=cap)
        self.assertNotIn("recovery_calls", Controls().fixed_settings())
        self.assertEqual(Controls(recovery_calls=2).fixed_settings()["recovery_calls"], 2)
        for opts in (dict(interval=8), dict(pause_after=1), dict(cap=0)):
            result = self.solve(**opts)
            self.assertEqual(result["reason"], "needs_reassessment")
            self.assertEqual(result["events"][-1]["kind"], "refresh")
            self.assertEqual(result.get("recovery_calls", 0), 0)

    def test_two_new_columns_and_resume(self):
        self.H[np.ix_([0,1,3], [0,1,3])] = [[.1,.9,0],[.9,6,4],[0,4,3.2]]
        self.assertEqual(self.solve(cap=1)["reason"], "needs_reassessment")
        full = self.solve(cap=2)
        self.assertEqual((full["reason"], full["recoveries"]), ("candidate_unverified", 1))
        self.assertEqual([e["kind"] for e in full["events"][3:5]], ["recovery_1","recovery_2"])
        self.assertAlmostEqual(full["events"][4]["ritz"][0], np.linalg.eigvalsh(self.H)[0])
        with TemporaryDirectory() as d:
            self.points.clear()
            for calls in (2, 3, 4):
                part = self.solve(cap=2, max_calls=calls, checkpoint=d)
                self.assertEqual((part["reason"],part["recovery_calls"]), ("budget",calls-2))
            with self.assertRaises(ValueError):
                self.solve(cap=3, checkpoint=d)
            end = self.solve(cap=2, checkpoint=d)
            self.assertEqual((end["reason"],len(self.points)), (full["reason"],full["confirmed"]))
            assert_allclose(full["positions"], end["positions"])

    def test_diagnostic_does_not_shift_pause(self):
        self.x[0] = .1
        with TemporaryDirectory() as d:
            r = self.solve(interval=8, pause_after=8, checkpoint=d)
            self.assertEqual((r["reason"],r["accepted"]), ("pilot_pause",8))
            triggers = [e["trigger"] for e in r["events"] if "trigger" in e]
            self.assertEqual(triggers, ["axis_error"])
            self.assertTrue(r["events"][-1]["scheduled"])
            r = self.solve(interval=8, checkpoint=d)
            self.assertEqual((r["reason"],r["recovery_calls"]), ("candidate_unverified",2))
            self.assertEqual(len(self.points), r["confirmed"])

    def test_double_rejection_one_retry_and_prefixes(self):
        self.x[0] = .02
        self.assertEqual(self.solve(cap=0,interval=8)["reason"], "two_rejections")
        self.assertEqual(self.solve(cap=1,interval=8)["reason"], "two_rejections")
        with TemporaryDirectory() as d:
            self.points.clear()
            for calls in range(5, 10):
                part = self.solve(cap=3, interval=8, max_calls=calls, checkpoint=d)
                self.assertEqual(part["reason"], "budget")
            end = self.solve(cap=3, interval=8, checkpoint=d)
        self.assertEqual((end["reason"],end["rejected"],end["recovery_calls"]),
                         ("candidate_unverified",2,3))
        rows = end["events"]
        self.assertEqual(rows[5]["retry_model"], "complement_bfgs")
        self.assertTrue(rows[6]["temporary_model"])
        self.assertAlmostEqual(rows[6]["step_A"]**2, rows[6]["up_A"]**2+rows[6]["down_A"]**2)
        self.assertEqual([e["kind"] for e in rows[7:10]],
                         ["recovery_check","recovery_1","recovery_trial"])
        self.assertEqual(rows[7]["trigger"], "two_rejections")
        self.assertEqual(len(self.points), end["confirmed"])
        assert_allclose(self.points[6], self.points[3]+.01*self.cart(rows[7]["measured_direction"]))
        self.assertTrue(rows[-1]["terminal"])
        self.assertAlmostEqual(rows[-1]["curvature_eVA2"], -1.)

    def test_rejected_retry_stops_with_center_intact(self):
        self.x[0] = .02
        def bad_energy(p):
            e, f = self.evaluate(p)
            return e+(10 if len(self.points)==9 else 0), f
        r = self.solve(interval=8, callback=bad_energy)
        self.assertEqual((r["reason"],r["confirmed"],r["accepted"]), ("two_rejections",9,4))
        self.assertFalse(r["events"][-1]["accepted"])
        assert_allclose(r["positions"], self.points[3])

    def test_recheck_on_an_existing_trial_never_repeats_force(self):
        T = core.basis(2)
        radius = .02/np.sqrt(2)
        def force(p):
            u,v,w = T.T @ p.ravel()
            h = max(0., u-radius)
            grad = np.array([1-u+8e6*h**3,v,w])
            return u-u*u/2+(v*v+w*w)/2+2e6*h**4, -(T@grad).reshape(2,3)
        r = run(np.zeros((2,3)), T[:,:2], force, prior=np.eye(3),
                controls=Controls(radius=radius,recovery_calls=4))
        self.assertEqual((r["reason"],r["confirmed"],r["recovery_calls"]),("repeated_point",8,0))

    def test_temporary_and_permanent_modes_both_checked(self):
        # The two modes overlap the persistent one, but not each other.
        T, q = core.basis(2), np.eye(3)[0]
        B = np.array([[-.06,10,0],[10,.2,0],[0,0,.2]])
        model = core.inspect_model(B,q,B@q)
        start = Restart(np.zeros((2,3)),0.,-(T@q).reshape(2,3),model,3,.05)
        def change(s,side):
            z = np.array([0,1,side*.35])
            return q*(s@model.hq)+(model.hq+.06*q)*s[0]+100*(s@z)*z
        first = core.step(model,q,.05)
        trial = core.update(model,first,change(first,1))[0]
        def callback(p):
            s = T.T @ p.ravel()
            reject = np.linalg.norm(s) > .04
            e = 1. if reject else q@s+.5*s@trial.B@s
            g = q+change(s,1 if reject else -1)
            return e, -(T@g).reshape(2,3)
        r = run(start.x,T[:,:2],callback,prior=np.eye(3),restart=start,
                controls=Controls(recovery_calls=4))
        self.assertEqual(r["reason"], "mode_lost")
        self.assertLess(r["events"][-1]["mode_overlap"],.65)
        self.assertGreater(r["events"][-1]["persistent_overlap"],.65)

    def test_unsafe_or_ambiguous_measurements_stop(self):
        self.H[0,1] += .5
        self.assertIn("incompatible measurements",self.solve()["detail"])
        self.H[:2,:2] = [[1.,.5],[.5,-3.]]
        self.assertEqual(self.solve()["reason"], "mode_lost")
        self.H[:2,:2] = [[.01,.02],[.02,.01]]
        self.assertIn("ambiguous",self.solve()["detail"])
        self.H[:2,:2] = [[2.,0.],[0.,-1.]]
        r = self.solve()
        self.assertEqual((r["reason"],r["recovery_calls"]), ("needs_reassessment",0))
        self.H[0,1] = self.H[1,0] = .001
        self.assertEqual(self.solve(gradient_noise=1e-4)["recovery_calls"],0)

    def test_no_electronic_bypass_or_pending_reissue(self):
        def invalid(p):
            e, f = self.evaluate(p)
            invalid.last_info = {"electronic_ok": len(self.points)!=3}
            return e, f
        r = self.solve(callback=invalid)
        self.assertEqual((r["reason"],r["detail"]), ("electronic_failure","recovery_1"))
        def interrupted(p):
            if len(self.points)==2:
                raise RuntimeError("interrupted")
            return self.evaluate(p)
        with TemporaryDirectory() as d:
            self.points.clear()
            for cb in (interrupted, self.evaluate):
                r = self.solve(callback=cb, checkpoint=d)
                self.assertEqual((r["reason"],r["recovery_calls"],len(self.points)),
                                 ("needs_reconciliation",1,2))

    def test_smooth_rotation_from_fresh_initialization(self):
        # A smooth potential changes its unstable axis as z relaxes.
        def force(p):
            v = self.T.T @ p.ravel()
            t = np.clip((.3-v[2])/.05, 0., 1.)
            A = self.B + t*t*(3-2*t)*(self.H-self.B)
            g = A@v
            g[2] -= 3*t*(1-t)/.05*(v@(self.H-self.B)@v)
            return .5*v@A@v, -self.cart(g)
        a = Atoms("H3", positions=self.cart(self.x))
        probes = [dict(type="cartesian",vector=v.tolist()) for v in self.T[:,:2].T]
        with TemporaryDirectory() as d:
            r = search(a,probes,dict(type="isotropic",ridge=4.),force,d,
                       identity="moving",controls=Controls(interval=1,recovery_calls=2))
            self.assertEqual((r["reason"],r["recovery_calls"],r["recoveries"]),
                             ("candidate_unverified",1,1))
            self.assertAlmostEqual(r["last_curvature_eVA2"],-1.)
            records = json.loads((Path(d)/"points.json").read_text())["records"]
            self.assertEqual(records[-1]["kind"],"refresh")
            frames = read(Path(d)/"centers.extxyz",index=":")
            self.assertEqual(len(frames),1+r["accepted"])
            assert_allclose(frames[-1].positions,records[-2]["x"],atol=1e-8)
