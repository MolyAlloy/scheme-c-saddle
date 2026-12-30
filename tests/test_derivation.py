"""Recalculate the hand example and O50 diagnostics in sections 7 and 10."""
from pathlib import Path
from unittest import TestCase
import numpy as np
from scheme_c import core, optimizer
from scheme_c.cli import case
from scheme_c.workflow import prepare

EX = Path(__file__).resolve().parents[1]/"examples"/"o50"


class Derivation(TestCase):
    def test_hand_example(self):
        M = np.array([[5.,0,0],[0,4,1],[0,1,7]])
        S = np.eye(3)[:,:2]
        Y = np.array([[-2.,0],[0,4],[1,2]])
        m = core.initialize(S,Y,M)
        np.testing.assert_allclose(m.B,[[-2,0,1],[0,4,2],[1,2,7.75]])
        np.testing.assert_allclose(m.n,[.99353,.03534,-.10795],atol=5.1e-6)
        s,y = np.array([.01,.02,0]),np.array([-.02,0,.03])
        new,info = core.update(m,s,y)
        self.assertAlmostEqual(info["theta"],.8)
        np.testing.assert_allclose(new.B,[[-2,0,1],[0,.8,1.2],[1,1.2,8.55]])
        np.testing.assert_allclose(new.B@s-y,[0,.016,.004],atol=1e-12)

    def test_historical_chemical_signs_and_cost(self):
        a,p,prior,*_=case(EX/"case.json",EX)
        D,M,_=prepare(a,p,prior)
        T=core.basis(len(a))
        with np.load(EX/"reference.npz",allow_pickle=False) as z:
            F,E,x=z["forces"],z["energy"],z["x"]
        S=T.T@D
        Y=T.T@np.column_stack([(F[i+1]-F[i]).ravel()/.02 for i in (1,3)])
        L=np.linalg.norm(S,axis=0)
        K=(S/L).T@(Y/L)
        np.testing.assert_allclose(K,[[-1.559589,-4.632499],[-4.631195,16.914900]],atol=5.1e-7,rtol=0)
        m=core.initialize(S,Y,M)
        np.testing.assert_allclose(m.eig[:2],[-5.073693,3.670572],atol=5.1e-7,rtol=0)
        g=-T.T@F[0].ravel()
        s=core.step(m,g,.05)
        pred=optimizer.prediction(m,g,s,T.T@(F[0]-F[5]).ravel(),E[5]-E[0],0)
        np.testing.assert_allclose([pred["predicted_dE_eV"],pred["dE_eV"]],[-.11932909,-.11870692],atol=5.1e-9,rtol=0)
        d=x[-1]-x[-2]
        k=2*(E[-1]-E[-2]+np.sum(F[-2]*d))/np.sum(d*d)
        self.assertAlmostEqual(k,-4.02918,places=5)
