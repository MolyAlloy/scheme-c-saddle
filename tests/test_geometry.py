"""Self-contained, no case archive, calculator, or network needed."""
import unittest
from itertools import combinations

import numpy as np
from numpy.linalg import norm
from numpy.testing import assert_allclose
from ase import Atoms

from scheme_c.core import basis
from scheme_c.geometry import directions, prior


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.atoms = Atoms("NHO", positions=[[5.6, 0, 0], [.2, 0, 0], [1.6, 0, 0]],
                           cell=[[6, 0, 0], [1, 7, 0], [0, 0, 9]], pbc=[True, True, False])
        self.transfer = dict(type="transfer", atom=2, donor=1, acceptor=3)
        self.bond = dict(type="bond", atoms=[1, 3])

    def test_periodic_probes(self):
        D = directions(self.atoms, [self.transfer, self.bond])
        expected = np.zeros((3, 3, 2))
        expected[1, 0, 0] = 1
        expected[[0, 2], 0, 1] = [1/np.sqrt(2), -1/np.sqrt(2)]
        assert_allclose(D, expected.reshape(9, 2), atol=1e-12)
        assert_allclose(norm(basis(3).T @ D, axis=0), [np.sqrt(2/3), 1])
        reverse = directions(self.atoms, [self.transfer, dict(self.bond, sense="lengthen")])
        assert_allclose(reverse, D * [1, -1])
        isolated = self.atoms.copy()
        isolated.set_pbc(False)
        assert_allclose(directions(isolated, [self.transfer, self.bond]), -D)

    def test_nonorthogonal_probes_preserved(self):
        u, v = np.eye(9)[:2]
        D = directions(self.atoms, [dict(type="cartesian", vector=u),
                                    dict(type="cartesian", vector=(u+v).reshape(3, 3).tolist())])
        assert_allclose(D.T @ D, [[1, 2**-.5], [2**-.5, 1]])

    def test_invalid_probe_definitions(self):
        for probe in [dict(self.transfer, atom=0), dict(self.transfer, donor=True),
                      dict(self.transfer, atom=3), dict(self.transfer, atom=2.0),
                      dict(self.bond, atoms=[1, 4]), dict(self.bond, sign=-1),
                      dict(self.bond, sense="increase"), self.bond,
                      dict(type="cartesian", vector=np.ones((3, 3))),
                      dict(type="cartesian", vector=np.zeros(9))]:
            with self.subTest(probe=probe), self.assertRaises(ValueError):
                directions(self.atoms, [probe, self.bond])

    def test_internal_differential(self):
        # Nonplanar displacement of the central H, with N–H crossing the boundary.
        at = self.atoms.copy()
        at.positions[1] += [0, .26, .65]
        M = prior(at, dict(type="internal", ridge=2, bonds=[[1, 2, 17]], angles=[[1, 2, 3, 4]]))
        T = basis(len(at))

        def values(x):
            # Independent angle and bond calculation, using the known lattice image.
            a, b = x[0] - x[1] - at.cell[0], x[2] - x[1]
            return np.array([norm(a), np.arccos(a @ b / (norm(a)*norm(b)))])

        h = 1e-6
        J = np.column_stack([(values(at.positions+h*d) - values(at.positions-h*d))/(2*h)
                             for d in T.T.reshape((-1, 3, 3))])
        assert_allclose(M, 2*np.eye(6) + J.T @ np.diag([17, 4]) @ J, atol=2e-8, rtol=0)

    def test_matrix_projection(self):
        T = basis(3)
        P = T @ np.diag(np.arange(1, 7)) @ T.T  # Zero modes before projection.
        assert_allclose(prior(self.atoms, dict(type="matrix", matrix=P)), np.diag(np.arange(1, 7)), atol=1e-13)
        assert_allclose(prior(self.atoms, dict(type="matrix", matrix=np.eye(6))), np.eye(6))
        assert_allclose(prior(self.atoms, dict(type="isotropic")), 5*np.eye(6))

    def test_graph_and_ligand_trace(self):
        # Tiny graph fixture only. Each pair of T sites shares two off-axis bridges.
        t = np.array([[0., 0., 0.], [3., 0., 0.], [1.5, np.sqrt(6.75), 0.]])
        o = [(a+b)/2 + [0., 0., z] for a, b in combinations(t, 2) for z in (-.5, .5)]
        at = Atoms("Si3O6NH", positions=np.vstack((t, o, [2, 3, 2], [2, 3, 3])),
                   cell=[9, 9, 9], pbc=True)
        spec = dict(type="zeolite", t_atoms=[1, 2, 3], o_atoms=list(range(4, 10)), ridge=3)
        info = {}
        M = prior(at, spec, info)
        self.assertEqual((info["framework_bonds"], info["framework_angles"], info["rows"]), (12, 24, 36))
        self.assertAlmostEqual(np.trace(M), 3*30 + info["framework_trace"], places=10)
        custom = prior(at, dict(spec, bonds=[[10, 11, 12.5]]))
        self.assertAlmostEqual(np.trace(custom) - np.trace(M), 25, places=10)
        at.positions[4] += at.cell[0]
        assert_allclose(prior(at, spec), M, atol=1e-11, rtol=0)
        with self.assertRaisesRegex(ValueError, "neighbors"):
            prior(at, dict(spec, cutoff=1.0))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            prior(at, dict(spec, bonds=[[4, 1, 9]]))

    def test_invalid_priors(self):
        for spec in [dict(type="isotropic", ridge=0), dict(type="isotropic", ridg=3),
                     dict(type="internal", bonds=[[1, 3, -1]]),
                     dict(type="internal", angles=[[1, 2, 3, 5]]),  # linear
                     dict(type="internal", bonds=[[1, 2, 5], [2, 1, 5]]),
                     dict(type="matrix", matrix=np.zeros((6, 6))),
                     dict(type="matrix", matrix=np.eye(7)),
                     dict(type="matrix", matrix=np.triu(np.ones((6, 6))))]:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                prior(self.atoms, spec)


if __name__ == "__main__":
    unittest.main()
