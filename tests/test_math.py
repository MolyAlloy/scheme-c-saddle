"""Independent algebraic checks of the translated frame and index-one model."""

import unittest

import numpy as np
from numpy.linalg import eigh, eigvalsh, norm, qr, solve
from numpy.testing import assert_allclose


from scheme_c import core


def coupled():
    # The first two axes are chemical Ritz vectors. Neither is an eigenvector.
    # Rotate the entire problem and mix/scale probes, retaining a known answer.
    rng = np.random.default_rng(814)
    V = qr(rng.normal(size=(6, 6)))[0]
    M = rng.normal(size=(6, 6))
    M = 2 * np.eye(6) + M.T @ M
    Y = np.array([[-2., 0.], [0., 4.], [1., 2.], [-2., 1.], [.4, 3.], [1., .5]])
    mix = np.array([[.3, -.8], [.7, .1]])
    S = V[:, :2] @ mix
    return core.initialize(S, V @ Y @ mix, V @ M @ V.T), V, M, Y


def assert_model(model):
    # Full inertia and the restricted quadratic form are separate checks.
    B, q = model.B, model.q
    assert_allclose(B.T, B, atol=1e-12, rtol=0)
    assert_allclose(norm(q), 1., atol=1e-12, rtol=0)
    assert_allclose(B @ q, model.hq, atol=1e-10, rtol=0)
    eig = eigvalsh(B)
    assert_allclose(model.eig, eig, atol=1e-10, rtol=0)
    assert_allclose(norm(model.n), 1., atol=1e-12, rtol=0)
    assert_allclose(B @ model.n, eig[0]*model.n, atol=1e-10, rtol=0)
    Z = qr(q[:, None], mode="complete")[0][:, 1:]
    np.linalg.cholesky(Z.T @ B @ Z)
    if not eig[0] < 0 < eig[1] or q @ B @ q >= 0:
        raise AssertionError("wrong inertia or nonnegative lock")


class Completion(unittest.TestCase):
    def test_translation_metric_and_synchronized_column_scaling(self):
        T = core.basis(5)
        assert_allclose(T @ T.T, np.kron(np.eye(5)-.2, np.eye(3)), atol=1e-14)
        X = np.zeros((15, 2))
        X[0, 0] = 1.
        X[[4, 7], 1] = [2**-.5, -2**-.5]
        S = T.T @ X
        assert_allclose(S.T @ S, np.diag([.8, 1.]), atol=1e-14)
        H = 3*np.eye(12) - 5*np.outer(S[:, 0], S[:, 0])/.8
        # Projected central differences from raw forces on a Cartesian quadratic.
        F = lambda positions: -T @ H @ T.T @ positions
        Y = T.T @ (F(-.01*X) - F(.01*X))/.02
        model = core.initialize(S, Y, 3*np.eye(12))
        assert_allclose(model.B, H, atol=1e-12)

    def test_conditional_completion_preserves_relaxed_compliance(self):
        model, V, M, Y = coupled()
        assert_model(model)
        B = V.T @ model.B @ V
        assert_allclose(B[:, :2], Y, atol=1e-12)
        assert_allclose(abs(model.q @ V[:, 0]), 1., atol=1e-12)
        self.assertLess(abs(model.n @ model.q), .999)
        # The environmental block of the inverse *restricted* Hessian is
        # unchanged. This and the two measured columns uniquely determine B.
        E = np.eye(5)[:, 1:]
        compliance = lambda A: E.T @ solve(A[1:, 1:], E)
        assert_allclose(compliance(B), compliance(M), atol=1e-12, rtol=0)

    def test_original_schur_and_compatible_columns(self):
        _, V, _, Y = coupled()
        S = V[:, :2]
        raw = Y.copy()
        raw[0, 1], raw[1, 0] = 1e-4, -1e-4
        for method in ("conditional", "schur"):
            m = core.initialize(S, V @ raw, 10*np.eye(6), method=method)
            assert_model(m)
            B = V.T @ m.B @ V
            assert_allclose(B[:, :2], Y, atol=1e-12)
            u, v = Y[2:].T
            D = 10*np.eye(4) + np.outer(v, v)/4.
            if method == "schur":
                D += np.outer(u, u)/2.
            assert_allclose(B[2:, 2:], D, atol=1e-12)

    def test_reject_dependent_and_incompatible_measurements(self):
        S = np.eye(3)[:, :2]
        H = np.diag([-2., 3., 4.])
        for scale in (0., 1e-6):
            X = S @ np.array([[1., 1.], [0., scale]])
            with self.assertRaises(core.ModelError):
                core.initialize(X, H @ X, np.eye(3))
        Y = H @ S
        Y[0, 1], Y[1, 0] = 4., -4.
        with self.assertRaises(core.ModelError):
            core.initialize(S, Y, np.eye(3))

    def test_clipped_denominator_conceals_a_second_negative_root(self):
        # C_CROSSCHECK F2. In the old rule D=10+1/.1, and counting
        # lambda<-.05 misses the spurious second root near -.0399.
        wrong = np.array([[-2., 0., 0.], [0., .01, 1.], [0., 1., 20.]])
        self.assertTrue(-.05 < eigvalsh(wrong)[1] < 0.)
        S = np.eye(3)[:, :2]
        for method in ("conditional", "schur"):
            with self.assertRaises(core.ModelError):
                core.initialize(S, wrong @ S, 10*np.eye(3), method=method)

    def test_ritz_sign_and_resolution(self):
        S = np.eye(3)[:, :2]
        for a, p in ((-2., -1.), (-2., -.001), (-2., 0.), (-2., .1),
                     (-.05, 1.), (1., 2.)):
            with self.subTest(roots=(a, p)), self.assertRaises(core.ModelError):
                core.initialize(S, S @ np.diag([a, p]), np.eye(3))

    def test_declared_error_can_make_either_sign_inconclusive(self):
        S = np.eye(3)[:, :2]
        for roots in ((-.15, 2.), (-2., .15)):
            with self.assertRaises(core.ModelError):
                core.initialize(S, S @ np.diag(roots), np.eye(3), curvature_error=.2)
        m = core.initialize(S, S @ np.diag([-2., 3.]), np.eye(3))
        with self.assertRaises(core.ModelError):
            core.refresh(m, m.n, -.15*m.n, curvature_error=.2)

    def test_one_negative_root_does_not_imply_spd_complement(self):
        B = np.diag([-10., 1., 2.])
        q = np.array([1., 1., 0.])/np.sqrt(2.)
        self.assertLess(q @ B @ q, 0.)
        with self.assertRaises(core.ModelError):
            core.inspect_model(B, q, B @ q)

    def test_reject_corrupt_lock_asymmetry_and_unresolved_inertia(self):
        q = np.eye(3)[0]
        for p in (-.001, 0., 1e-15):
            B = np.diag([-2., p, 1.])
            with self.assertRaises(core.ModelError):
                core.inspect_model(B, q, B @ q)
        B = np.diag([-2., 1., 3.])
        with self.assertRaises(core.ModelError):
            core.inspect_model(B, q, B @ q + np.eye(3)[2])
        B[1, 2] = .3
        with self.assertRaises(core.ModelError):
            core.inspect_model(B, q, B @ q)

    def test_a_hidden_negative_root_is_unidentifiable(self):
        # Even an exact HVP on the final axis cannot disambiguate this pair.
        H1, H2 = np.diag([-2., 3., 1.]), np.diag([-2., 3., -1.])
        S = np.eye(3)[:, :2]
        assert_allclose(H1 @ S, H2 @ S)
        m = core.initialize(S, H2 @ S, np.eye(3))
        assert_allclose(H1 @ m.n, H2 @ m.n)
        m = core.refresh(m, m.n, H2 @ m.n)
        assert_model(m)
        self.assertLess(eigvalsh(H2)[1], 0.)


class LockedUpdates(unittest.TestCase):
    def test_inverse_bfgs_and_secant_defect_in_locked_frame(self):
        # Independent inverse-BFGS identity in a prescribed complement.
        m, V, _, _ = coupled()
        q, Z = m.q, V[:, 1:]
        h = m.hq.copy()
        rng = np.random.default_rng(115)
        for i in range(12):
            z = .02*rng.normal(size=5)
            b = .03*(-1)**i
            s = b*q + Z @ z
            L = Z.T @ m.B @ Z
            f = (2. if i % 2 else -1.) * (L @ z)
            f += .1 * np.r_[-z[1], z[0], 0., 0., 0.]
            y = b*h + Z @ f + (h @ (Z @ z) + .01)*q
            m, info = core.update(m, s, y)
            assert_model(m)
            assert_allclose(m.B @ q, h, atol=1e-10, rtol=0)
            self.assertAlmostEqual(info["defect"], .01)
            theta = 1. if i % 2 else .4
            self.assertAlmostEqual(info["theta"], theta)
            ft = theta*f + (1-theta)*(L @ z)
            assert_allclose(m.B @ s - y, -.01*q + Z @ (ft-f), atol=1e-11)
            P = np.eye(5)-np.outer(z, ft)/(z @ ft)
            expected = P @ solve(L, P.T) + np.outer(z, z)/(z @ ft)
            assert_allclose(solve(Z.T @ m.B @ Z, np.eye(5)), expected, atol=1e-10)
            self.assertLessEqual(norm(core.step(m, y, .05)), .05 + 1e-10)

    def test_skip_almost_pure_lock_or_tiny_displacement(self):
        m, V, _, _ = coupled()
        B = m.B.copy()
        for s in (0*m.q, 1e-9*V[:, 2], .05*m.q + 3e-8*V[:, 2]):
            new, info = core.update(m, s, V[:, 3])
            self.assertIsNone(info["theta"])
            assert_allclose(new.B, B, atol=1e-13)

    def test_crossing_invisible_to_reciprocity(self):
        # E=x^2(-1+100z)/2 + z^2 + w^2(1-100z)/2.
        # On x=w=0 the gradient secant stays exact as the negative mode swaps.
        H = lambda z: np.diag([-1.+100*z, 2., 1.-100*z])
        S = np.eye(3)[:, :2]
        m = core.initialize(S, H(0.) @ S, np.eye(3))
        m, info = core.update(m, .02*S[:, 1], .04*S[:, 1])
        self.assertAlmostEqual(info["defect"], 0.)
        self.assertGreater(norm(m.hq - H(.02) @ m.q), 1.9)
        with self.assertRaises(core.ModelError):
            core.refresh(m, m.n, H(.02) @ m.n)

    def test_refresh_non_eigen_probe_keeps_projected_absolute_hessian(self):
        m, V, _, _ = coupled()
        d = V[:, 0] + .15*V[:, 2]
        d /= norm(d)
        h = -1.5*d + V[:, 3]
        Z = qr(d[:, None], mode="complete")[0][:, 1:]
        absolute = (m.vec * abs(m.eig)) @ m.vec.T
        new = core.refresh(m, d, h)
        assert_model(new)
        assert_allclose(abs(d @ new.q), 1., atol=1e-12)
        assert_allclose(new.B @ d, h, atol=1e-12)
        assert_allclose(Z.T @ new.B @ Z, Z.T @ absolute @ Z, atol=1e-12)
        self.assertGreater(norm(new.B @ m.q - m.hq), .1)


class PartitionedRFO(unittest.TestCase):
    def test_augmented_eigenproblem_free_and_restricted(self):
        # Choose alpha first and compute its radius via *two* augmented
        # eigensystems, independently of the optimizer's scalar root solver.
        m, _, _, _ = coupled()
        w, V = eigh(m.B)
        d = np.array([.8, .9, -.6, .05, 1.1, -.2])
        for alpha in (1., 500., 20000.):
            result = np.empty_like(w)
            for block, root in ((slice(0, 1), -1), (slice(1, None), 0)):
                A = np.diag(np.r_[0., w[block]])
                A[0, 1:] = A[1:, 0] = np.sqrt(alpha)*d[block]
                v = eigh(A)[1][:, root]
                result[block] = v[1:]/(v[0]*np.sqrt(alpha))
            radius = 2. if alpha == 1. else norm(result)
            step = core.step(m, V @ d, radius)
            assert_allclose(step, V @ result, atol=1e-10, rtol=0)
            self.assertLessEqual(norm(step), radius + 1e-10)

    def test_step_floor_never_changes_reported_curvatures(self):
        H = np.diag([-.08, 3., .04])
        S = np.eye(3)[:, :2]
        m = core.initialize(S, H @ S, .04*np.eye(3))
        assert_allclose(core.step(m, np.zeros(3), .05), 0.)
        for i, sign in ((0, 1.), (2, -1.)):
            g = np.eye(3)[i]*.001
            dx = core.step(m, g, .05)
            assert_allclose(dx, sign * 2*g/(.1 + np.sqrt(.1**2 + 4*g@g)))
        assert_allclose(m.eig, [-.08, .04, 3.])
        assert_allclose(m.B, H, atol=1e-12)
