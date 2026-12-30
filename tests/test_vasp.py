"""Portable offline tests. All POTCAR and OUTCAR snippets below are synthetic."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scheme_c.vasp import VaspSinglePoint, read_outcar


POSCAR = """two species
 1
 4 0 0
 0 5 0
 0 0 6
 H Cu
 1 1
Direct
 0 0 0
 .25 .2 .5
"""

# A tiny test executable consumes each generated POSCAR. No VASP or MPI required.
FAKE = r'''
from pathlib import Path
import sys
if 'fail' in sys.argv:
    sys.exit(19)
lines = Path("POSCAR").read_text().splitlines()
assert "Cartesian" in lines
a,b = lines[-2:]
force_a,force_b,energy = "-1.0 0.2 -3.0D-04", "1.0 -0.2 0.0003", -9.4
if 'saddle' in sys.argv:
    x,y,z = [float(i)-float(j)+h for i,j,h in zip(a.split(),b.split(),[1,1,3])]
    energy = -x*x+2*y*y+3*z*z
    force_a = f"{2*x} {-4*y} {-6*z}"
    force_b = f"{-2*x} {4*y} {6*z}"
Path("OUTCAR").write_text(f""" test solver
 TITEL = PAW_PBE H
 TITEL = PAW_PBE Cu_pv
 ions per type = 1 1
 Iteration 1( 1)
 free energy TOTEN = 1000 eV
 Iteration 1( 2)
 aborting loop because EDIFF is reached
 direct lattice vectors      reciprocal lattice vectors
 4 0 0  .25 0 0
 0 5 0  0 .2 0
 0 0 6  0 0 .16666667
 POSITION         TOTAL-FORCE (eV/Angst)
 -------------------------------------------------
 {a}   {force_a}
 {b}   {force_b}
 -------------------------------------------------
 free  energy   TOTEN  = {energy} eV
 energy  without entropy= -9.0  energy(sigma->0) = -9.2
 General timing and accounting informations for this job:
 Elapsed time (sec): 1.13
""")
'''


class VaspPointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.template = self.root / "template"
        self.template.mkdir()
        (self.template / "POSCAR").write_text(POSCAR)
        (self.template / "INCAR").write_bytes(b"NSW = 0 ; ENCUT = 400 ! arbitrary\r\nKSPACING=.3\r\n")
        (self.template / "POTCAR").write_text("TITEL = PAW_PBE H\nTITEL = PAW_PBE Cu_pv\n")
        shim = self.root / "fake point.py"
        shim.write_text(FAKE)
        self.argv = [sys.executable, str(shim)]

    def point(self, command=None, **kw):
        return VaspSinglePoint(self.template, self.argv if command is None else command,
                               self.root / "points", **kw)

    def test_point_roundtrip_toten_not_e0(self):
        for stale in ("OUTCAR", "STOPCAR", "CHGCAR", "WAVECAR"):
            (self.template / stale).write_text("stale")
        calc = self.point()
        xyz = calc.atoms.positions.copy()
        np.testing.assert_allclose(xyz[1], [1., 1., 3.])
        xyz[0, 0] -= .017
        e, f = calc(xyz)
        p = calc.last_directory
        self.assertEqual(-9.4, e)
        np.testing.assert_allclose(f, [[-1., .2, -.0003], [1., -.2, .0003]])
        self.assertEqual(2, calc.last_info["scf"])
        self.assertTrue(calc.last_info["scf_converged"])
        self.assertTrue(calc.last_info["electronic_ok"])
        self.assertEqual(1.13, calc.last_info["elapsed_s"])
        self.assertEqual((self.template / "INCAR").read_bytes(), (p / "INCAR").read_bytes())
        for name in ("KPOINTS", "STOPCAR", "CHGCAR", "WAVECAR"):
            self.assertFalse((p / name).exists())
        calc(xyz)
        self.assertNotEqual(p, calc.last_directory)
        self.assertTrue((p / "OUTCAR").is_file())
        self.assertEqual(POSCAR, (self.template / "POSCAR").read_text())

    def test_verify_position_periodicity_and_failures(self):
        calc = self.point()
        calc(calc.atoms.positions)
        path = calc.last_directory / "OUTCAR"
        text = path.read_text()
        atoms = calc.atoms
        atoms.positions[1, 0] += 4.
        self.assertEqual(-9.4, read_outcar(path, atoms)[0])
        atoms.positions[1, 0] += .02
        with self.assertRaisesRegex(ValueError, "position"):
            read_outcar(path, atoms)
        for old, new in [("EDIFF is reached", "SCF not converged"),
                         ("TOTAL-FORCE", "missing"),
                         ("Elapsed time", "missing"),
                         ("-9.4", "NaN"),
                         ("-3.0D-04", "inf"),
                         ("Cu_pv", "Ti_pv"),
                         ("0 5 0", "0 6 0")]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                path.write_text(text.replace(old, new))
                read_outcar(path, calc.atoms)
        path.write_text(text * 2)
        with self.assertRaisesRegex(ValueError, "one POSITION"):
            read_outcar(path, calc.atoms)

    def test_identity_tracks_inputs_and_command(self):
        before = self.point()
        self.assertEqual(before.identity, self.point().identity)
        self.assertNotEqual(before.identity, self.point(self.argv+["new"]).identity)
        (self.template / "KPOINTS").write_text("test")
        self.assertNotEqual(before.identity, self.point().identity)
        (self.template / "INCAR").write_text("NCORE=2\n")
        with self.assertRaisesRegex(RuntimeError, "template changed"):
            before(before.atoms.positions)
        self.assertFalse(before.last_info)

    def test_malformed_or_unsuitable_templates(self):
        for args in ["vasp_std", [], [""]]:
            with self.assertRaises(ValueError):
                self.point(args)
        for tail in ["\n1 0 0\n0 0 0\n", "\n0 0 0\n"]:
            (self.template / "POSCAR").write_text(POSCAR + tail)
            with self.assertRaisesRegex(ValueError, "extra POSCAR"):
                self.point()
        (self.template / "POSCAR").write_text(POSCAR.replace("H Cu", "Cu H"))
        with self.assertRaisesRegex(ValueError, "groups"):
            self.point()
        (self.template / "POSCAR").write_text(POSCAR)
        for tag in ("NSW=20", "IBRION=44", "INTERACTIVE=.true.", "ICHARG=11",
                    "ISTART=1", "ICHARG=1"):
            (self.template / "INCAR").write_text(tag)
            with self.subTest(tag=tag), self.assertRaises(ValueError):
                self.point()

    def test_legacy_header_and_explicit_extras(self):
        (self.template / "POSCAR").write_text(POSCAR.replace(" H Cu\n", "") + "\n0 0 0\n0 0 0\n")
        (self.template / "INCAR").write_text("ISTART=1\n")
        (self.template / "WAVECAR").write_text("test only")
        calc = self.point(extra_files=["WAVECAR"])
        calc(calc.atoms.positions)
        self.assertEqual("test only", (calc.last_directory / "WAVECAR").read_text())
        self.assertEqual(["1", "1"], (calc.last_directory / "POSCAR").read_text().splitlines()[5].split())

    def test_failed_command_keeps_its_own_logs(self):
        calc = self.point(self.argv + ["fail"])
        with self.assertRaisesRegex(RuntimeError, "19"):
            calc(calc.atoms.positions)
        self.assertEqual({}, calc.last_info)
        self.assertTrue((calc.last_directory / "stderr").exists())

    def test_fresh_search_and_replay_through_file_backend(self):
        from scheme_c.optimizer import Controls
        from scheme_c.workflow import search
        calc = self.point(self.argv + ["saddle"])
        probes = [{"type": "cartesian", "vector": [1, 0, 0, -1, 0, 0]},
                  {"type": "cartesian", "vector": [0, 1, 0, 0, -1, 0]}]
        params = calc.atoms, probes, {"type": "isotropic"}, calc, self.root / "search"
        controls = Controls(require_info=True)
        outcome = search(*params, controls=controls)
        self.assertEqual(outcome["reason"], "candidate_unverified")
        self.assertEqual(outcome["confirmed"], 6)
        self.assertEqual(outcome["stage_scf"], 12)
        self.assertAlmostEqual(outcome["last_curvature_eVA2"], -4.)
        second = search(*params, controls=controls, resume=True)
        self.assertEqual(second["issued_this_invocation"], 0)
        self.assertEqual(len(list(calc.directory.iterdir())), 6)
