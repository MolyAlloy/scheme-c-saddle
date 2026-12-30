"""Local geometry checks need only a template POSCAR and a probe specification."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from scheme_c.geometry_check import check_geometry


POSCAR = """three atoms
1
5 0 0
0 5 0
0 0 5
O H
1 2
Direct
0 0 0
0.8 0 0
0 0.2 0
"""


class GeometryCheckTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "job.json"
        self.template = self.path.parent / "template"
        self.template.mkdir()
        self.poscar = self.template / "POSCAR"
        self.poscar.write_text(POSCAR)
        self.config = dict(backend=dict(type="vasp", template="template"),
                           probes=[dict(type="bond", atoms=[1, 2], sense="shorten"),
                                   dict(type="bond", atoms=[1, 3], sense="lengthen")],
                           prior=dict(type="isotropic"), track=[[1, 2], [1, 3]])

    def check(self):
        self.path.write_text(json.dumps(self.config), encoding="utf-8-sig")
        return check_geometry(self.path)

    def test_poscar_only_and_projected_directions(self):
        report = self.check()
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["status"], "geometry_only")
        self.assertEqual(report["calculator_calls"], 0)
        self.assertEqual((report["atoms"], report["dimension"]), (3, 6))
        self.assertEqual(report["species_counts"], [["O", 1], ["H", 2]])
        self.assertEqual(report["poscar_sha256"], sha256(self.poscar.read_bytes()).hexdigest())
        self.assertAlmostEqual(report["initial_distances_A"]["O1-H2"], 1.0)
        first, second = report["probe_derivatives"]
        self.assertLess(first["O1-H2"], 0)
        self.assertGreater(second["O1-H3"], 0)
        self.assertNotIn("declared_spin", report)
        self.assertIn("POTCAR", report["not_checked"])
        self.assertEqual(set(self.template.iterdir()), {self.poscar})

    def test_interactive_incar_is_informational_only(self):
        self.config["backend"]["type"] = "vasp_interactive"
        (self.template / "INCAR").write_text("ISPIN=2; NUPDOWN=0 ! trial\nMAGMOM=3*0\n")
        report = self.check()
        self.assertEqual(report["declared_spin"], {"ISPIN": "2", "NUPDOWN": "0", "MAGMOM": "3*0"})
        self.assertIn("electronic settings", report["not_checked"])
        self.assertEqual(report["status"], "geometry_only")

    def test_requires_single_unconstrained_labeled_poscar(self):
        for name, text in [
                ("unlabeled", POSCAR.replace("O H\n", "")),
                ("axis", POSCAR + "\n1 0 0\n0 0 0\n0 0 0\n"),
                ("second frame", POSCAR + POSCAR),
                ("constraints", POSCAR.replace("Direct", "Selective dynamics\nDirect"))]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.poscar.write_text(text)
                self.check()

    def test_rejects_ambiguous_input_and_bad_probes(self):
        for update in [dict(backend=dict(type="external", template="template")),
                       dict(structure="other.vasp"), dict(format="vasp"),
                       dict(track=[[1, 4]]), dict(probes=[self.config["probes"][0]] * 2)]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.path.write_text(json.dumps(self.config | update))
                check_geometry(self.path)
