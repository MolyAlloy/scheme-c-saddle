"""Offline CLI integration with a synthetic, stdin-driven force calculator."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from scheme_c.cli import main
from scheme_c.interactive import SCF


# Use a real child process to test stdin, stdout, file visibility and EOF.
# The potential is quadratic in the first two atoms' relative displacement.
FAKE = r'''
from pathlib import Path
import sys

tags = dict(line.split("=", 1) for line in Path("INCAR").read_text().splitlines())
spin = int(tags["ISPIN"])
nsw = int(tags["NSW"])
pos = Path("POSCAR").read_text().splitlines()
count = sum(map(int, pos[6].split()))
assert pos[7].lower().startswith("c")
xyz = [list(map(float, r.split())) for r in pos[8:8+count]]
cell = [list(map(float, r.split())) for r in pos[2:5]]
out = open("OUTCAR", "w", buffering=1)
oz = open("OSZICAR", "w", buffering=1)
print("synthetic solver", file=out)
print(Path("POTCAR").read_text(), file=out)
print(" ions per type =", pos[6], file=out)
print(" NIONS =", count, file=out)
print(" ISPIN =", 1 if "bad-spin" in sys.argv else spin, file=out)
if "NUPDOWN" in tags:
    print(" NUPDOWN =", 0 if "bad-updown" in sys.argv else tags["NUPDOWN"], file=out)
print(" NSW =", nsw, " IBRION = 11 EDIFFG = 0 ISIF = 2 POTIM = 0 IWAVPR = 11", file=out)
print(" direct lattice vectors                 reciprocal lattice vectors", file=out)
for row in cell:
    print(*row, 0, 0, 0, file=out)

for i in range(1, nsw+1):
    x, y, z = [a-b+c for a,b,c in zip(*xyz[:2], [1,1,3])]
    e = -9 - x*x + 2*y*y + 3*z*z
    forces = [[2*x,-4*y,-6*z], [-2*x,4*y,6*z]] + [[0,0,0]]*(count-2)
    if "rotate" in sys.argv:
        t = max(0., min(1., (.4-z)/.06))
        w = t*t*(3-2*t)
        e += w*(2*x*x + 4*x*y)
        forces[0] = [2*x-4*w*(x+y), -4*y-4*w*x,
                     -6*z+100*t*(1-t)*(2*x*x+4*x*y)]
        forces[1] = [-f for f in forces[0]]
    if "minimum" in sys.argv:
        e += 2*x*x
        forces[0][0] *= -1
        forces[1][0] *= -1
    if "early-ediff" in sys.argv:
        print(" aborting loop because EDIFF is reached", file=out)
    for k in (1, 2):
        print(f" Iteration {i}( {k})", file=out)
        print(f" free energy TOTEN = {e+1:.12f} eV", file=out)
        print(" LOOP: cpu time 0.01: real time 0.01", file=out)
        line = f"DAV: {k} {e+1:.12f} 0.0 0.0 10 0.0"
        if k == 2 and any(flag in sys.argv for flag in ("trl", "duplicate-trl", "skipped-trl")):
            line = f" trl {k:3d}  {e+1:.12E}  -0.21E-07  -0.22E-07  10  0.84E-06  -0.31E-06"
            if "duplicate-trl" in sys.argv:
                print(line, file=oz)
            if "skipped-trl" in sys.argv:
                line = line.replace("trl   2", "trl   3")
        print(line, file=oz)
        print(line, flush=True)
    if "no-ediff" not in sys.argv and "early-ediff" not in sys.argv:
        print(" aborting loop because EDIFF is reached", file=out)
    if spin == 2:
        print(" magnetization (x)\n # of ion   s   p   d   tot\n -------", file=out)
        for j in range(count):
            if "short-spin" in sys.argv and not j:
                print(j+1, 0, file=out)
            else:
                print(j+1, 0, 0, 0, [1.2, -0.2, 0][j], file=out)
    print(" POSITION             TOTAL-FORCE (eV/Angst)", file=out)
    print(" ---------------------------------------------", file=out)
    if "bad-position" in sys.argv and i == 2:
        xyz[0][0] += .1
    for r, f in zip(xyz, forces):
        print(*r, *f, file=out)
    print(" ---------------------------------------------", file=out)
    print(" FREE ENERGIE OF THE ION-ELECTRON SYSTEM (eV)", file=out)
    print(f" free energy TOTEN = {e:.12f} eV", file=out)
    print(" energy without entropy= -8.1  energy(sigma->0) = -8.2", file=out)
    mag = " mag= 1.0000" if spin == 2 else ""
    if "bad-mag" in sys.argv:
        mag = " mag= 0.0000"
    summary = f" {i} F= {e:.12f} E0= -8.2 d E = 0.0{mag}"
    print(summary, file=oz)
    print(summary)
    print("POSITIONS: reading from stdin", flush=True)
    first = sys.stdin.readline()
    print(" LOOP+: cpu time 0.02: real time 0.02", file=out)
    if not first:
        # The real 5.4.4 build may echo an ACK on EOF without another force.
        print("POSITIONS: read from stdin", flush=True)
        break
    rows = [first] + [sys.stdin.readline() for _ in range(count-1)]
    assert sys.stdin.readline() == "\n"
    xyz = []
    for row in rows:
        frac = list(map(float, row.split()))
        assert len(frac) == 3
        xyz.append([sum(u*v for u,v in zip(frac, col)) for col in zip(*cell)])
    print("POSITIONS: read from stdin", flush=True)
print(" General timing and accounting informations for this job:", file=out)
print(" Elapsed time (sec):", .02*i, file=out)
if "extra" in sys.argv:
    print("DAV: 1 -9.0 0.0 0.0 1 0.0", file=oz)
if "extra-trl" in sys.argv:
    print(" trl   1 -8.0 0.0 0.0 10 0.0", file=oz)
if "nonzero" in sys.argv:
    sys.exit(9)
'''


class InteractiveTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run_dir = self.root / "run with spaces"
        self.template = self.root / "template"
        self.template.mkdir()
        self.fake = self.root / "mock solver.py"
        self.fake.write_text(FAKE)
        self.config = self.root / "job.json"

    def configure(self, spin, *flags):
        pos = "synthetic\n1\n4 0 0\n1 5 0\n0 0 6\nH O\n1 "
        pos += f"{spin}\nCartesian\n1 1 1\n2 2 4\n"
        if spin == 2:
            pos += "3 2 1\n"
        (self.template / "POSCAR").write_text(pos)
        (self.template / "POTCAR").write_text(" TITEL = PAW_PBE H\n TITEL = PAW_PBE O\n")
        text = ("INTERACTIVE=.TRUE.\nIBRION=-1\nNSW=20\nEDIFFG=0\nISIF=2\n"
                f"POTIM=0\nIWAVPR=11\nISPIN={spin}\nKSPACING=.3\n")
        if spin == 2:
            text += "NUPDOWN=1\nMAGMOM=1 2*0\n"
        (self.template / "INCAR").write_text(text)
        backend = dict(type="vasp_interactive", template="template",
                       command=[sys.executable, str(self.fake), *flags], timeout=5)
        extra = [0, 0, 0] if spin == 2 else []
        probes = [dict(type="cartesian", vector=v+extra)
                  for v in ([1, 0, 0, -1, 0, 0], [0, 1, 0, 0, -1, 0])]
        self.config.write_text(json.dumps(dict(backend=backend, probes=probes,
            prior=dict(type="isotropic"), controls=dict(require_info=True, max_calls=20))))

    def invoke(self, action, *args, want=0):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            code = main([action, str(self.config), *map(str, args)])
        self.assertEqual(code, want, output.getvalue())
        if code != 2:
            return json.loads(output.getvalue())

    def sessions(self):
        return set((self.run_dir / "calls").glob("session-*"))

    def records(self):
        return json.loads((self.run_dir / "points.json").read_text())["records"]

    def check_frames(self, session, n):
        text = (session / "OUTCAR").read_text()
        self.assertEqual(text.count("TOTAL-FORCE"), n)
        self.assertEqual(text.count("LOOP+:"), n)
        self.assertIn("Elapsed time", text)
        self.assertIn("LSTOP=.TRUE.", (session / "STOPCAR").read_text().replace(" ", "").upper())

    def test_nonmagnetic_budget_resume_and_replay(self):
        self.configure(1)
        info = self.invoke("check")
        self.assertEqual((info["calculator_calls"], info["atoms"]), (0, 2))
        self.assertFalse(self.run_dir.exists())
        first = self.invoke("run", self.run_dir, "--max-calls", 2, want=3)
        self.assertEqual((first["reason"], first["confirmed"]), ("budget", 2))
        session, = self.sessions()
        self.check_frames(session, 2)
        final = self.invoke("run", self.run_dir, "--resume")
        self.assertEqual(final["reason"], "candidate_unverified")
        self.assertEqual((final["confirmed"], final["issued_this_invocation"]), (6, 4))
        second, = self.sessions() - {session}
        self.check_frames(second, 4)
        # The new POSCAR must be the next issued probe, not the original center.
        rows = (second / "POSCAR").read_text().splitlines()[8:10]
        np.testing.assert_allclose(np.loadtxt(rows), self.records()[2]["x"], atol=1e-12, rtol=0)
        self.assertEqual(self.invoke("run", self.run_dir, "--resume")["issued_this_invocation"], 0)
        self.assertEqual(self.sessions(), {session, second})

    def test_nonzero_spin_three_atoms_one_launch(self):
        self.configure(2)
        self.assertEqual(self.invoke("check")["atoms"], 3)
        result = self.invoke("run", self.run_dir)
        self.assertEqual(result["reason"], "candidate_unverified")
        self.assertEqual(result["stage_scf"], 12)
        self.assertEqual(self.records()[-1]["info"]["local_moments"], [1.2, -.2, 0])
        self.assertAlmostEqual(result["energy_eV"], -9.)
        self.assertAlmostEqual(result["last_curvature_eVA2"], -4.)
        session, = self.sessions()
        self.check_frames(session, 6)
        self.assertEqual((session / "INCAR").read_bytes(), (self.template / "INCAR").read_bytes())

    def test_algo_all_mixed_scf_records(self):
        trace = (" DAV:   1  -8.0\n SDA: 107  -8.1\n CGA: 108  -8.2\n"
                 " trl 109    -0.883671898754E+03   -0.20686E-07   -0.22037E-07   368"
                 "   0.839E-06  -0.308E-06\n CGA: 110  -8.3\n")
        self.assertEqual(SCF.findall(trace), ["1", "107", "108", "109", "110"])
        self.assertFalse(SCF.search(" log 2 -8.0\n trl 2 skipped\n trial 2 -8.0\n trl 3 2bad\n"))
        self.configure(2, "trl")
        result = self.invoke("run", self.run_dir)
        self.assertEqual((result["reason"], result["stage_scf"]), ("candidate_unverified", 12))
        session, = self.sessions()
        self.check_frames(session, 6)

    def test_rotating_mode_preserves_session_and_terminal_frame(self):
        self.configure(1, "rotate", "trl")
        pos = self.template/"POSCAR"
        pos.write_text(pos.read_text().replace("2 2 4", "2 2 3.6"))
        cfg = json.loads(self.config.read_text())
        cfg["controls"].update(interval=1,recovery_calls=3)
        cfg["prior"]["ridge"] = 12
        self.config.write_text(json.dumps(cfg))
        result = self.invoke("run",self.run_dir)
        self.assertEqual((result["reason"],result["recovery_calls"],result["recoveries"]),
                         ("candidate_unverified",1,1))
        session, = self.sessions()
        self.check_frames(session,result["confirmed"])
        self.assertEqual(self.records()[7]["kind"], "recovery_1")
        self.assertEqual(self.records()[-1]["kind"], "refresh")
        self.assertLess(result["last_curvature_eVA2"],-.05)
        self.assertTrue(result["interactive_session"]["complete"])

    def test_hidden_mode_one_session_and_resume_mid_pair(self):
        self.configure(1)
        cfg = json.loads(self.config.read_text())
        cfg["controls"]["extra_probe_pairs"] = 2
        cfg["probes"][0]["vector"] = [1,0,1,-1,0,-1]
        self.config.write_text(json.dumps(cfg))
        full = self.invoke("run",self.run_dir)
        self.assertEqual((full["reason"],full["confirmed"],full["extra_probe_calls"]),
                         ("candidate_unverified",8,2))
        session, = self.sessions()
        self.check_frames(session,8)
        rows = self.records()
        self.assertEqual([r["kind"] for r in rows[-3:]], ["plus_3","minus_3","refresh"])
        self.run_dir = self.root/"split"
        for budget in (5,6,7):
            parts = [] if budget == 5 else ["--resume"]
            step = self.invoke("run",self.run_dir,"--max-calls",budget,*parts,want=3)
            self.assertEqual((step["confirmed"],step["extra_probe_calls"]),(budget,budget-5))
        final = self.invoke("run",self.run_dir,"--resume")
        self.assertEqual((final["issued_this_invocation"],final["confirmed"]),(1,8))
        self.assertEqual([r["x"] for r in self.records()],[r["x"] for r in rows])
        self.assertEqual(self.invoke("run",self.run_dir,"--resume")["issued_this_invocation"],0)
        cfg["controls"]["extra_probe_pairs"] = 1
        self.config.write_text(json.dumps(cfg))
        self.invoke("run",self.run_dir,"--resume",want=2)

    def test_bad_frame_remains_pending_on_resume(self):
        for flag, valid in (("bad-position", 1), ("bad-spin", 0), ("bad-updown", 0),
                            ("bad-mag", 0), ("no-ediff", 0), ("early-ediff", 0),
                            ("short-spin", 0), ("extra", 5), ("nonzero", 5),
                            ("duplicate-trl", 0), ("skipped-trl", 0), ("extra-trl", 5)):
            with self.subTest(flag=flag):
                self.run_dir = self.root / flag
                self.configure(2, flag)
                result = self.invoke("run", self.run_dir, want=4)
                self.assertEqual(result["reason"], "needs_reconciliation")
                self.assertEqual((result["confirmed"], result["pending"]), (valid, 1))
                before = self.records()
                self.assertEqual(before[-1]["status"], "pending")
                session, = self.sessions()
                self.assertEqual(self.invoke("run", self.run_dir, "--resume", want=4)
                                 ["issued_this_invocation"], 0)
                self.assertEqual(self.sessions(), {session})
                self.assertEqual(self.records(), before)

    def test_unfixed_spin_and_optional_site_windows(self):
        self.configure(2)
        path = self.template / "INCAR"
        path.write_text(path.read_text().replace("NUPDOWN=1\n", ""))
        cfg = json.loads(self.config.read_text())
        for label, bounds, code in (("ok", [-.3, -.1], 3), ("flipped", [.1, .3], 4)):
            cfg["backend"]["moment_ranges"] = {"2": bounds}
            self.config.write_text(json.dumps(cfg))
            result = self.invoke("run", self.root / label, "--max-calls", 1, want=code)
            self.assertEqual(result["confirmed"], int(code == 3))
            if code == 4:
                self.assertIn("local moment", result["detail"])

    def test_invalid_spin_decks_rejected_before_launch(self):
        self.configure(2)
        path = self.template / "INCAR"
        deck = path.read_text()
        for text in (deck.replace("1 2*0", "1 3*0"), deck + "LSORBIT=.TRUE.\n",
                     deck + "LNONCOLLINEAR=T\n", deck.replace("ISPIN=2", "ISPIN=1")):
            path.write_text(text)
            self.invoke("check", want=2)
        self.assertFalse(self.run_dir.exists())

    def test_nsw_reached_without_extra_point(self):
        self.configure(1)
        path = self.template / "INCAR"
        path.write_text(path.read_text().replace("NSW=20", "NSW=2"))
        result = self.invoke("run", self.run_dir, "--max-calls", 2, want=3)
        self.assertEqual(result["confirmed"], 2)
        folder, = self.sessions()
        self.assertFalse((folder/"STOPCAR").exists())
        self.assertTrue(json.loads((folder/"session.json").read_text())["complete"])

    def test_unplanned_stop_preserves_scientific_reason(self):
        self.configure(1, "minimum")
        result = self.invoke("run", self.run_dir, want=5)
        self.assertEqual((result["reason"], result["confirmed"]), ("needs_reassessment", 5))
        self.assertFalse(result["interactive_session"]["complete"])
        folder, = self.sessions()
        self.assertEqual((folder / "OUTCAR").read_text().count("TOTAL-FORCE"), 5)

    def test_check_rejects_noninteractive_input_without_launch(self):
        self.configure(1)
        path = self.template / "INCAR"
        path.write_text(path.read_text().replace(".TRUE.", ".FALSE."))
        self.invoke("check", want=2)
        self.assertFalse(self.run_dir.exists())
