"""One persistent ASE calculator object across all calls. No shell or DFT required."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
if __package__ in (None,"") and (Path(__file__).resolve().parents[1]/"scheme_c").is_dir():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scheme_c.backends import ASEEvaluator
from scheme_c.workflow import search
from scheme_c.cli import case


class DoubleWell(Calculator):
    implemented_properties = ["energy","free_energy","forces"]

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms,properties,system_changes)
        x,y,z = (self.atoms.positions[0]-self.atoms.positions[1])/np.sqrt(2.)
        t = z-1.1*x*x
        e = -1.5*x*x + x**4 + 2*y*y + 3*t*t
        g = np.array([-3*x+4*x**3-13.2*x*t, 4*y, 6*t])
        self.results = dict(energy=e,free_energy=e,forces=np.stack([-g,g])/np.sqrt(2.))


if __name__=="__main__":
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        atoms,probes,prior,_,controls,_,_=case(Path(__file__).with_name("demo.json"),d)
        calc=ASEEvaluator(atoms,DoubleWell(),identity="demo-ase-v1")
        result=search(atoms,probes,prior,calc,d,controls=controls)
        print(result["reason"],result["search_calls"],result["max_force_eVA"])
