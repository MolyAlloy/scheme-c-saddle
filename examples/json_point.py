"""Self-contained external-solver protocol example. Synthetic potential, no DFT."""
import json
from math import sqrt
from pathlib import Path
from time import perf_counter

tic = perf_counter()
request = json.loads(Path("request.json").read_text(encoding="utf8"))
x0, x1 = request["x"]
a, b, c = [(i-j)/sqrt(2) for i,j in zip(x0,x1)]
t = c - 1.1*a*a
energy = -1.5*a*a + a**4 + 2*b*b + 3*t*t
grad = [-3*a + 4*a**3 - 13.2*a*t, 4*b, 6*t]
forces = [[s*v/sqrt(2) for v in grad] for s in (-1,1)]
result = dict(id=request["id"], energy_eV=energy, forces_eVA=forces,
              info=dict(source="analytic example", scf_converged=True, electronic_ok=True,
                        elapsed_s=perf_counter()-tic))
Path("result.json").write_text(json.dumps(result,allow_nan=False),encoding="utf8")
