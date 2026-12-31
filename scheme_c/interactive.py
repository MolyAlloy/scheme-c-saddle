"""A fixed-cell VASP stdin session. One process per search invocation, no scheduler."""
from contextlib import contextmanager
from decimal import Decimal
from hashlib import sha256
import re
import subprocess
import time

import numpy as np

from .journal import fingerprint, save
from .vasp import _VaspTemplate, _float, _read_frame


PROMPT = "POSITIONS: reading from stdin"
ACK = "POSITIONS: read from stdin"
SUMMARY = re.compile(r"(?m)^[ \t]*(\d+)\s+F=\s*(\S+)\s+E0=[^\n]*\n")
# ALGO=All also writes " trl 109  -0.88E+03 ..." without a colon.
# Accept that label only before a numbered, numeric-energy record.
SCF = re.compile(r"(?m)^[ \t]*(?:[A-Za-z][A-Za-z0-9-]*:|"
                 r"trl(?=[ \t]+\d+[ \t]+[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
                 r"(?:[EeDd][+-]?\d+)?(?=\s|$)))[ \t]+(\d+)[ \t]+")
FIRST = re.compile(r"Iteration\s+(\d+)\s*\(\s*1\s*\)")
END = re.compile(r"energy\(sigma->0\)\s*=\s*([-+.\dEeDd]+)[ \t]*\r?\n")


def _settings(tags, n, ranges):
    """Validate the interactive control deck without imposing an electronic state."""
    def enabled(key):
        return tags.get(key, "").strip(".").startswith("T")

    if (not enabled("INTERACTIVE") or int(tags.get("IBRION", 0)) not in (-1, 11)
            or int(tags.get("NSW", 0)) < 1 or _float(tags.get("EDIFFG", "1")) != 0
            or int(tags.get("ISIF", 2)) not in (0, 1, 2)
            or _float(tags.get("POTIM", "1")) != 0):
        raise ValueError("require INTERACTIVE=T, IBRION=-1 or 11, NSW>0, EDIFFG=POTIM=0 and fixed cell")
    spin = int(tags.get("ISPIN", 1))
    if spin not in (1, 2) or enabled("LNONCOLLINEAR") or enabled("LSORBIT"):
        raise ValueError("interactive backend supports ISPIN=1 or collinear ISPIN=2 only")
    if spin == 1 and ("NUPDOWN" in tags or ranges):
        raise ValueError("NUPDOWN or local moment checks require ISPIN=2")
    if "MAGMOM" in tags:
        size = 0
        for word in tags["MAGMOM"].split():
            repeat, sep, value = word.rpartition("*")
            count = int(repeat) if sep else 1
            if count < 1:
                raise ValueError("invalid MAGMOM multiplicity")
            _float(value)
            size += count
        if size != n:
            raise ValueError(f"MAGMOM supplies {size} values for {n} atoms")
    if not isinstance(ranges, dict):
        raise ValueError("moment_ranges must map one-based atom IDs to [low, high]")
    for key, bounds in ranges.items():
        if (not isinstance(key, str) or not key.isdecimal() or not 1 <= int(key) <= n
                or not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or not np.isfinite(bounds).all() or bounds[0] > bounds[1]):
            raise ValueError(f"invalid moment_ranges entry for atom {key}")
    expected = dict(NSW=int(tags["NSW"]), ISPIN=spin, NIONS=n, EDIFFG=0, POTIM=0)
    for key in ("NUPDOWN", "NELECT", "ISIF", "IWAVPR"):
        if key in tags:
            expected[key] = _float(tags[key])
    return expected


def _effective(header, expected):
    for key, value in {**expected, "IBRION": (-1, 11)}.items():
        values = re.findall(r"\b"+key+r"\s*=\s*([^\s;]+)", header)
        if not values or _float(values[-1]) not in (value if isinstance(value, tuple) else (value,)):
            raise ValueError(f"OUTCAR effective {key} missing or inconsistent with template")


def _local_moments(frame, n):
    if "magnetization (x)" not in frame:
        return []
    table = frame.rsplit("magnetization (x)", 1)[1].split("POSITION", 1)[0]
    title = re.search(r"(?m)^\s*# of ion\s+([^\n]*\btot)\s*$", table)
    if not title:
        raise ValueError("missing local spin column labels")
    width = 1 + len(title[1].split())
    rows = [line.split() for line in table[title.end():].splitlines()
            if re.match(r"^\s*\d+\s", line)][:n]
    if any(len(row) != width for row in rows) or [int(row[0]) for row in rows] != list(range(1, n+1)):
        raise ValueError("incomplete or misordered local spin table")
    return [_float(row[-1]) for row in rows]


def read_frame(header, frame, trace, atoms, index, expected, moment_ranges):
    """Check one complete ionic result and its OSZICAR slice, before LOOP+."""
    _effective(header, expected)
    energy, forces, info = _read_frame(header+frame, atoms, index)
    sums = list(SUMMARY.finditer(trace))
    if len(sums) != 1 or int(sums[0][1]) != index or SCF.search(trace, sums[0].end()):
        raise ValueError("OSZICAR frame mismatch")
    if list(map(int, SCF.findall(trace[:sums[0].start()]))) != list(range(1, info["scf"]+1)):
        raise ValueError("OSZICAR SCF sequence disagrees with OUTCAR")
    # OSZICAR rounds F to fewer digits than the final free energy in OUTCAR.
    token = sums[0][2].upper().replace("D", "E")
    printed = _float(token)
    if abs(printed-energy) > .51*10.**Decimal(token).as_tuple().exponent + 1e-8:
        raise ValueError("OSZICAR energy disagrees with ionic TOTEN")
    spin = expected["ISPIN"]
    if spin == 2:
        mag = re.search(r"\bmag=\s*(\S+)", sums[0][0])
        if not mag:
            raise ValueError("missing OSZICAR magnetization")
        total = _float(mag[1])
        target = expected.get("NUPDOWN")
        if target is not None and target != -1 and abs(total-target) > 1e-3:
            raise ValueError("magnetization inconsistent with fixed NUPDOWN")
        local = _local_moments(frame, len(atoms))
        for key, (lo, hi) in moment_ranges.items():
            if not local or not lo <= local[int(key)-1] <= hi:
                raise ValueError(f"local moment missing or outside range on atom {key}")
        info.update(magnetization=total, local_moments=local)
    info.update(frame=index, ispin=spin, nupdown=expected.get("NUPDOWN"),
                frame_sha256=sha256(frame.encode("latin-1")).hexdigest())
    return energy, forces, info


def _read(path, start=0):
    try:
        with path.open("rb") as stream:
            stream.seek(start)
            return stream.read().decode("latin-1")
    except FileNotFoundError:
        return ""


class VaspInteractive(_VaspTemplate):
    """Reuse VASP between fresh force requests. Never send a dummy final geometry."""

    def __init__(self, template, command, directory, *, timeout=3600, extra_files=(), moment_ranges=None):
        super().__init__(template, command, directory, timeout=timeout, extra_files=extra_files,
                         interactive=True)
        self.moment_ranges = {} if moment_ranges is None else moment_ranges
        self.expected = _settings(self.tags, len(self._atoms), self.moment_ranges)
        self.interactive_settings = dict(**self.expected, MAGMOM=self.tags.get("MAGMOM"),
                                         moment_ranges=self.moment_ranges)
        self.identity = "vasp-interactive:" + fingerprint(
            ["vasp-interactive-v1", self.command, self._hashes, self.moment_ranges])
        self.proc = None
        self.count = 0

    @contextmanager
    def scheme_c_session(self, remaining):
        if self.proc is not None:
            raise RuntimeError("interactive session already active")
        if remaining > self.expected["NSW"]:
            raise ValueError("new call budget exceeds template NSW; use a smaller --max-calls")
        self.count = 0
        self.last_session = None
        try:
            yield
        finally:
            # On an unplanned scientific stop the solver can be waiting for
            # coordinates before NSW. EOF here may repeat the previous geometry.
            self._abort()

    def _dispatch(self, atoms):
        if self.count == 1:
            work = self._stage(atoms, "session-")
            self.offset = 0
            self.trace_offset = 0
            self.requests = []
            self.header = ""
            self.stopped = False
            with (work/"vasp.log").open("xb") as out, (work/"mpi.err").open("xb") as err:
                self.proc = subprocess.Popen(self.command, cwd=work, stdin=subprocess.PIPE,
                                             stdout=out, stderr=err)
        else:
            if self.proc is None or self.proc.poll() is not None:
                raise RuntimeError("lost interactive process")
            frac = atoms.get_scaled_positions(wrap=False)
            if not np.isfinite(frac).all():
                raise ValueError("invalid fractional coordinates")
            data = ("".join(" ".join(f"{v:.16f}" for v in row)+"\n" for row in frac)+"\n").encode("ascii")
            if self.proc.stdin.write(data) != len(data):
                raise OSError("short stdin write")
            self.proc.stdin.flush()

    def _wait(self, atoms, final, start):
        work, i = self.last_directory, self.count
        while time.monotonic()-start < (self.timeout or 3600):
            code = self.proc.poll()
            log = _read(work/"vasp.log")
            ack, prompts = log.count(ACK), log.count(PROMPT)
            if ack >= i or prompts > i or "LATTICE: reading" in log:
                raise ValueError("unexpected stdin sequence or lattice request")
            if code is not None and (code != 0 or not final):
                raise RuntimeError(f"unexpected interactive exit {code}")
            trace = _read(work/"OSZICAR", self.trace_offset)
            # Write LSTOP only once the *current* SCF has started, never one step early.
            if (final and i < self.expected["NSW"] and not self.stopped and code is None
                    and ack == i-1 and SCF.search(trace)):
                with (work/"STOPCAR").open("x", encoding="ascii") as fp:
                    fp.write("LSTOP = .TRUE.\n")
                self.stopped = True
            if prompts == i or code is not None:
                sums = list(SUMMARY.finditer(log))
                raw = _read(work/"OUTCAR", self.offset)
                first = FIRST.search(raw)
                force = raw.find("TOTAL-FORCE")
                end = END.search(raw, force) if force >= 0 else None
                done = SUMMARY.search(trace)
                if len(sums) > i or raw.count("TOTAL-FORCE") > 1:
                    raise ValueError("unexpected extra ionic result")
                if (ack == i-1 and [int(m[1]) for m in sums] == list(range(1, i+1))
                        and first and end and done):
                    if i == 1:
                        self.header = raw[:first.start()]
                    frame = raw[first.start():end.end()]
                    if FIRST.search(raw, end.end()):
                        raise ValueError("unsolicited SCF sequence")
                    result = read_frame(self.header, frame, trace, atoms, i, self.expected,
                                        self.moment_ranges)
                    self.last_frame = frame
                    self.offset += end.end()
                    self.trace_offset += done.end()
                    return result
                if code is not None:
                    raise ValueError("incomplete last frame or handshake")
            time.sleep(.05 if self.timeout and self.timeout <= 10 else .25)
        raise TimeoutError(f"no complete result and handshake for frame {i}")

    def _finish(self):
        work, i = self.last_directory, self.count
        proc = self.proc
        proc.stdin.close()
        code = proc.wait(timeout=min(60, self.timeout or 60))
        raw, log, trace = (_read(work/name) for name in ("OUTCAR", "vasp.log", "OSZICAR"))
        timing = re.findall(r"Elapsed time\s*\(sec\)\s*:\s*(\S+)", raw)
        # Some builds acknowledge EOF. Count actual force and SCF records, not ACKs.
        if (code or len(timing) != 1 or _float(timing[0]) < 0
                or raw.count("LOOP+:") != i or raw.count("TOTAL-FORCE") != i
                or list(map(int, FIRST.findall(raw))) != list(range(1, i+1))
                or raw[self.offset-len(self.last_frame):self.offset] != self.last_frame
                or len(SUMMARY.findall(trace)) != i or SCF.search(trace, self.trace_offset)
                or len(SUMMARY.findall(log)) != i or log.count(ACK) not in (i-1, i)
                or log.count(PROMPT) not in (i-1, i)):
            raise RuntimeError(f"invalid session accounting or changed final frame (exit {code})")
        self.last_session = dict(complete=True, exit_code=code, directory=str(work), frames=i,
                                 elapsed_s=_float(timing[0]), lstop=self.stopped)
        save(work/"session.json", dict(**self.last_session, identity=self.identity, requests=self.requests))
        self.proc = None

    def _abort(self):
        proc = self.proc
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        self.last_session = dict(complete=False, exit_code=proc.returncode, directory=str(self.last_directory))
        self.proc = None
        save(self.last_directory/"session.json", dict(**self.last_session,
                                                      requests=self.requests, identity=self.identity))

    def scheme_c_frame(self, positions, *, final, request_id):
        self.last_info = {}
        atoms = self._requested(positions)
        start = time.monotonic()
        self.count += 1
        final = final or self.count == self.expected["NSW"]
        try:
            self._dispatch(atoms)
            self.requests.append(request_id)
            e, f, info = self._wait(atoms, final, start)
            if final:
                self._finish()
            self.last_info = dict(info, directory=str(self.last_directory), identity=self.identity,
                                  elapsed_s=time.monotonic()-start)
            return e, f
        except Exception as exc:
            self._abort()
            raise RuntimeError(f"interactive VASP frame {self.count} in {self.last_directory}: {exc}") from exc

    def __call__(self, positions):
        return self.scheme_c_frame(positions, final=False, request_id=None)
