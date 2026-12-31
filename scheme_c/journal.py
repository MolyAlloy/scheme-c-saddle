"""Single-writer, ordered calculator receipts. Rebuild the optimizer from the prefix."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def save(path, obj):
    data = json.dumps(obj, default=_plain, allow_nan=False, ensure_ascii=False, indent=2)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as fp:
        fp.write(data + "\n")
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp, path)


def fingerprint(settings, *arrays):
    h = hashlib.sha256(json.dumps(settings, sort_keys=True, allow_nan=False).encode())
    for a in arrays:
        b = np.asarray(a, dtype="<f8")
        h.update(str(b.shape).encode())
        h.update(b.tobytes())
    return h.hexdigest()


class StopRun(Exception):
    def __init__(self, reason, detail=""):
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


def validate(x, energy, forces):
    e, f = np.asarray(energy, float), np.asarray(forces, float)
    if isinstance(energy, (bool, np.bool_)) or e.ndim or f.shape != x.shape or not np.isfinite(e) or not np.isfinite(f).all():
        raise ValueError("expected finite scalar eV and raw (N,3) forces in eV/Angstrom")
    return float(e), f.copy()


def _confirm(record, energy, forces, info):
    e, f = validate(np.asarray(record["x"]), energy, forces)
    # Detach mutable calculator data and check serializability before confirmation.
    meta = json.loads(json.dumps(dict(info), default=_plain, allow_nan=False))
    for key in ("scf_converged", "electronic_ok"):
        if key in meta and type(meta[key]) is not bool:
            raise ValueError(key + " must be a boolean")
    if "scf" in meta and (type(meta["scf"]) is not int or meta["scf"] < 0):
        raise ValueError("scf must be a nonnegative integer")
    if "elapsed_s" in meta and (type(meta["elapsed_s"]) not in (int, float) or meta["elapsed_s"] < 0):
        raise ValueError("elapsed_s must be a nonnegative number")
    record.update(energy=e, forces=f.tolist(), info=meta, status="confirmed")


def confirm_pending(directory, request_id, energy, forces, info):
    """Import an externally verified receipt for the last *unresolved* request."""
    path = Path(directory) / "points.json"
    data = json.loads(path.read_text(encoding="utf8"))
    last = data["records"][-1]
    if last["status"] != "pending" or last["id"] != request_id:
        raise ValueError("no matching pending request")
    _confirm(last, energy, forces, info)
    save(path, data)


class Journal:
    def __init__(self, directory, signature, limit, evaluate):
        self.directory = Path(directory) if directory is not None else None
        self.limit = limit
        self.evaluate = evaluate
        self.cursor = 0
        self.data = dict(signature=signature, records=[])
        if self.directory:
            self.directory.mkdir(parents=True, exist_ok=True)
            self.path = self.directory / "points.json"
            if self.path.exists():
                self.data = json.loads(self.path.read_text(encoding="utf8"))
                if self.data["signature"] != signature:
                    raise ValueError("different seed, settings, calculator identity or controls")
        self.records = self.data["records"]
        if len(self.records) > limit:
            raise ValueError("budget below existing charges")

    def _save(self):
        if self.directory:
            save(self.path, self.data)

    def request(self, kind, x, *, final=False):
        i = self.cursor
        if i < len(self.records):
            rec = self.records[i]
            if rec["kind"] != kind or not np.allclose(rec["x"], x, atol=1e-11, rtol=0):
                raise ValueError("checkpoint diverged at request " + str(i+1))
            if rec["status"] != "confirmed":
                raise StopRun("needs_reconciliation", rec["id"])
        else:
            if i >= self.limit:
                raise StopRun("budget")
            for old in self.records:
                # A shrunken trial may have landed exactly on the diagnostic
                # displacement. Don't issue it twice or count it as new evidence.
                if kind.startswith("recovery_") or old["kind"].startswith("recovery_"):
                    duplicate = np.allclose(old["x"], x, atol=1e-11, rtol=0)
                else:
                    duplicate = kind == old["kind"] == "trial" and np.array_equal(old["x"], x)
                if duplicate:
                    raise StopRun("repeated_point", "same coordinates already evaluated")
            key = fingerprint([self.data["signature"], i, kind], x)
            rec = dict(id=key, kind=kind, x=x.tolist(), status="pending")
            self.records.append(rec)
            self._save()  # An interruption from here on requires a receipt check.
            try:
                # Only a fresh request may start/advance an interactive session.
                frame = getattr(self.evaluate, "scheme_c_frame", None)
                if frame is None:
                    e, f = self.evaluate(x.copy())
                else:
                    e, f = frame(x.copy(), final=final or i+1 == self.limit, request_id=key)
                owner = getattr(self.evaluate, "__self__", self.evaluate)
                info = getattr(owner, "last_info", {})
                _confirm(rec, e, f, info)
            except Exception as exc:
                raise StopRun("needs_reconciliation", f"{key} {type(exc).__name__}: {exc}") from exc
            self._save()  # Persist raw data before any model update.
        self.cursor += 1
        e, f = validate(x, rec["energy"], rec["forces"])
        return validate(x, e, f) + (rec["info"],)
