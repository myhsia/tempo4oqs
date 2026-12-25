#!/usr/bin/env python3
"""Verify the frozen tempo driver through its normal command line.

    python3 tools/verify_binary.py tempo <executable>

Writes a temporary YAML with a fixed smoke configuration (independent of the
tracked configs), runs the binary as a user would, reads corrmat_tempo.npz and
checks C(0)=I and C_00 at t=0.5 against the measured source-run value.  The
archive reader uses only the standard library.
"""
import argparse
import ast
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zipfile

CONFIG = {
    "linear": True, "quadratic": False,
    "Delta": 0.5, "epsilon": 1.0, "beta": 0.6, "lambd": 0.4, "wC": 4.0,
    "Tempo_dt": 0.1, "Tempo_eps": 1e-6, "Tempo_chi_max": 16,
    "Tempo_memory": None, "Tempo_nomega": 256, "Tempo_ntau": 16,
    "Tempo_wmax_factor": 50.0, "Tempo_sweeps": 2,
    "xlims_calc": [[0, 0.5], 4],
}

# Measured locally with Python 3.14 / numpy 2.5 / scipy 1.18 on macOS arm64;
# tolerance 2e-3 relative covers platform BLAS/LAPACK rounding in the SVD.
TEMPO_C00 = 0.94158937

_CODES = {("<f8", 8): "d", (">f8", 8): "d", ("<f4", 4): "f", (">f4", 4): "f",
          ("<c16", 16): "dd", (">c16", 16): "dd",
          ("<c8", 8): "ff", (">c8", 8): "ff"}


def read_npy(buffer):
    if buffer[:6] != b"\x93NUMPY":
        raise ValueError("not a .npy buffer")
    if buffer[6] == 1:
        header_len = struct.unpack("<H", buffer[8:10])[0]
        start = 10
    else:
        header_len = struct.unpack("<I", buffer[8:12])[0]
        start = 12
    header = ast.literal_eval(buffer[start:start + header_len].decode("latin1"))
    descr = header["descr"]
    shape = tuple(header["shape"])
    raw = buffer[start + header_len:]
    code = _CODES[(descr, int(descr[2:]))]
    order = ">" if descr.startswith(">") else "<"
    count = len(raw) // struct.calcsize(code)
    values = list(struct.unpack(order + code * count, raw))
    if len(code) == 2:
        values = [complex(values[2 * i], values[2 * i + 1]) for i in range(count)]
    return shape, values


def load_npz(path):
    arrays = {}
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            if not member.endswith(".npy"):
                continue
            try:
                arrays[member[:-4]] = read_npy(archive.read(member))
            except (ValueError, KeyError):
                continue
    return arrays


def element(array, *index):
    shape, values = array
    offset = 0
    for size, i in zip(shape, index):
        offset = offset * size + i
    return values[offset]


def identity_defect(C):
    return max(abs(element(C, 0, i, j) - (1.0 if i == j else 0.0))
               for i in range(4) for j in range(4))


def report(name, ok, detail):
    print(f"verify: {name} {'ok' if ok else 'FAIL'} ({detail})")
    return ok


def verify_tempo(binary, config, tmp):
    data = os.path.join(tmp, "data")
    done = subprocess.run([binary, "-prefix", config, "-outdir", data],
                          cwd = tmp, capture_output = True, text = True,
                          timeout = 1800)
    if done.returncode != 0:
        sys.stderr.write(done.stdout[-2000:] + done.stderr[-2000:])
        raise SystemExit(f"error: tempo exited {done.returncode}")
    arrays = load_npz(os.path.join(data, "corrmat_tempo.npz"))
    t, C = arrays["t_qhm"], arrays["qhm"]
    last = t[0][0] - 1
    c00 = element(C, last, 0, 0)
    ok = report("tempo C(0)", identity_defect(C) <= 1e-8,
                f"|C(0)-I|max {identity_defect(C):.2e}")
    dev = abs(c00.real - TEMPO_C00) / abs(TEMPO_C00)
    ok &= report("tempo C00", dev <= 2e-3,
                 f"Re C00 {c00.real:.12f} ({dev:.2e})")
    # Exercise the self-spawned parallel path of the frozen executable too;
    # joblib/loky cannot launch a PyInstaller binary as a worker.
    data2 = os.path.join(tmp, "data_nproc2")
    done = subprocess.run([binary, "-prefix", config, "-outdir", data2,
                           "-nproc", "2"], cwd = tmp, capture_output = True,
                          text = True, timeout = 1800)
    if done.returncode != 0:
        sys.stderr.write(done.stdout[-2000:] + done.stderr[-2000:])
        raise SystemExit(f"error: tempo -nproc 2 exited {done.returncode}")
    arrays2 = load_npz(os.path.join(data2, "corrmat_tempo.npz"))
    C2 = arrays2["qhm"]
    c00_2 = element(C2, last, 0, 0)
    dev2 = abs(c00_2.real - c00.real)
    ok &= report("tempo nproc2", identity_defect(C2) <= 1e-8 and dev2 <= 1e-10,
                 f"Re C00 {c00_2.real:.12f} diff={dev2:.2e}")
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("driver", choices = ["tempo"])
    parser.add_argument("binary")
    parser.add_argument("--keep", action = "store_true")
    args = parser.parse_args()
    binary = os.path.abspath(args.binary)
    if not os.access(binary, os.X_OK):
        raise SystemExit(f"error: {binary} is not executable")
    tmp = tempfile.mkdtemp(prefix = "oqs-verify-tempo-")
    started = time.time()
    try:
        config = os.path.join(tmp, "config", "smoke.yaml")
        os.makedirs(os.path.dirname(config), exist_ok = True)
        with open(config, "w") as f:
            json.dump(CONFIG, f, indent = 2)
        print(f"verify: {os.path.basename(binary)} (tempo)")
        ok = verify_tempo(binary, config, tmp)
        print(f"verify: tempo {'passed' if ok else 'FAILED'} "
              f"in {time.time() - started:.1f} s")
        return 0 if ok else 1
    finally:
        if args.keep:
            print(f"verify: kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors = True)


if __name__ == "__main__":
    raise SystemExit(main())
