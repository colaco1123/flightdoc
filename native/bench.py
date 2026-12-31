"""Time the blackbox decoder with and without the C++ frame loop.

    python native/bench.py [--repeat N]

Decodes every log in tests/data/blackbox with bbdecode.decode_bytes(), once
with FLIGHTDOC_PURE_PYTHON=1 and once with the native extension, and prints
the best of N wall-clock runs for each (decompression is not timed). It
also checks that both backends produced the same main-frame arrays.

The second table times flightdoc.formats.load() on the same files: the whole
loader as the CLI uses it, including gunzip and building the Flight objects.
"""

import argparse
import glob
import gzip
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from flightdoc import formats  # noqa: E402
from flightdoc.formats import bbdecode as bb  # noqa: E402


def best_of(fn, arg, repeat, pure):
    if pure:
        os.environ["FLIGHTDOC_PURE_PYTHON"] = "1"
    else:
        os.environ.pop("FLIGHTDOC_PURE_PYTHON", None)
    best, out = float("inf"), None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn(arg)
        best = min(best, time.perf_counter() - t0)
    return best, out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()
    if not bb.NATIVE_AVAILABLE:
        sys.exit("flightdoc.formats._bbcore is not built; run: python setup.py build_ext --inplace")

    print(f"Python {platform.python_version()}, {platform.machine()}, best of {args.repeat}\n")
    print("| log | MB | main frames | Python s | C++ s | speedup |")
    print("|---|---:|---:|---:|---:|---:|")
    tot_py = tot_nat = 0.0
    paths = sorted(glob.glob(os.path.join(ROOT, "tests", "data", "blackbox", "*.gz")))
    for path in paths:
        raw = gzip.open(path).read()
        t_py, ref = best_of(bb.decode_bytes, raw, args.repeat, pure=True)
        t_nat, nat = best_of(bb.decode_bytes, raw, args.repeat, pure=False)
        assert len(ref) == len(nat) and all(np.array_equal(a.main, b.main) for a, b in zip(ref, nat))
        tot_py += t_py
        tot_nat += t_nat
        rows = sum(len(s.main) for s in ref)
        name = os.path.basename(path)[:-3]
        print(f"| {name} | {len(raw) / 1e6:.2f} | {rows} | {t_py:.3f} | {t_nat:.4f} | {t_py / t_nat:.0f}x |")
    print(f"| all | | | {tot_py:.3f} | {tot_nat:.4f} | {tot_py / tot_nat:.0f}x |")

    print("\nflightdoc.formats.load() (gunzip, decode, build flights):\n")
    print("| log | Python s | C++ s | speedup |")
    print("|---|---:|---:|---:|")
    for path in paths:
        t_py, _ = best_of(formats.load, path, args.repeat, pure=True)
        t_nat, _ = best_of(formats.load, path, args.repeat, pure=False)
        name = os.path.basename(path)[:-3]
        print(f"| {name} | {t_py:.3f} | {t_nat:.3f} | {t_py / t_nat:.1f}x |")


if __name__ == "__main__":
    main()
