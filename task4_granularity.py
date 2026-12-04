#!/usr/bin/env python3
"""Task 4 - skewed Mandelbrot workload and chunksize sensitivity.

Task i = escape-time iteration count (max 5000) of one point of a row-major grid over the
asymmetric region x in [-2, 0.5], y in [0, 1.1]. Early rows lie mostly inside the set (very
expensive), late rows escape at once (cheap): heavy-tailed, strongly skewed costs.
p=1 baseline: 4 runs. Then p in {4, 8} x chunking {static M//p, medium M//(8p), fine 1}: 6 runs.
"""
import hashlib
import multiprocessing as mp
import time

import common

W, MAXIT = 1000, 5000
_G = {}


def _init(m):
    _G["dx"] = 2.5 / W
    _G["dy"] = 1.1 / max(1, m // W)


def escape(i):
    c = complex(-2.0 + _G["dx"] * (i % W), _G["dy"] * (i // W))
    z, n = 0j, 0
    while n < MAXIT:
        z = z * z + c
        if z.real * z.real + z.imag * z.imag > 4.0:
            break
        n += 1
    return n


def chunk_for(regime, p, m):
    return {"static": m // p, "medium": max(1, m // (8 * p)), "fine": 1}[regime]


def run_once(p, m, regime):
    chunk = m if p == 1 else chunk_for(regime, p, m)
    s0, t0 = common.snap(), common.now_ns()
    with mp.get_context().Pool(p, initializer=_init, initargs=(m,)) as pool:
        res = pool.map(escape, range(m), chunksize=chunk)
        total = sum(res)
        check = sum(i * n for i, n in enumerate(res)) & ((1 << 64) - 1)
        t1, s1 = common.now_ns(), common.snap()
        workers = common.collect_snaps(pool, p)
    digest = hashlib.sha256(f"{m}:{total}:{check}".encode()).hexdigest()
    return common.run_result(t0, t1, s0, s1, workers, digest, M=m, chunksize=chunk,
                             total_iterations=total)


def main():
    args = common.parse_args("task4")
    target, tol = (3.0, 0.6) if args.quick else (240.0, 0.10)
    m = common.get_n(args, "task4", lambda: common.calibrate(
        args, "task4", lambda n: run_once(1, n, "static"), 20000, target, tol, quantum=64))
    print(f"[task4] M = {m}")
    configs = [{"mode": "baseline", "p": 1, "trial": t} for t in range(4)] + \
              [{"mode": r, "p": p, "trial": 0} for p in (4, 8) for r in ("static", "medium", "fine")]
    t_start = time.time()
    common.run_configs("task4", args, configs, lambda c: run_once(c["p"], m, c["mode"]))
    common.git_commit(args, "task4", f"Task 4: granularity logs (M={m}, {(time.time() - t_start) / 60:.0f} min)")


if __name__ == "__main__":
    main()