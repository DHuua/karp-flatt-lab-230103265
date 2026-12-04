#!/usr/bin/env python3
"""Task 1 - calibration + GIL (threads) vs process isolation.

Kernel per item i: 127-bit modular exponentiation, then the gap to the next prime
(trial division). Items are split into 64 equal chunks; the result (sum mod 2^64) does not
depend on the number of workers or on threads vs processes, so all hashes must match.
Sweeps use N/divisor items (default 4, as the task allows for machines with < 8 cores).
"""
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import common

CHUNKS = 64
MOD = (1 << 127) - 1
MASK64 = (1 << 64) - 1


def is_prime(n):
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def kernel_chunk(a):
    lo, hi, seed = a
    total = 0
    for i in range(lo, hi):
        base = ((seed ^ (i * 0x9E3779B97F4A7C15)) % MOD) | 2
        r = pow(base, (base >> 5) | 1, MOD)
        n = r % 1_000_000 + 1000
        m = n + 1
        while not is_prime(m):
            m += 1
        total = (total + r + (m - n) * i) & MASK64
    return total, common.snap()


def run_once(kind, p, n):
    seed = int(common.host_seed_hex(), 16)
    jobs = [(n * c // CHUNKS, n * (c + 1) // CHUNKS, seed) for c in range(CHUNKS)]
    Ex = ThreadPoolExecutor if kind == "thread" else ProcessPoolExecutor
    s0, t0 = common.snap(), common.now_ns()
    with Ex(max_workers=p) as ex:
        out = list(ex.map(kernel_chunk, jobs))
    t1, s1 = common.now_ns(), common.snap()
    total = sum(o[0] for o in out) & MASK64
    digest = hashlib.sha256(f"{n}:{total}".encode()).hexdigest()
    return common.run_result(t0, t1, s0, s1, common.latest_per_pid([o[1] for o in out]), digest,
                             n_items=n, executor=kind)


def main():
    args = common.parse_args("task1", lambda ap: ap.add_argument("--divisor", type=int, default=4))
    target, tol = (3.0, 0.6) if args.quick else (810.0, 90 / 810)     # window 720..900 s
    n = common.get_n(args, "task1", lambda: common.calibrate(
        args, "task1", lambda n: run_once("process", 1, n), 20000, target, tol))
    n_sweep = max(CHUNKS, n // args.divisor)
    print(f"[task1] N = {n}; sweeps use N/{args.divisor} = {n_sweep} items")
    configs = [{"mode": "baseline", "p": 1, "trial": t} for t in range(3)] + \
              [{"mode": m, "p": p, "trial": t} for m in ("thread", "process")
               for p in (2, 4, 8) for t in range(3)]
    t_start = time.time()
    common.run_configs("task1", args, configs,
                       lambda c: run_once("process" if c["mode"] == "baseline" else c["mode"], c["p"], n_sweep),
                       extra={"N_calibrated": n, "divisor": args.divisor})
    common.git_commit(args, "task1", f"Task 1: GIL vs process logs (N={n}, sweep {n_sweep}, "
                                     f"{(time.time() - t_start) / 60:.0f} min)")


if __name__ == "__main__":
    main()