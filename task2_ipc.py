#!/usr/bin/env python3
"""Task 2 - 500-step 1D stencil with Pool.map ghost-cell exchange (pickle/pipe overhead).

Periodic 1D grid (bytes), rule new[i] = (a[i-1] + 2*a[i] + a[i+1]) >> 2. The domain is split into
p contiguous slices; every step the parent sends each worker its slice plus one ghost cell on each
side and gets the new slice back through Pool.map (so all data is pickled and copied every step).
"""
import hashlib
import multiprocessing as mp
import random
import time

import common

STEPS = 500


def make_grid(length):
    return random.Random(12345).getrandbits(8 * length).to_bytes(length, "little")


def stencil(buf):
    """buf = ghost + slice + ghost  ->  new slice."""
    return bytes([(a + 2 * b + c) >> 2 for a, b, c in zip(buf, buf[1:], buf[2:])])


def run_once(p, length, steps=STEPS):
    grid = make_grid(length)
    bounds = [(length * w // p, length * (w + 1) // p) for w in range(p)]
    s0, t0 = common.snap(), common.now_ns()
    with mp.get_context().Pool(p) as pool:
        for _ in range(steps):
            tasks = []
            for lo, hi in bounds:
                left, right = (lo - 1) % length, hi % length          # periodic ghost cells
                tasks.append(grid[left:left + 1] + grid[lo:hi] + grid[right:right + 1])
            grid = b"".join(pool.map(stencil, tasks, chunksize=1))
        t1, s1 = common.now_ns(), common.snap()
        workers = common.collect_snaps(pool, p)
    return common.run_result(t0, t1, s0, s1, workers, hashlib.sha256(grid).hexdigest(),
                             grid_size=length, steps=steps)


def main():
    args = common.parse_args("task2")
    target, tol = (3.0, 0.6) if args.quick else (300.0, 0.10)
    probe = lambda n: run_once(1, n, steps=20)["Tp"] * (STEPS / 20)
    length = common.get_n(args, "task2", lambda: common.calibrate(
        args, "task2", lambda n: run_once(1, n), 100_000, target, tol, probe=probe, quantum=8))
    print(f"[task2] grid size = {length}")
    configs = [{"mode": "ipc", "p": p, "trial": t} for p in (1, 2, 4, 8) for t in range(3)]
    t_start = time.time()
    common.run_configs("task2", args, configs, lambda c: run_once(c["p"], length))
    common.git_commit(args, "task2", f"Task 2: stencil with Pool.map IPC logs (L={length}, "
                                     f"{(time.time() - t_start) / 60:.0f} min)")


if __name__ == "__main__":
    main()