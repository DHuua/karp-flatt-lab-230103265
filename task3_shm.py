#!/usr/bin/env python3
"""Task 3 - the Task 2 stencil with SharedMemory double buffering + Barrier(p).

Each worker reads buffer A (its slice plus the two ghost cells), writes its slice of buffer B,
waits on the Barrier, and the roles swap. Uses the same stencil() as Task 2, so the final
SHA-256 must match Task 2 bit-for-bit. Per-worker barrier wait time is logged.
"""
import hashlib
import json
import multiprocessing as mp
import statistics
import sys
import time
from multiprocessing import shared_memory

import common
from task2_ipc import STEPS, make_grid, stencil


def worker(wid, p, length, names, barrier, steps, q):
    shms = [shared_memory.SharedMemory(name=n) for n in names]
    bufs = [s.buf for s in shms]
    lo, hi = length * wid // p, length * (wid + 1) // p
    wait_ns = 0
    for s in range(steps):
        src, dst = bufs[s & 1], bufs[(s + 1) & 1]
        win = bytes(src[(lo - 1) % length:(lo - 1) % length + 1]) + bytes(src[lo:hi]) + \
            bytes(src[hi % length:hi % length + 1])
        dst[lo:hi] = stencil(win)
        t = common.now_ns()
        barrier.wait()
        wait_ns += common.now_ns() - t
    del src, dst, win
    for b in bufs:
        b.release()
    for s in shms:
        s.close()
    q.put(dict(common.snap(), worker_id=wid, barrier_wait_s=wait_ns / 1e9))


def run_once(p, length, steps=STEPS):
    ctx = mp.get_context()
    grid = make_grid(length)
    s0, t0 = common.snap(), common.now_ns()
    shms = [shared_memory.SharedMemory(create=True, size=length) for _ in range(2)]
    try:
        shms[0].buf[:length] = grid
        barrier, q = ctx.Barrier(p), ctx.Queue()
        procs = [ctx.Process(target=worker, args=(w, p, length, [s.name for s in shms], barrier, steps, q))
                 for w in range(p)]
        for pr in procs:
            pr.start()
        workers = sorted((q.get(timeout=7200) for _ in procs), key=lambda d: d["worker_id"])
        for pr in procs:
            pr.join()
        final = bytes(shms[steps & 1].buf[:length])
        t1, s1 = common.now_ns(), common.snap()
    finally:
        for s in shms:
            s.close()
            s.unlink()
    return common.run_result(t0, t1, s0, s1, workers, hashlib.sha256(final).hexdigest(),
                             grid_size=length, steps=steps,
                             max_barrier_wait_s=max(w["barrier_wait_s"] for w in workers))


def mean_e(path, mode):
    rows = [json.loads(l) for l in open(path)] if path.exists() else []
    by = {}
    for r in rows:
        if r["kind"] == "trial" and r["p"] > 1 and r["mode"] == mode:
            by.setdefault(r["p"], []).append(r["e"])
    return {p: statistics.mean(v) for p, v in by.items()}


def main():
    args = common.parse_args("task3")
    length = common.load_calib(args.calib_path).get("task2", {}).get("n")
    if not length:
        sys.exit("Run task2_ipc.py first (Task 3 reuses its grid size).")
    configs = [{"mode": "shm", "p": p, "trial": t} for p in (1, 2, 4, 8) for t in range(3)]
    t_start = time.time()
    recs = common.run_configs("task3", args, configs, lambda c: run_once(c["p"], length))
    common.git_commit(args, "task3", f"Task 3: SharedMemory + Barrier logs (L={length}, "
                                     f"{(time.time() - t_start) / 60:.0f} min)")
    # parity with Task 2 and e(p) comparison
    t2 = args.logdir / "task2.jsonl"
    h2 = {json.loads(l)["digest"] for l in open(t2)
          if json.loads(l)["kind"] == "trial"} if t2.exists() else set()
    h3 = {r["digest"] for r in recs}
    print(f"\n[task3] hash parity with Task 2: {'OK (bit-for-bit)' if h3 == h2 and len(h3) == 1 else 'MISMATCH'}")
    e2, e3 = mean_e(t2, "ipc"), mean_e(args.log_path, "shm")
    print("   p |  e(p) Task 2 (Pool.map) |  e(p) Task 3 (SharedMemory)")
    for p in (2, 4, 8):
        print(f"  {p:2d} | {e2.get(p, float('nan')):22.4f} | {e3.get(p, float('nan')):.4f}")
    if not (h3 == h2 and len(h3) == 1):
        sys.exit(1)


if __name__ == "__main__":
    main()