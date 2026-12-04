"""Shared helpers for the Karp-Flatt lab (standard library only; works on Linux/macOS/Windows)."""
import argparse
import getpass
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

try:
    import resource
except ImportError:                      # Windows: use kernel32/psapi through ctypes
    resource = None
    import ctypes
    from ctypes import wintypes

    class _FT(ctypes.Structure):
        _fields_ = [("lo", wintypes.DWORD), ("hi", wintypes.DWORD)]

    class _PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + \
                   [(n, ctypes.c_size_t) for n in (
                       "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                       "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                       "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)
    _k32.GetCurrentProcess.restype = wintypes.HANDLE
    _k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(_FT)] * 4
    _psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]

ROOT = Path(__file__).resolve().parent


def now_ns():
    return time.perf_counter_ns()


def host_seed_hex():
    node = os.uname().nodename if hasattr(os, "uname") else platform.node()
    try:
        user = os.getlogin()
    except OSError:
        user = getpass.getuser()
    return hashlib.sha256(f"{node}:{user}".encode()).hexdigest()


def snap():
    """Cumulative telemetry of the calling process (pid, CPU times, ctx switches, peak RSS)."""
    d = {"pid": os.getpid(), "process_time_ns": time.process_time_ns()}
    if resource is None:                 # Windows: context switches are not exposed -> 0
        h = _k32.GetCurrentProcess()
        c, e, k, u = _FT(), _FT(), _FT(), _FT()
        _k32.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u))
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(pmc)
        _psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)
        ft = lambda f: ((f.hi << 32) | f.lo) / 1e7
        d.update(cpu_user_s=ft(u), cpu_sys_s=ft(k), maxrss_kb=pmc.PeakWorkingSetSize // 1024,
                 nvcsw=0, nivcsw=0)
    else:
        r = resource.getrusage(resource.RUSAGE_SELF)
        d.update(cpu_user_s=r.ru_utime, cpu_sys_s=r.ru_stime,
                 maxrss_kb=r.ru_maxrss // 1024 if sys.platform == "darwin" else r.ru_maxrss,
                 nvcsw=r.ru_nvcsw, nivcsw=r.ru_nivcsw)
    return d


def snap_sleep(_):
    time.sleep(0.05)                     # keeps a worker busy so the next task goes to another one
    return snap()


def collect_snaps(pool, p):
    """Ask every worker of a multiprocessing.Pool for its telemetry."""
    snaps = {}
    for _ in range(50):
        for s in pool.map(snap_sleep, range(p), chunksize=1):
            snaps[s["pid"]] = s
        if len(snaps) >= p:
            break
    return list(snaps.values())


def latest_per_pid(snaps):
    best = {}
    for s in snaps:
        if s["pid"] not in best or s["process_time_ns"] > best[s["pid"]]["process_time_ns"]:
            best[s["pid"]] = s
    return list(best.values())


def run_result(t0, t1, s0, s1, workers, digest, **extra):
    d = {"t_start_ns": t0, "t_end_ns": t1, "Tp": (t1 - t0) / 1e9,
         "parent_pid": s0["pid"],
         "parent_process_time_s": (s1["process_time_ns"] - s0["process_time_ns"]) / 1e9,
         "parent_nvcsw": s1["nvcsw"] - s0["nvcsw"], "parent_nivcsw": s1["nivcsw"] - s0["nivcsw"],
         "workers": workers, "worker_pids": sorted({w["pid"] for w in workers}), "digest": digest}
    d.update(extra)
    return d


def append_jsonl(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def parse_args(task, add=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test (~3 s runs, logs_quick/, no git)")
    ap.add_argument("--overwrite", action="store_true", help="delete an existing log of this task")
    ap.add_argument("--no-commit", action="store_true")
    if add:
        add(ap)
    a = ap.parse_args()
    if a.quick:
        a.no_commit = a.overwrite = True
        logdir, a.calib_path = ROOT / "logs_quick", ROOT / "calib_quick.json"
    else:
        logdir, a.calib_path = ROOT / "logs", ROOT / "calib.json"
    logdir.mkdir(exist_ok=True)
    a.logdir = logdir
    a.log_path = logdir / f"{task}.jsonl"
    if a.log_path.exists() and a.log_path.stat().st_size:
        if a.overwrite:
            a.log_path.unlink()
        else:
            sys.exit(f"{a.log_path} exists. Use --overwrite to redo this task.")
    return a


def load_calib(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def _meta(task, kind, mode, p, trial):
    return {"task": task, "kind": kind, "mode": mode, "p": p, "trial": trial,
            "host": platform.node(), "cpu_count": os.cpu_count(), "python": platform.python_version(),
            "platform": platform.platform(), "ts_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def get_n(args, task, calibrate_fn):
    """Return the calibrated size (cached in calib.json)."""
    calib = load_calib(args.calib_path)
    if task in calib:
        print(f"[{task}] using saved calibration {calib[task]}")
        return calib[task]["n"]
    n = calibrate_fn()
    calib[task] = {"n": n}
    Path(args.calib_path).write_text(json.dumps(calib, indent=2) + "\n")
    return n


def calibrate(args, task, run_one, n0, target, tol, probe=None, quantum=1, max_iter=5):
    """Find n so that a p=1 run takes target +/- tol*target seconds. Each confirmation run is logged."""
    probe = probe or (lambda n: run_one(n)["Tp"])
    scale = lambda n, t: max(quantum, int(n * target / t) // quantum * quantum)
    print(f"[{task}] calibrating: target {target:.0f}s +/- {tol:.0%}", flush=True)
    t = probe(n0)
    n = scale(n0, t)
    print(f"  probe n0={n0} -> est {t:.1f}s; first guess n={n}", flush=True)
    best = None
    for it in range(max_iter):
        res = run_one(n)
        rec = _meta(task, "calibration", "calibration", 1, it)
        rec.update(res)
        rec["calibrated_n"] = n
        append_jsonl(args.log_path, rec)
        print(f"  calibration run {it}: n={n} T1={res['Tp']:.1f}s", flush=True)
        if best is None or abs(res["Tp"] - target) < abs(best[1] - target):
            best = (n, res["Tp"])
        if abs(res["Tp"] - target) <= tol * target:
            return n
        n = scale(n, res["Tp"])
    print(f"  WARNING: using closest n={best[0]} (T1={best[1]:.1f}s)")
    return best[0]


def _metrics(rec, t1):
    p, tp = rec["p"], rec["Tp"]
    rec.update(T1_ref=t1, S=t1 / tp, E=t1 / tp / p,
               e=None if p == 1 else (p * tp - t1) / (t1 * (p - 1)))


def _show(rec):
    e = "  -  " if rec["e"] is None else f"{rec['e']:.4f}"
    print(f"  {rec['mode']:<9} p={rec['p']} trial={rec['trial']}  Tp={rec['Tp']:8.2f}s  "
          f"S={rec['S']:.2f}  E={rec['E']:.3f}  e={e}  hash={rec['digest'][:10]}", flush=True)


def run_configs(task, args, configs, run_fn, extra=None):
    """configs: dicts with mode/p/trial. p=1 runs go first and define T1; everything is logged to JSONL."""
    extra = extra or {}
    mk = lambda c: dict(_meta(task, "trial", c["mode"], c["p"], c["trial"]), **extra, **run_fn(c))
    base = [mk(c) for c in configs if c["p"] == 1]
    t1 = statistics.mean(r["Tp"] for r in base)
    out = []
    for r in base:
        _metrics(r, t1)
        append_jsonl(args.log_path, r)
        _show(r)
        out.append(r)
    for c in configs:
        if c["p"] != 1:
            r = mk(c)
            _metrics(r, t1)
            append_jsonl(args.log_path, r)
            _show(r)
            out.append(r)
    return out


def git_commit(args, task, message):
    if args.no_commit:
        print(f"[{task}] skipping git commit")
        return
    if not (ROOT / ".git").exists():
        sys.exit("Not a git repo: run `git init` here first.")
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)
    run("add", str(args.log_path), str(args.calib_path))
    r = run("commit", "-m", message)
    print(f"[{task}] git: {(r.stdout or r.stderr).strip().splitlines()[0]}")