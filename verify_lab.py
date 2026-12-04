#!/usr/bin/env python3
"""Verify logs, hashes, runtime gate (>= 7000 s) and print the Karp-Flatt summary table.

    python3 verify_lab.py | tee RESULTS.txt
"""
import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = ["task1", "task2", "task3", "task4"]
EXPECTED = {"task1": 21, "task2": 12, "task3": 12, "task4": 10}
FIELDS = ["task", "kind", "mode", "p", "trial", "Tp", "t_start_ns", "t_end_ns", "parent_pid",
          "worker_pids", "workers", "digest", "parent_process_time_s", "parent_nvcsw", "parent_nivcsw"]
WFIELDS = ["pid", "process_time_ns", "nvcsw", "nivcsw", "maxrss_kb"]
bad = []


def check(ok, msg):
    print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
    if not ok:
        bad.append(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", default="logs")
    ap.add_argument("--min-seconds", type=float, default=7000.0)
    ap.add_argument("--skip-git", action="store_true")
    a = ap.parse_args()

    print("=" * 96)
    print("KARP-FLATT LAB - VERIFICATION")
    print("=" * 96)
    data = {}
    for t in TASKS:
        path = ROOT / a.logdir / f"{t}.jsonl"
        data[t] = [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []

    print("\n1. Log structure")
    for t in TASKS:
        recs, ok = data[t], True
        trials = [r for r in recs if r.get("kind") == "trial"]
        for r in recs:
            miss = [k for k in FIELDS if k not in r]
            ok &= not miss
            ok &= bool(re.fullmatch(r"[0-9a-f]{64}", r.get("digest", "")))
            ok &= all(all(k in w for k in WFIELDS) for w in r.get("workers", []))
            ok &= 1 <= len(r.get("worker_pids", [])) <= max(r.get("p", 1), 1)
            if r.get("kind") == "trial":
                ok &= all(k in r for k in ("T1_ref", "S", "E", "e"))
                ok &= abs(r["T1_ref"] / r["Tp"] - r["S"]) < 1e-6
                if r["p"] > 1:
                    e = (r["p"] * r["Tp"] - r["T1_ref"]) / (r["T1_ref"] * (r["p"] - 1))
                    ok &= abs(e - r["e"]) < 1e-6
        check(bool(recs) and ok, f"{t}: {len(recs)} records, fields/pids/hash/metrics consistent")
        check(len(trials) >= EXPECTED[t], f"{t}: {len(trials)} timed trials (>= {EXPECTED[t]} expected)")

    print("\n2. Output hashes (every p>1 run must equal the p=1 baseline hash)")
    for t in TASKS:
        tr = [r for r in data[t] if r.get("kind") == "trial"]
        base = {r["digest"] for r in tr if r["p"] == 1}
        check(len(base) == 1 and all(r["digest"] in base for r in tr),
              f"{t}: {len(tr)} runs, all match baseline {next(iter(base), '?')[:12]}")
    h2 = {r["digest"] for r in data["task2"] if r.get("kind") == "trial"}
    h3 = {r["digest"] for r in data["task3"] if r.get("kind") == "trial"}
    check(len(h2) == 1 and h2 == h3, "Task 3 hash == Task 2 hash (bit-for-bit)")

    print("\n3. Runtime gate")
    total = sum(r["Tp"] for t in TASKS for r in data[t])
    check(total >= a.min_seconds, f"total recorded wall-clock = {total:.0f}s ({total / 60:.1f} min) "
                                  f">= {a.min_seconds:.0f}s")

    print("\n4. Git history")
    if a.skip_git:
        print("  [SKIP]")
    else:
        r = subprocess.run(["git", "log", "--format=%ct"], cwd=ROOT, capture_output=True, text=True)
        st = sorted(int(x) for x in r.stdout.split())
        check(len(st) >= 6, f"{len(st)} commits (>= 6 required)")
        if len(st) > 1:
            print(f"  first -> last commit: {(st[-1] - st[0]) / 60:.1f} min")

    print("\n5. Summary (mean of trials)  S = T1/Tp,  E = S/p,  e = Karp-Flatt serial fraction")
    hdr = f"{'task':<6}{'mode':<9}{'p':>3}{'n':>3}{'T1 [s]':>10}{'Tp [s]':>10}{'S(p)':>8}{'E(p)':>8}{'e(p)':>9}"
    print(hdr)
    print("-" * len(hdr))
    for t in TASKS:
        tr = [r for r in data[t] if r.get("kind") == "trial"]
        for mode in dict.fromkeys(r["mode"] for r in tr):
            for p in sorted({r["p"] for r in tr if r["mode"] == mode}):
                rs = [r for r in tr if r["mode"] == mode and r["p"] == p]
                m = lambda k: statistics.mean(x[k] for x in rs)
                e = "     -" if p == 1 else f"{m('e'):9.4f}"
                print(f"{t:<6}{mode:<9}{p:>3}{len(rs):>3}{m('T1_ref'):>10.2f}{m('Tp'):>10.2f}"
                      f"{m('S'):>8.2f}{m('E'):>8.3f}{e:>9}")
        print("-" * len(hdr))
    print("\nRESULT:", "ALL CHECKS PASSED" if not bad else f"{len(bad)} CHECK(S) FAILED")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()