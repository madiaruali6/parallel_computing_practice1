#!/usr/bin/env python3
"""Verify the four JSONL logs, hash consistency, the 7000 s runtime gate; print the summary table.

Usage:  python3 verify_lab.py | tee RESULTS.txt
        python3 verify_lab.py --logs-dir logs_smoke      (code test only; the gate will FAIL)
"""
import argparse
import json
import os
import statistics as st
import subprocess
import sys

GATE_SECONDS = 7000.0
REQUIRED = ("task", "mode", "p", "trial", "kind", "workload", "parent_pid", "worker_pids", "t_start_ns",
            "t_end_ns", "t_wall", "process_time_ns", "rusage_self", "rusage_children", "digest_sha256",
            "host", "t1_ref")
FILES = ["task1.jsonl", "task2.jsonl", "task3.jsonl", "task4.jsonl"]
# expected timed trials: file -> {(mode, p): count}
def expected():
    e = {"task1.jsonl": {("baseline", 1): 3}, "task2.jsonl": {("baseline", 1): 3},
         "task3.jsonl": {("baseline", 1): 3}, "task4.jsonl": {("baseline", 1): 2}}
    for p in (2, 4, 8):
        e["task1.jsonl"][("thread", p)] = 3
        e["task1.jsonl"][("process", p)] = 3
        e["task2.jsonl"][("ipc", p)] = 3
        e["task3.jsonl"][("shm", p)] = 3
    for p in (4, 8):
        for mode in ("static", "medium", "fine"):
            e["task4.jsonl"][(mode, p)] = 2
    return e


failures = []


def check(ok, msg, warn=False):
    print(f"  [{'PASS' if ok else ('WARN' if warn else 'FAIL')}] {msg}")
    if not ok and not warn:
        failures.append(msg)


def load(path):
    out = []
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as e:
                    check(False, f"{path}:{ln} invalid JSON ({e})")
    return out


def git(*a):
    try:
        return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs-dir", default="logs")
    args = ap.parse_args()
    exp = expected()
    data, total, trial_total, hosts, span = {}, 0.0, 0.0, set(), {}
    print("=" * 84)
    print("KARP-FLATT LAB - VERIFICATION")
    print("=" * 84)
    for fn in FILES:
        path = os.path.join(args.logs_dir, fn)
        print(f"\n{fn}")
        if not os.path.exists(path):
            check(False, "file exists")
            continue
        recs = load(path)
        data[fn] = recs
        check(bool(recs), f"{len(recs)} records")
        check(all(k in r for r in recs for k in REQUIRED), "all required telemetry fields present")
        check(all("nvcsw" in r["rusage_self"] and "nivcsw" in r["rusage_self"] for r in recs),
              "voluntary/involuntary context switches recorded")
        check(all(len(r["digest_sha256"]) == 64 for r in recs), "SHA-256 digests well-formed")
        check(all(not r.get("smoke") for r in recs), "no smoke-test records")
        trials = [r for r in recs if r["kind"] == "trial"]
        for (mode, p), need in exp[fn].items():
            n = sum(1 for r in trials if r["mode"] == mode and r["p"] == p)
            check(n >= need, f"mode={mode} p={p}: {n} timed runs (need {need})")
        # every multi-worker hash must equal the p=1 baseline of the same workload
        groups = {}
        for r in recs:
            groups.setdefault(r["workload"], []).append(r)
        for wl, rs in groups.items():
            base = {r["digest_sha256"] for r in rs if r["mode"] == "baseline"}
            multi = [r for r in rs if r["mode"] != "baseline"]
            ok = len(base) == 1 and all(r["digest_sha256"] in base for r in multi)
            check(ok, f"[{wl}] all {len(multi)} multi-worker hashes == p=1 baseline hash")
        for r in recs:
            hosts.add((r["host"]["nodename"], r["host"]["login"]))
            total += r["t_wall"]
            trial_total += r["t_wall"] if r["kind"] == "trial" else 0
        if recs:
            span[fn] = (min(r["t_unix_end"] for r in recs), max(r["t_unix_end"] for r in recs))
        if fn == "task1.jsonl":
            cal = [r for r in recs if r["kind"] == "calibration"]
            check(bool(cal) and 720 <= cal[-1]["t_wall"] <= 900,
                  f"calibrated T1 = {cal[-1]['t_wall']:.0f}s in [720, 900]" if cal else "calibration record")
            gil = {r["host"].get("gil_enabled") for r in recs}
            check(gil == {True}, f"GIL enabled in all runs ({gil})", warn=True)
        if fn == "task4.jsonl":
            pass
    if "task2.jsonl" in data and "task3.jsonl" in data:
        d2 = {r["digest_sha256"] for r in data["task2.jsonl"] if r["kind"] == "trial"}
        d3 = {r["digest_sha256"] for r in data["task3.jsonl"] if r["kind"] == "trial"}
        check(len(d2) == 1 and d2 == d3, "Task 3 final grid hash == Task 2 hash (bit-for-bit)")
    check(len(hosts) == 1, f"all logs from a single machine/user: {sorted(hosts)}")
    ok_seq = all(span[a][1] <= span[b][0] for a, b in zip(FILES, FILES[1:]) if a in span and b in span)
    check(ok_seq, "tasks ran sequentially (task N finished before task N+1 started)")

    print("\nRUNTIME GATE")
    check(total >= GATE_SECONDS, f"total recorded wall-clock {total:.0f}s ({total/60:.1f} min) >= "
          f"{GATE_SECONDS:.0f}s  (timed trials only: {trial_total:.0f}s)")

    print("\nGIT HISTORY")
    log = git("log", "--format=%ct", "--reverse")
    if log is None:
        check(False, "git repository found", warn=True)
    else:
        cts = [int(x) for x in log.split()]
        check(len(cts) >= 6, f"{len(cts)} commits (need >= 6)")
        sp = (cts[-1] - cts[0]) if cts else 0
        check(sp >= GATE_SECONDS, f"commit span {sp/60:.1f} min >= {GATE_SECONDS/60:.0f} min")
        prev = 0
        for i in range(1, 5):
            t = git("log", "--format=%ct", "--", f"{args.logs_dir}/task{i}.jsonl")
            ts = [int(x) for x in t.split()] if t else []
            check(bool(ts) and min(ts) >= prev, f"{args.logs_dir}/task{i}.jsonl committed after task{i-1}'s log")
            prev = min(ts) if ts else prev

    print("\n" + "=" * 84)
    print("SUMMARY (means over trials; T1 = mean p=1 baseline of the same workload;")
    print("S=T1/Tp, E=S/p, Karp-Flatt e=(p*Tp-T1)/(T1*(p-1)))")
    print("=" * 84)
    hdr = "|  p | mode    |   T1 (s) |   Tp (s) |     S(p) |     E(p) |     e(p) |"
    sep = "+----+---------+----------+----------+----------+----------+----------+"
    for fn in FILES:
        recs = [r for r in data.get(fn, []) if r["kind"] == "trial"]
        if not recs:
            continue
        print(f"\n{fn[:5].upper()}")
        print(sep)
        print(hdr)
        print(sep)
        for wl in sorted({r["workload"] for r in recs}):
            rs = [r for r in recs if r["workload"] == wl]
            base = [r["t_wall"] for r in rs if r["mode"] == "baseline"]
            if not base:
                continue
            t1 = st.mean(base)
            order = []
            for r in rs:
                if (r["mode"], r["p"]) not in order:
                    order.append((r["mode"], r["p"]))
            order.sort(key=lambda x: (x[0] != "baseline", x[1], x[0]))
            for mode, p in order:
                tp = st.mean(r["t_wall"] for r in rs if r["mode"] == mode and r["p"] == p)
                s = t1 / tp
                e_kf = f"{(p*tp - t1)/(t1*(p-1)):8.4f}" if p > 1 else "      - "
                print(f"| {p:2d} | {mode:7s} | {t1:8.1f} | {tp:8.1f} | {s:8.3f} | {s/p:8.4f} | {e_kf} |")
        print(sep)
    print("\n" + ("RESULT: ALL CHECKS PASSED" if not failures else f"RESULT: {len(failures)} CHECK(S) FAILED"))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
