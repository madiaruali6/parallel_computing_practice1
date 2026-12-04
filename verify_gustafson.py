#!/usr/bin/env python3
"""Verify the four JSONL logs, Task-4 hash consistency, the 95-minute gate, and print the table.

Usage:  python3 verify_gustafson.py | tee RESULTS.txt
        python3 verify_gustafson.py --logs-dir logs_smoke      (code test only; gate will FAIL)
"""
import argparse
import json
import os
import statistics as st
import subprocess
import sys

GATE_SECONDS = 5700.0
PS = (1, 2, 4, 8)
EXPECT = {  # file -> (variants, trials per (variant, p), T1 target text)
    "task1.jsonl": (("mc",), 3),
    "task2.jsonl": (("membw",), 2),
    "task3.jsonl": (("serial_merge",), 2),
    "task4.jsonl": (("ipc", "shm"), 1),
}
REQUIRED = ("task", "variant", "kind", "p", "trial", "parent_pid", "worker_pids", "t_start_ns",
            "t_end_ns", "t_setup", "t_parallel", "t_reduce", "t_total", "alpha_p", "s_scaled",
            "worker_rusage", "parent_rusage_delta", "children_rusage_delta", "digest_sha256", "host")
RU_KEYS = ("utime", "stime", "maxrss", "nvcsw", "nivcsw")

failures, warnings = [], []


def check(ok, msg, warn=False):
    print(f"  [{'PASS' if ok else ('WARN' if warn else 'FAIL')}] {msg}")
    if not ok:
        (warnings if warn else failures).append(msg)


def load(path):
    recs = []
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError as e:
                    check(False, f"{path}:{ln} invalid JSON ({e})")
    return recs


def git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs-dir", default="logs")
    args = ap.parse_args()
    data, total_wall, trial_wall, hosts, last_ts = {}, 0.0, 0.0, set(), {}

    print("=" * 78)
    print("GUSTAFSON WEAK-SCALING LAB - VERIFICATION")
    print("=" * 78)
    for fname, (variants, per_p) in EXPECT.items():
        path = os.path.join(args.logs_dir, fname)
        print(f"\n{fname}")
        if not os.path.exists(path):
            check(False, "file exists")
            continue
        recs = load(path)
        data[fname] = recs
        check(bool(recs), f"{len(recs)} records")
        missing = [k for r in recs for k in REQUIRED if k not in r]
        check(not missing, "all required telemetry fields present")
        check(all(not r.get("smoke") for r in recs), "no smoke-test records")
        bad_pid = [r for r in recs if len(r["worker_pids"]) != r["p"] or
                   not all(all(k in w for k in RU_KEYS) for w in r["worker_rusage"])]
        check(not bad_pid, "worker PIDs / getrusage (maxrss, nvcsw, nivcsw) present for every worker")
        check(all(len(r["digest_sha256"]) == 64 for r in recs), "SHA-256 digests well-formed")
        trials = [r for r in recs if r["kind"] == "trial"]
        for v in variants:
            for p in PS:
                n = sum(1 for r in trials if r["variant"] == v and r["p"] == p)
                check(n == per_p, f"variant={v} p={p}: {n} timed runs (need {per_p})")
        for r in recs:
            hosts.add((r["host"]["nodename"], r["host"]["login"]))
            total_wall += r["t_wall"]
            if r["kind"] == "trial":
                trial_wall += r["t_wall"]
        if recs:
            last_ts[fname] = (min(r["t_unix_end"] for r in recs), max(r["t_unix_end"] for r in recs))
        if fname == "task1.jsonl":
            cal = [r for r in recs if r["kind"] == "calibration"]
            if cal:
                t1 = cal[-1]["t_total"]
                check(180 <= t1 <= 210, f"calibrated T1(N1) = {t1:.1f}s in [180, 210]")
            else:
                check(False, "calibration record present")
            for r in (x for x in trials if x["p"] == 1):
                check(170 <= r["t_total"] <= 220, f"p=1 trial {r['trial']} Tp = {r['t_total']:.1f}s "
                      "close to [180, 210]", warn=True)
        if fname == "task4.jsonl":
            for p in PS:
                d = {r["variant"]: r["digest_sha256"] for r in trials if r["p"] == p}
                check(len(d) == 2 and d["ipc"] == d["shm"], f"p={p}: IPC hash == SharedMemory hash")
    check(len(hosts) == 1, f"all logs from a single machine/user: {sorted(hosts)}")
    names = list(EXPECT)
    ts_ok = all(last_ts[a][1] <= last_ts[b][0] for a, b in zip(names, names[1:])
                if a in last_ts and b in last_ts)
    check(ts_ok, "tasks ran sequentially (task1 finished before task2 started, ...)")

    print("\nRUNTIME GATE")
    check(total_wall >= GATE_SECONDS,
          f"cumulative recorded execution {total_wall:.0f}s ({total_wall/60:.1f} min) >= {GATE_SECONDS:.0f}s "
          f"(timed trials only: {trial_wall:.0f}s)")

    print("\nGIT HISTORY")
    log = git("log", "--format=%ct %s", "--reverse")
    if log is None:
        check(False, "git repository found", warn=True)
    else:
        cts = [int(x.split()[0]) for x in log.strip().splitlines()]
        check(len(cts) >= 6, f"{len(cts)} commits (need >= 6)")
        span = (cts[-1] - cts[0]) if cts else 0
        check(span >= GATE_SECONDS, f"commit span {span/60:.1f} min >= 95 min")
        prev = 0
        for i in range(1, 5):
            t = git("log", "--format=%ct", "--", f"{args.logs_dir}/task{i}.jsonl")
            ts = [int(x) for x in t.split()] if t else []
            check(bool(ts) and min(ts) >= prev, f"logs/task{i}.jsonl committed after task{i-1}'s log")
            prev = min(ts) if ts else prev

    print("\n" + "=" * 78)
    print("SUMMARY TABLE  (means over timed trials; Eweak = mean T1 / mean Tp;")
    print("Sscaled = p - alpha_p*(p-1);  alpha_p = (Tsetup+Treduce)/Tp)")
    print("=" * 78)
    for fname, (variants, _) in EXPECT.items():
        recs = [r for r in data.get(fname, []) if r["kind"] == "trial"]
        for v in variants:
            rows = {p: [r for r in recs if r["variant"] == v and r["p"] == p] for p in PS}
            if not rows[1]:
                continue
            t1 = st.mean(r["t_total"] for r in rows[1])
            print(f"\n{fname[:5].upper()} [{v}]")
            print("+----+---------+----------+---------+----------+----------+")
            print("|  p | W(p)/W1 |   Tp (s) | alpha_p |  Eweak   | Sscaled  |")
            print("+----+---------+----------+---------+----------+----------+")
            for p in PS:
                rs = rows[p]
                if not rs:
                    continue
                tp = st.mean(r["t_total"] for r in rs)
                al = st.mean(r["alpha_p"] for r in rs)
                w = st.mean(r["w_rel"] for r in rs)
                print(f"| {p:2d} | {w:7.3f} | {tp:8.2f} | {al:7.4f} | {t1/tp:8.4f} | {p-al*(p-1):8.3f} |")
            print("+----+---------+----------+---------+----------+----------+")

    print("\n" + ("RESULT: ALL CHECKS PASSED" if not failures else f"RESULT: {len(failures)} CHECK(S) FAILED"))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
