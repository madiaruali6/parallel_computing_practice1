#!/usr/bin/env python3
"""Task 3 - Parallel feature extraction + centralized serial merge (expanding alpha_p).

Each worker scans K1 SHA-256 candidates and keeps ~1/128 as packed 64-bit tuples
(tag24 | worker4 | index36). The parent then does ONE single-threaded pass: k-way
merge-sort, deduplication by tag, cross-worker correlation count, and a digest.
Pure standard library.
"""
import argparse
import concurrent.futures as cf
import hashlib
import heapq
import json
import math
import os
import platform
import resource
import sys
import time
from array import array

# ======================= shared telemetry helpers (same in every task script) =======================
PS = (1, 2, 4, 8)


def machine_id():
    try:
        login = os.getlogin()
    except OSError:  # no controlling terminal (ssh/cron/container)
        login = os.environ.get("USER") or os.environ.get("LOGNAME") or "unknown"
    return os.uname().nodename, login


def worker_seed(worker_id):
    node, login = machine_id()
    return hashlib.sha256(f"{node}:{login}:{worker_id}".encode()).hexdigest()


def rusage_snapshot(who=resource.RUSAGE_SELF):
    r = resource.getrusage(who)
    return {"utime": r.ru_utime, "stime": r.ru_stime, "maxrss": r.ru_maxrss,
            "nvcsw": r.ru_nvcsw, "nivcsw": r.ru_nivcsw}


def rusage_delta(a, b):
    d = {k: b[k] - a[k] for k in ("utime", "stime", "nvcsw", "nivcsw")}
    d["maxrss"] = b["maxrss"]  # peak is absolute, not a delta
    return d


def host_info():
    node, login = machine_id()
    try:
        affinity = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity = None
    try:
        mem = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        mem = None
    return {"nodename": node, "login": login, "platform": platform.platform(),
            "python": sys.version.split()[0], "cpu_count": os.cpu_count(),
            "affinity": affinity, "phys_mem_bytes": mem,
            "maxrss_unit": "bytes" if sys.platform == "darwin" else "KiB"}


def base_parser(task):
    ap = argparse.ArgumentParser(description=task)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny workloads to test the code; writes logs_smoke/, NOT valid for submission")
    ap.add_argument("--logs-dir", default=None)
    ap.add_argument("--target", type=float, default=None,
                    help="override per-worker T1 target in seconds (non-standard; for debugging)")
    ap.add_argument("--recalibrate", action="store_true")
    return ap


def prepare_logs(args, task_file):
    logs = args.logs_dir or ("logs_smoke" if args.smoke else "logs")
    os.makedirs(logs, exist_ok=True)
    path = os.path.join(logs, task_file)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        sys.exit(f"{path} already exists. Move/delete it before re-running (never mix runs).")
    return logs, path


def calib_load(logs, key, recalibrate):
    p = os.path.join(logs, "calibration.json")
    if recalibrate or not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f).get(key)


def calib_save(logs, key, value):
    p = os.path.join(logs, "calibration.json")
    d = {}
    if os.path.exists(p):
        with open(p) as f:
            d = json.load(f)
    d[key] = value
    with open(p, "w") as f:
        json.dump(d, f, indent=2)


def build_record(*, task, variant, kind, p, trial, w_rel, phases, t_start_ns, t_end_ns,
                 parent_pid, worker_pids, worker_ru, ru_self, ru_children, digest,
                 params, baseline, smoke, extra=None):
    tp = phases["t_setup"] + phases["t_parallel"] + phases["t_reduce"]
    alpha = (phases["t_setup"] + phases["t_reduce"]) / tp
    rec = {
        "task": task, "variant": variant, "kind": kind, "p": p, "trial": trial,
        "w_rel": w_rel, "smoke": smoke,
        "t_unix_end": time.time(),
        "t_start_ns": t_start_ns, "t_end_ns": t_end_ns,
        "t_wall": (t_end_ns - t_start_ns) / 1e9,
        "t_setup": phases["t_setup"], "t_parallel": phases["t_parallel"],
        "t_reduce": phases["t_reduce"], "t_teardown": phases.get("t_teardown", 0.0),
        "t_total": tp, "alpha_p": alpha,
        "e_weak": (baseline / tp) if baseline else None,
        "s_scaled": p - alpha * (p - 1),
        "parent_pid": parent_pid, "worker_pids": worker_pids,
        "worker_rusage": worker_ru, "parent_rusage_delta": ru_self,
        "children_rusage_delta": ru_children,
        "digest_sha256": digest, "params": params, "host": host_info(),
    }
    if extra:
        rec.update(extra)
    return rec


def append_jsonl(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def ms(x):
    return f"{x:8.2f}s"
# =====================================================================================================


TASK = "task3"
T1_TARGET = 150.0
TRIALS = 2


def extract_worker(args):
    wid, k1 = args
    t0 = time.perf_counter_ns()
    pref = worker_seed(wid).encode()
    sha = hashlib.sha256
    out = []
    append = out.append
    for j in range(k1):
        h = sha(pref + j.to_bytes(8, "little")).digest()
        if h[0] < 2:                                   # keep 2/256 = 1/128
            tag = (h[1] << 16) | (h[2] << 8) | h[3]
            append((tag << 40) | (wid << 36) | j)
    out.sort()                                         # local sort, parallel part
    arr = array("Q", out)
    return {"worker_id": wid, "pid": os.getpid(), "kept": len(arr), "data": arr,
            "t_compute": (time.perf_counter_ns() - t0) / 1e9, "rusage": rusage_snapshot()}


def _warm(i):
    time.sleep(0.05)
    return os.getpid()


def serial_merge(lists):
    """Single-process dedup + cross-correlation + deterministic merge. Returns (digest, stats)."""
    h = hashlib.sha256()
    buf = array("Q")
    unique = collided = cross = total = 0
    prev_tag = -1
    cnt = 0
    mask = 0
    for v in heapq.merge(*lists):
        total += 1
        tag = v >> 40
        if tag != prev_tag:
            if prev_tag >= 0:
                unique += 1
                if cnt > 1:
                    collided += 1
                    if mask & (mask - 1):
                        cross += 1
            prev_tag, cnt, mask = tag, 0, 0
        cnt += 1
        mask |= 1 << ((v >> 36) & 0xF)
        buf.append(v)
        if len(buf) >= 65536:
            h.update(buf)
            buf = array("Q")
    if prev_tag >= 0:
        unique += 1
        if cnt > 1:
            collided += 1
            if mask & (mask - 1):
                cross += 1
    h.update(buf)
    stats = {"total": total, "unique_tags": unique, "colliding_tags": collided,
             "cross_worker_collisions": cross}
    h.update(json.dumps(stats, sort_keys=True).encode())
    return h.hexdigest(), stats


def run_trial(p, k1, kind, trial, baseline, smoke):
    ru_s0, ru_c0 = rusage_snapshot(), rusage_snapshot(resource.RUSAGE_CHILDREN)
    t_start = time.perf_counter_ns()
    ex = cf.ProcessPoolExecutor(max_workers=p)
    list(ex.map(_warm, range(p)))
    a = time.perf_counter()
    t_setup = a - t_start / 1e9
    futs = [ex.submit(extract_worker, (i, k1)) for i in range(p)]
    res = [f.result() for f in futs]
    b = time.perf_counter()
    res.sort(key=lambda r: r["worker_id"])
    digest, stats = serial_merge([r["data"] for r in res])   # Treduce (serial)
    c = time.perf_counter()
    ex.shutdown(wait=True)
    d = time.perf_counter()
    t_end = time.perf_counter_ns()
    phases = {"t_setup": t_setup, "t_parallel": b - a, "t_reduce": c - b, "t_teardown": d - c}
    return build_record(
        task=TASK, variant="serial_merge", kind=kind, p=p, trial=trial, w_rel=float(p),
        phases=phases, t_start_ns=t_start, t_end_ns=t_end, parent_pid=os.getpid(),
        worker_pids=[r["pid"] for r in res], worker_ru=[r["rusage"] for r in res],
        ru_self=rusage_delta(ru_s0, rusage_snapshot()),
        ru_children=rusage_delta(ru_c0, rusage_snapshot(resource.RUSAGE_CHILDREN)),
        digest=digest, baseline=baseline, smoke=smoke,
        params={"k1": k1, "total_candidates": k1 * p},
        extra={"merge_stats": stats, "t_compute_per_worker": [r["t_compute"] for r in res]})


def calibrate(logs, target):
    n = 100_000
    while True:
        t0 = time.perf_counter()
        extract_worker((0, n))
        t = time.perf_counter() - t0
        if t >= 2.0:
            break
        n *= 2
    k1 = int(n / t * target)
    if k1 >= 1 << 36:
        sys.exit("K1 too large for the 36-bit index field")
    print(f"[calib] K1={k1:,}", flush=True)
    calib_save(logs, TASK, k1)
    return k1


def main():
    ap = base_parser("Task 3: serial aggregation bottleneck")
    args = ap.parse_args()
    logs, path = prepare_logs(args, "task3.jsonl")
    target = args.target or (1.5 if args.smoke else T1_TARGET)
    k1 = calib_load(logs, TASK, args.recalibrate) or calibrate(logs, target)
    baseline = None
    for trial in range(1, TRIALS + 1):
        for p in PS:
            rec = run_trial(p, k1, "trial", trial, baseline, args.smoke)
            if p == 1 and baseline is None:
                baseline = rec["t_total"]
                rec["e_weak"] = 1.0
            append_jsonl(path, rec)
            print(f"[task3] trial {trial} p={p}: Tp={rec['t_total']:.1f}s Treduce={rec['t_reduce']:.2f}s "
                  f"alpha={rec['alpha_p']:.4f} E={rec['e_weak']:.3f} S={rec['s_scaled']:.2f}", flush=True)
    print(f"[task3] done -> {path}\nNow commit:  git add logs && git commit -m 'Task 3 logs'")


if __name__ == "__main__":
    main()
