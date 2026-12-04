#!/usr/bin/env python3
"""Task 2 - Memory-bandwidth / cache-contention weak scaling.

Each worker owns a private array('Q') of M1 elements and does 40 pseudo-random-stride
read-modify-write sweeps. Total footprint = p * M1 * 8 bytes. Pure standard library.
"""
import argparse
import concurrent.futures as cf
import hashlib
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


TASK = "task2"
SWEEPS = 40
T1_TARGET = 150.0
TRIALS = 2
MASK = (1 << 64) - 1
MUL, ADD = 6364136223846793005, 1442695040888963407


def _stride(m, seedint, s):
    st = (seedint + s * 0x9E3779B97F4A7C15) % m
    st = max(st, m // 4) | 1          # large, odd => defeats prefetch / cache lines
    if st >= m:
        st = m - 1
    while math.gcd(st, m) != 1:
        st = st - 1 if st > 2 else 1
    return st


def sweep_kernel(a, m, sweeps, seedint):
    for s in range(sweeps):
        stride = _stride(m, seedint, s)
        i = (seedint >> s) % m
        for _ in range(m):
            a[i] = (a[i] * MUL + ADD) & MASK     # read-modify-write
            i += stride
            if i >= m:
                i -= m


def membw_worker(args):
    worker_id, m, sweeps = args
    seedint = int(worker_seed(worker_id)[:16], 16)
    t0 = time.perf_counter_ns()
    a = array("Q", range(m))
    t1 = time.perf_counter_ns()
    sweep_kernel(a, m, sweeps, seedint)
    t2 = time.perf_counter_ns()
    dg = hashlib.sha256(a).hexdigest()
    return {"worker_id": worker_id, "pid": os.getpid(), "m": m, "digest": dg,
            "t_alloc": (t1 - t0) / 1e9, "t_sweep": (t2 - t1) / 1e9,
            "rusage": rusage_snapshot()}


def _warm(i):
    time.sleep(0.05)
    return os.getpid()


def run_trial(p, m1, sweeps, kind, trial, baseline, smoke):
    ru_s0, ru_c0 = rusage_snapshot(), rusage_snapshot(resource.RUSAGE_CHILDREN)
    t_start = time.perf_counter_ns()
    ex = cf.ProcessPoolExecutor(max_workers=p)
    list(ex.map(_warm, range(p)))
    a = time.perf_counter()
    t_setup = a - t_start / 1e9
    futs = [ex.submit(membw_worker, (i, m1, sweeps)) for i in range(p)]
    res = [f.result() for f in futs]
    b = time.perf_counter()
    res.sort(key=lambda r: r["worker_id"])
    digest = hashlib.sha256("".join(r["digest"] for r in res).encode()).hexdigest()
    c = time.perf_counter()
    ex.shutdown(wait=True)
    d = time.perf_counter()
    t_end = time.perf_counter_ns()
    phases = {"t_setup": t_setup, "t_parallel": b - a, "t_reduce": c - b, "t_teardown": d - c}
    return build_record(
        task=TASK, variant="membw", kind=kind, p=p, trial=trial, w_rel=float(p), phases=phases,
        t_start_ns=t_start, t_end_ns=t_end, parent_pid=os.getpid(),
        worker_pids=[r["pid"] for r in res], worker_ru=[r["rusage"] for r in res],
        ru_self=rusage_delta(ru_s0, rusage_snapshot()),
        ru_children=rusage_delta(ru_c0, rusage_snapshot(resource.RUSAGE_CHILDREN)),
        digest=digest, baseline=baseline, smoke=smoke,
        params={"m1": m1, "sweeps": sweeps, "bytes_per_worker": 8 * m1,
                "total_bytes": 8 * m1 * p},
        extra={"t_sweep_per_worker": [r["t_sweep"] for r in res],
               "t_alloc_per_worker": [r["t_alloc"] for r in res]})


def calibrate(logs, path, target, smoke):
    """Time sweeps at a large size, then scale M linearly (time ~ SWEEPS * M)."""
    m = 400_000 if smoke else 4_000_000
    t0 = time.perf_counter()
    a = array("Q", range(m))
    sweep_kernel(a, m, 1, 12345)
    cost = (time.perf_counter() - t0) / m           # sec per element-sweep
    del a
    m1 = int(target / (SWEEPS * cost))
    if not smoke:                                   # refine with one sweep at the real size
        a = array("Q", range(m1))
        t0 = time.perf_counter()
        sweep_kernel(a, m1, 1, 12345)
        t = time.perf_counter() - t0
        del a
        m1 = int(m1 * target / (SWEEPS * t))
    sweeps = SWEEPS
    mem = None
    try:
        mem = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        pass
    if mem and 8 * m1 * max(PS) > 0.6 * mem:
        sys.exit(f"M1={m1:,} -> {8*m1*max(PS)/2**30:.1f} GiB at p=8 exceeds 60% of RAM. "
                 f"Use --target <smaller seconds> or a machine with more RAM.")
    print(f"[calib] M1={m1:,} elements ({8*m1/2**20:.0f} MiB/worker, "
          f"{8*m1*max(PS)/2**20:.0f} MiB at p=8)", flush=True)
    calib_save(logs, TASK, m1)
    return m1


def main():
    ap = base_parser("Task 2: memory bandwidth weak scaling")
    args = ap.parse_args()
    logs, path = prepare_logs(args, "task2.jsonl")
    target = args.target or (2.0 if args.smoke else T1_TARGET)
    sweeps = 3 if args.smoke else SWEEPS
    m1 = calib_load(logs, TASK, args.recalibrate) or calibrate(logs, path, target, args.smoke)
    baseline = None
    for trial in range(1, TRIALS + 1):
        for p in PS:
            rec = run_trial(p, m1, sweeps, "trial", trial, baseline, args.smoke)
            if p == 1 and baseline is None:
                baseline = rec["t_total"]
                rec["e_weak"] = 1.0
            append_jsonl(path, rec)
            print(f"[task2] trial {trial} p={p}: Tp={rec['t_total']:.1f}s alpha={rec['alpha_p']:.4f} "
                  f"E={rec['e_weak']:.3f} S={rec['s_scaled']:.2f} "
                  f"maxrss={max(w['maxrss'] for w in rec['worker_rusage'])}", flush=True)
    print(f"[task2] done -> {path}\nNow commit:  git add logs && git commit -m 'Task 2 logs'")


if __name__ == "__main__":
    main()
