#!/usr/bin/env python3
"""Task 1 - Calibration + GIL (threads) vs process parallelism, Karp-Flatt metric.

Kernel: deterministic proof-of-work + 521-bit modular exponentiation + next-prime gap search.
Seed = sha256(f"{nodename}:{login}"). Pure standard library.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
import os
import platform
import resource
import subprocess
import sys
import threading
import time

# ======================= shared telemetry helpers (same in every task script) =======================
def machine_id():
    try:
        login = os.getlogin()
    except OSError:  # no controlling terminal
        login = os.environ.get("USER") or os.environ.get("LOGNAME") or "unknown"
    return os.uname().nodename, login


def physical_cores():
    try:
        key = "hw.physicalcpu" if sys.platform == "darwin" else None
        if key:
            return int(subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout)
    except (OSError, ValueError):
        pass
    return os.cpu_count()


def rusage_snapshot(who=resource.RUSAGE_SELF):
    r = resource.getrusage(who)
    return {"utime": r.ru_utime, "stime": r.ru_stime, "maxrss": r.ru_maxrss,
            "nvcsw": r.ru_nvcsw, "nivcsw": r.ru_nivcsw}


def rusage_delta(a, b):
    d = {k: b[k] - a[k] for k in ("utime", "stime", "nvcsw", "nivcsw")}
    d["maxrss"] = b["maxrss"]
    return d


def host_info():
    node, login = machine_id()
    return {"nodename": node, "login": login, "platform": platform.platform(),
            "python": sys.version.split()[0], "logical_cpus": os.cpu_count(),
            "physical_cpus": physical_cores(),
            "gil_enabled": getattr(sys, "_is_gil_enabled", lambda: True)(),
            "start_method": mp.get_start_method(allow_none=True) or mp.get_context().get_start_method()}


def meas_begin():
    return {"t": time.perf_counter_ns(), "cpu": time.process_time_ns(),
            "ru": rusage_snapshot(), "ruc": rusage_snapshot(resource.RUSAGE_CHILDREN)}


def meas_end(b):
    t = time.perf_counter_ns()
    return {"t_start_ns": b["t"], "t_end_ns": t, "t_wall": (t - b["t"]) / 1e9,
            "cpu_ns": time.process_time_ns() - b["cpu"],
            "ru_self": rusage_delta(b["ru"], rusage_snapshot()),
            "ru_children": rusage_delta(b["ruc"], rusage_snapshot(resource.RUSAGE_CHILDREN))}


def make_record(*, task, mode, p, trial, kind, workload, m, digest, worker_pids, t1_ref,
                params, smoke, extra=None):
    tp = m["t_wall"]
    rec = {"task": task, "mode": mode, "p": p, "trial": trial, "kind": kind,
           "workload": workload, "smoke": smoke, "t_unix_end": time.time(),
           "parent_pid": os.getpid(), "worker_pids": worker_pids,
           "t_start_ns": m["t_start_ns"], "t_end_ns": m["t_end_ns"], "t_wall": tp,
           "process_time_ns": m["cpu_ns"],
           "rusage_self": m["ru_self"], "rusage_children": m["ru_children"],
           "digest_sha256": digest, "t1_ref": t1_ref, "params": params, "host": host_info()}
    if t1_ref:
        s = t1_ref / tp
        rec["speedup"] = s
        rec["efficiency"] = s / p
        rec["karp_flatt"] = (p * tp - t1_ref) / (t1_ref * (p - 1)) if p > 1 else None
    if extra:
        rec.update(extra)
    return rec


def base_parser(desc):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--smoke", action="store_true",
                    help="tiny workloads to test the code; writes logs_smoke/, NOT valid for submission")
    ap.add_argument("--logs-dir", default=None)
    ap.add_argument("--target", type=float, default=None,
                    help="override T1 target in seconds (non-standard; for debugging)")
    ap.add_argument("--recalibrate", action="store_true")
    return ap


def prepare_logs(args, name):
    logs = args.logs_dir or ("logs_smoke" if args.smoke else "logs")
    os.makedirs(logs, exist_ok=True)
    path = os.path.join(logs, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        sys.exit(f"{path} already exists. Move/delete it before re-running (never mix runs).")
    return logs, path


def calib_load(logs, key):
    p = os.path.join(logs, "calibration.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f).get(key)
    return None


def calib_save(logs, key, value):
    p = os.path.join(logs, "calibration.json")
    d = {}
    if os.path.exists(p):
        with open(p) as f:
            d = json.load(f)
    d[key] = value
    with open(p, "w") as f:
        json.dump(d, f, indent=2)


def append_jsonl(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def fmt(rec):
    kf = rec.get("karp_flatt")
    return (f"Tp={rec['t_wall']:.1f}s" + (f" S={rec['speedup']:.2f} E={rec['efficiency']:.3f}"
            + (f" e={kf:.4f}" if kf is not None else "") if rec.get("speedup") else ""))
# =====================================================================================================


TASK = "task1"
T1_LO, T1_HI, T1_TARGET = 720.0, 900.0, 810.0
TRIALS = 3
M521 = (1 << 521) - 1
MASK256 = (1 << 256) - 1


def machine_seed():
    node, login = machine_id()
    return hashlib.sha256(f"{node}:{login}".encode()).hexdigest()


def run_range(args):
    """Process units [lo, hi); returns (partial sum mod 2^256, pid, native thread id)."""
    lo, hi = args
    seed = machine_seed().encode()
    sha = hashlib.sha256
    total = 0
    for i in range(lo, hi):
        h = sha(seed + i.to_bytes(8, "little")).digest()
        x = int.from_bytes(h, "big")
        nonce = 0                                   # proof-of-work: 6 leading zero bits
        while sha(h + nonce.to_bytes(4, "little")).digest()[0] >= 4:
            nonce += 1
        r = pow(x, (x & ((1 << 160) - 1)) | 1, M521)   # modular exponentiation
        c = (x & ((1 << 40) - 1)) | 1                   # prime-gap search (Fermat test)
        gap = 0
        while pow(2, c - 1, c) != 1:
            c += 2
            gap += 1
        total += (r & MASK256) + nonce * 1000003 + gap * 7919
    return total & MASK256, os.getpid(), threading.get_native_id()


def bounds(n, p):
    return [((w * n) // p, ((w + 1) * n) // p) for w in range(p)]


def digest_of(n, total):
    return hashlib.sha256(f"{n}:{total}".encode()).hexdigest()


def run_baseline(n):
    b = meas_begin()
    total, pid, _ = run_range((0, n))
    m = meas_end(b)
    return m, digest_of(n, total), [pid]


def run_parallel(mode, p, n):
    ex_cls = cf.ThreadPoolExecutor if mode == "thread" else cf.ProcessPoolExecutor
    b = meas_begin()
    with ex_cls(max_workers=p) as ex:
        parts = list(ex.map(run_range, bounds(n, p)))
    m = meas_end(b)
    total = sum(x[0] for x in parts) & MASK256
    pids = sorted({x[1] for x in parts})
    return m, digest_of(n, total), pids, sorted({x[2] for x in parts})


def calibrate(logs, path, target, strict, smoke):
    n = 2000
    while True:                                   # quick in-process probe
        t0 = time.perf_counter()
        run_range((0, n))
        t = time.perf_counter() - t0
        if t >= 3.0:
            break
        n *= 2
    n_full = int(n / t * target)
    for attempt in range(1, 4):
        print(f"[calib] attempt {attempt}: full p=1 run with N={n_full:,} (~{target:.0f}s) ...", flush=True)
        m, dg, pids = run_baseline(n_full)
        rec = make_record(task=TASK, mode="baseline", p=1, trial=attempt, kind="calibration",
                          workload=f"n={n_full}", m=m, digest=dg, worker_pids=pids, t1_ref=m["t_wall"],
                          params={"n": n_full}, smoke=smoke)
        append_jsonl(path, rec)
        t1 = m["t_wall"]
        print(f"[calib]   T1 = {t1:.1f}s", flush=True)
        if not strict or T1_LO <= t1 <= T1_HI:
            calib_save(logs, TASK, n_full)
            return n_full
        n_full = int(n_full * target / t1)
    sys.exit("Calibration did not land in [720s, 900s]; re-run (machine busy / thermal throttling?).")


def main():
    ap = base_parser("Task 1: GIL vs processes, Karp-Flatt")
    ap.add_argument("--full-sweep", action="store_true",
                    help="run the p-sweeps on the full calibrated N instead of N/4 (needs >3 hours)")
    args = ap.parse_args()
    logs, path = prepare_logs(args, "task1.jsonl")
    strict = not (args.smoke or args.target)
    target = args.target or (3.0 if args.smoke else T1_TARGET)
    n_full = calib_load(logs, TASK) if not args.recalibrate else None
    n_full = n_full or calibrate(logs, path, target, strict, args.smoke)
    n = n_full if args.full_sweep else n_full // 4
    wl = f"n={n}"
    print(f"[task1] N(full)={n_full:,}  sweep workload N={n:,}  "
          f"(physical cores: {physical_cores()}, GIL enabled: "
          f"{getattr(sys, '_is_gil_enabled', lambda: True)()})", flush=True)
    for trial in range(1, TRIALS + 1):
        m, dg, pids = run_baseline(n)
        t1, base_dg = m["t_wall"], dg
        rec = make_record(task=TASK, mode="baseline", p=1, trial=trial, kind="trial", workload=wl,
                          m=m, digest=dg, worker_pids=pids, t1_ref=t1, params={"n": n}, smoke=args.smoke)
        append_jsonl(path, rec)
        print(f"[task1] trial {trial} baseline p=1: {fmt(rec)}", flush=True)
        for mode in ("thread", "process"):
            for p in (2, 4, 8):
                m, dg, pids, tids = run_parallel(mode, p, n)
                rec = make_record(task=TASK, mode=mode, p=p, trial=trial, kind="trial", workload=wl,
                                  m=m, digest=dg, worker_pids=pids, t1_ref=t1, params={"n": n},
                                  smoke=args.smoke, extra={"worker_tids": tids})
                append_jsonl(path, rec)
                print(f"[task1] trial {trial} {mode:7s} p={p}: {fmt(rec)}"
                      f"{'' if dg == base_dg else '  *** HASH MISMATCH ***'}", flush=True)
    print(f"[task1] done -> {path}\nNow commit:  git add logs && git commit -m 'Task 1 logs'")


if __name__ == "__main__":
    main()
