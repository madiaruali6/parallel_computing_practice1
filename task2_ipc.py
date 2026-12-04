#!/usr/bin/env python3
"""Task 2 - 500-step 1D stencil with Pool.map: ghost cells + slices pickled every step.

Domain = list of ints (0..255), periodic boundary. p contiguous slices; every step the parent
sends (left ghost, slice, right ghost) to workers via Pool.map and gets the new slice back.
Baseline p=1 = plain in-process loop. Pure standard library.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import platform
import random
import resource
import subprocess
import sys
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


TASK = "task2"
STEPS = 500
T1_TARGET = 300.0
TRIALS = 3
PS = (1, 2, 4, 8)


def init_grid(n):
    return list(random.Random(20240601).randbytes(n))


def step_slice(left, cells, right):
    prev = [left] + cells[:-1]
    nxt = cells[1:] + [right]
    return [((a + 2 * b + c) ^ (b >> 1)) & 255 for a, b, c in zip(prev, cells, nxt)]


def serial_run(n, steps):
    g = init_grid(n)
    for _ in range(steps):
        g = step_slice(g[-1], g, g[0])
    return g


def grid_digest(g):
    return hashlib.sha256(bytes(g)).hexdigest()


def _slice_task(args):
    left, cells, right = args
    return os.getpid(), step_slice(left, cells, right)


def _warm(i):
    time.sleep(0.05)
    return os.getpid()


def run_ipc(p, n, steps):
    b = meas_begin()
    g = init_grid(n)
    bnd = [((w * n) // p, ((w + 1) * n) // p) for w in range(p)]
    pool = mp.Pool(p)
    pool.map(_warm, range(p), chunksize=1)
    serial_parent = 0.0
    pids = set()
    for _ in range(steps):
        s0 = time.perf_counter()
        tasks = [(g[(lo - 1) % n], g[lo:hi], g[hi % n]) for lo, hi in bnd]
        s1 = time.perf_counter()
        out = pool.map(_slice_task, tasks, chunksize=1)
        s2 = time.perf_counter()
        g = []
        for pid, part in out:
            pids.add(pid)
            g.extend(part)
        s3 = time.perf_counter()
        serial_parent += (s1 - s0) + (s3 - s2)
    dg = grid_digest(g)
    pool.close()
    pool.join()
    m = meas_end(b)
    return m, dg, sorted(pids), {"t_parent_serial": serial_parent}


def calibrate(logs, target, steps):
    n0 = 400_000
    t0 = time.perf_counter()
    serial_run(n0, 10)
    c = (time.perf_counter() - t0) / (10 * n0)
    n = int(target / (steps * c)) // 64 * 64
    t0 = time.perf_counter()                       # refine at the real size
    serial_run(n, 4)
    c = (time.perf_counter() - t0) / (4 * n)
    n = int(target / (steps * c)) // 64 * 64
    print(f"[calib] grid N={n:,} cells, {steps} steps (expected T1 ~ {n*steps*c:.0f}s)", flush=True)
    calib_save(logs, "grid", {"n": n, "steps": steps})
    return {"n": n, "steps": steps}


def main():
    ap = base_parser("Task 2: stencil with Pool.map serialization")
    args = ap.parse_args()
    logs, path = prepare_logs(args, "task2.jsonl")
    steps = 40 if args.smoke else STEPS
    target = args.target or (3.0 if args.smoke else T1_TARGET)
    cal = (None if args.recalibrate else calib_load(logs, "grid")) or calibrate(logs, target, steps)
    n, steps = cal["n"], cal["steps"]
    wl = f"n={n},steps={steps}"
    for trial in range(1, TRIALS + 1):
        t1 = None
        for p in PS:
            if p == 1:
                b = meas_begin()
                dg = grid_digest(serial_run(n, steps))
                m = meas_end(b)
                pids, extra, mode = [os.getpid()], None, "baseline"
                t1 = m["t_wall"]
            else:
                m, dg, pids, extra = run_ipc(p, n, steps)
                mode = "ipc"
            rec = make_record(task=TASK, mode=mode, p=p, trial=trial, kind="trial", workload=wl, m=m,
                              digest=dg, worker_pids=pids, t1_ref=t1,
                              params={"n": n, "steps": steps}, smoke=args.smoke, extra=extra)
            append_jsonl(path, rec)
            print(f"[task2] trial {trial} {mode:8s} p={p}: {fmt(rec)}", flush=True)
    print(f"[task2] done -> {path}\nNow commit:  git add logs && git commit -m 'Task 2 logs'")


if __name__ == "__main__":
    main()
