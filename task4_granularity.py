#!/usr/bin/env python3
"""Task 4 - Skewed (heavy-tailed) Mandelbrot workload; static vs medium vs fine chunking.

M = W*H pixels of an asymmetric region of the complex plane (row-major, top row first), cost = escape
iterations (max_iter for interior pixels, a few iterations far outside). Pool.map with chunksize
M//p (static), M//(8p) (medium), 1 (fine). Pure standard library.
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import resource
import subprocess
import sys
import time
from array import array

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


TASK = "task4"
W = 512
X0, X1, Y0, Y1 = -1.6, 0.4, 0.0, 1.1       # asymmetric region; set interior near y=0, empty above
MAX_ITER = 20000
T1_TARGET = 240.0
ROUNDS = 2
_P = (W, 1, MAX_ITER)                        # (W, H, max_iter), set per process
_slot = 0
_busy = None


def escape(cr, ci, max_iter):
    zr = zi = 0.0
    for n in range(max_iter):
        zr2 = zr * zr
        zi2 = zi * zi
        if zr2 + zi2 > 4.0:
            return n
        zi = 2.0 * zr * zi + ci
        zr = zr2 - zi2 + cr
    return max_iter


def item(k):
    w, h, mi = _P
    row, col = divmod(k, w)
    return escape(X0 + (X1 - X0) * (col + 0.5) / w, Y1 - (Y1 - Y0) * (row + 0.5) / h, mi)


def _init(params, counter, busy, pids):
    global _P, _slot, _busy
    _P, _busy = params, busy
    with counter.get_lock():
        _slot = counter.value
        counter.value += 1
    pids[_slot] = os.getpid()


def pool_item(k):
    t0 = time.perf_counter()
    v = item(k)
    _busy[_slot] += time.perf_counter() - t0
    return v


def digest_of(res):
    return hashlib.sha256(array("I", res).tobytes()).hexdigest()


def run_baseline(h):
    global _P
    _P = (W, h, MAX_ITER)
    b = meas_begin()
    res = [item(k) for k in range(W * h)]
    m = meas_end(b)
    return m, digest_of(res), [os.getpid()]


def run_pool(p, h, chunk):
    m_items = W * h
    params = (W, h, MAX_ITER)
    counter = mp.Value("i", 0)
    busy = mp.Array("d", p, lock=False)
    pids = mp.Array("l", p, lock=False)
    b = meas_begin()
    pool = mp.Pool(p, initializer=_init, initargs=(params, counter, busy, pids))
    res = pool.map(pool_item, range(m_items), chunksize=chunk)
    dg = digest_of(res)
    pool.close()
    pool.join()
    m = meas_end(b)
    bl = list(busy)
    mean_b = sum(bl) / p
    extra = {"worker_busy_s": bl, "load_imbalance_max_over_mean": (max(bl) / mean_b) if mean_b else None,
             "chunksize": chunk, "n_chunks": -(-m_items // chunk)}
    return m, dg, sorted(pids), extra


def calibrate(logs, target):
    """Estimate mean escape cost on a uniform 96x48 sample of the region, then pick H."""
    t0 = time.perf_counter()
    tot = 0
    sw, sh = 96, 48
    for j in range(sh):
        for i in range(sw):
            tot += escape(X0 + (X1 - X0) * (i + 0.5) / sw, Y1 - (Y1 - Y0) * (j + 0.5) / sh, MAX_ITER)
    dt = time.perf_counter() - t0
    per_item = dt / (sw * sh) + 0.4e-6                 # + per-call overhead
    h = max(1, int(round(target / per_item / W)))
    print(f"[calib] mean {tot/(sw*sh):.0f} iters/pixel, ~{per_item*1e3:.2f} ms/pixel -> "
          f"H={h}, M={W*h:,} pixels (expected T1 ~ {W*h*per_item:.0f}s)", flush=True)
    calib_save(logs, "mandel", {"h": h})
    return {"h": h}


def main():
    global MAX_ITER
    ap = base_parser("Task 4: granularity / load imbalance")
    args = ap.parse_args()
    logs, path = prepare_logs(args, "task4.jsonl")
    if args.smoke:
        MAX_ITER = 2000
    target = args.target or (3.0 if args.smoke else T1_TARGET)
    cal = (None if args.recalibrate else calib_load(logs, "mandel")) or calibrate(logs, target)
    h = cal["h"]
    mpix = W * h
    wl = f"w={W},h={h},max_iter={MAX_ITER}"
    regimes = {"static": lambda p: mpix // p, "medium": lambda p: mpix // (8 * p), "fine": lambda p: 1}
    for rnd in range(1, ROUNDS + 1):
        m, dg0, pids = run_baseline(h)
        t1 = m["t_wall"]
        rec = make_record(task=TASK, mode="baseline", p=1, trial=rnd, kind="trial", workload=wl, m=m,
                          digest=dg0, worker_pids=pids, t1_ref=t1, params={"h": h, "m": mpix},
                          smoke=args.smoke)
        append_jsonl(path, rec)
        print(f"[task4] round {rnd} baseline p=1: {fmt(rec)}", flush=True)
        for p in (4, 8):
            for name, cs in regimes.items():
                m, dg, pids, extra = run_pool(p, h, cs(p))
                rec = make_record(task=TASK, mode=name, p=p, trial=rnd, kind="trial", workload=wl, m=m,
                                  digest=dg, worker_pids=pids, t1_ref=t1,
                                  params={"h": h, "m": mpix}, smoke=args.smoke, extra=extra)
                append_jsonl(path, rec)
                print(f"[task4] round {rnd} {name:6s} p={p} chunk={extra['chunksize']:>7}: {fmt(rec)} "
                      f"imbalance={extra['load_imbalance_max_over_mean']:.2f}"
                      f"{'' if dg == dg0 else '  *** HASH MISMATCH ***'}", flush=True)
    print(f"[task4] done -> {path}\nNow commit:  git add logs && git commit -m 'Task 4 logs'")


if __name__ == "__main__":
    main()
