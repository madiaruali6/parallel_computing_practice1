#!/usr/bin/env python3
"""Task 3 - Task 2 re-architected with zero-copy SharedMemory double buffering + Barrier(p).

Buffers A and B live in one SharedMemory block. Step k: read buffer k%2, write buffer (k+1)%2,
Barrier(p), swap. Same arithmetic as Task 2 (imports step_slice), so the final SHA-256 must be
bit-identical to Task 2. Pure standard library.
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
import traceback
from multiprocessing import shared_memory

from task2_ipc import init_grid, serial_run, step_slice, grid_digest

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


TASK = "task3"
TRIALS = 3
PS = (1, 2, 4, 8)


def _attach(name):
    try:
        return shared_memory.SharedMemory(name=name, track=False)      # Python >= 3.13
    except TypeError:
        shm = shared_memory.SharedMemory(name=name)
        try:                                                           # avoid tracker double-unlink
            from multiprocessing import resource_tracker
            resource_tracker.unregister(shm._name, "shared_memory")
        except Exception:
            pass
        return shm


def _worker(w, p, n, steps, name, barrier, go, q):
    try:
        shm = _attach(name)
        mv = shm.buf
        lo, hi = (w * n) // p, ((w + 1) * n) // p
        q.put(("ready", w, os.getpid()))
        go.wait()
        t_comp = t_bar = 0.0
        c0 = time.process_time_ns()
        for k in range(steps):
            src, dst = (k % 2) * n, ((k + 1) % 2) * n
            a = time.perf_counter()
            cells = list(mv[src + lo:src + hi])
            new = step_slice(mv[src + (lo - 1) % n], cells, mv[src + hi % n])
            mv[dst + lo:dst + hi] = bytes(new)
            b = time.perf_counter()
            barrier.wait(900)
            t_bar += time.perf_counter() - b
            t_comp += b - a
        q.put(("done", w, os.getpid(), t_comp, t_bar, (time.process_time_ns() - c0) / 1e9,
               rusage_snapshot()))
        mv.release()
        shm.close()
    except BaseException:
        q.put(("error", w, traceback.format_exc()))
        try:
            barrier.abort()
        except Exception:
            pass


def run_shm(p, n, steps):
    b = meas_begin()
    shm = shared_memory.SharedMemory(create=True, size=2 * n)
    mv = shm.buf
    mv[0:n] = bytes(init_grid(n))
    barrier, go, q = mp.Barrier(p), mp.Event(), mp.Queue()
    procs = [mp.Process(target=_worker, args=(w, p, n, steps, shm.name, barrier, go, q))
             for w in range(p)]
    for pr in procs:
        pr.start()
    pids, stats = {}, {}

    def collect(kind):
        got = 0
        while got < p:
            msg = q.get(timeout=7200)
            if msg[0] == "error":
                go.set()
                raise RuntimeError(f"worker {msg[1]} failed:\n{msg[2]}")
            if msg[0] == kind:
                got += 1
                pids[msg[1]] = msg[2]
                if kind == "done":
                    stats[msg[1]] = {"t_compute": msg[3], "t_barrier": msg[4],
                                     "cpu_s": msg[5], "rusage": msg[6]}
    try:
        collect("ready")
        t_go = time.perf_counter()
        go.set()
        collect("done")
        t_par = time.perf_counter() - t_go
        final = bytes(mv[(steps % 2) * n:(steps % 2) * n + n])
        dg = hashlib.sha256(final).hexdigest()
        for pr in procs:
            pr.join()
    finally:
        for pr in procs:
            if pr.is_alive():
                pr.terminate()
        mv.release()
        shm.close()
        shm.unlink()
    m = meas_end(b)
    extra = {"t_parallel_phase": t_par,
             "worker_stats": [stats[w] for w in range(p)],
             "barrier_wait_fraction": sum(s["t_barrier"] for s in stats.values()) /
                                      max(sum(s["t_compute"] + s["t_barrier"] for s in stats.values()), 1e-9)}
    return m, dg, [pids[w] for w in range(p)], extra


def mean(xs):
    return sum(xs) / len(xs)


def compare_with_task2(logs, wl, recs3):
    p2 = os.path.join(logs, "task2.jsonl")
    if not os.path.exists(p2):
        print("[task3] logs/task2.jsonl not found - cannot compare with Task 2")
        return
    r2 = [json.loads(x) for x in open(p2) if x.strip()]
    r2 = [r for r in r2 if r["kind"] == "trial" and r["workload"] == wl]
    bad = [r["digest_sha256"] for r in recs3 if r["digest_sha256"] not in {x["digest_sha256"] for x in r2}]
    print("\n[task3] Hash parity with Task 2: " + ("BIT-FOR-BIT MATCH" if not bad else "*** MISMATCH ***"))
    print("\n  Karp-Flatt e(p): Task 2 (Queue/Pool.map IPC)  vs  Task 3 (SharedMemory + Barrier)")
    print("  +----+--------------+--------------+")
    print("  |  p |  e(p) task2  |  e(p) task3  |")
    print("  +----+--------------+--------------+")
    for p in (2, 4, 8):
        a = [r["karp_flatt"] for r in r2 if r["p"] == p]
        c = [r["karp_flatt"] for r in recs3 if r["p"] == p]
        if a and c:
            print(f"  | {p:2d} | {mean(a):12.4f} | {mean(c):12.4f} |")
    print("  +----+--------------+--------------+")


def main():
    ap = base_parser("Task 3: SharedMemory + Barrier")
    args = ap.parse_args()
    logs, path = prepare_logs(args, "task3.jsonl")
    cal = calib_load(logs, "grid")
    if not cal:
        sys.exit("No Task 2 calibration found in the logs dir. Run task2_ipc.py first (same N is required).")
    n, steps = cal["n"], cal["steps"]
    wl = f"n={n},steps={steps}"
    recs = []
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
                m, dg, pids, extra = run_shm(p, n, steps)
                mode = "shm"
            rec = make_record(task=TASK, mode=mode, p=p, trial=trial, kind="trial", workload=wl, m=m,
                              digest=dg, worker_pids=pids, t1_ref=t1,
                              params={"n": n, "steps": steps}, smoke=args.smoke, extra=extra)
            append_jsonl(path, rec)
            recs.append(rec)
            bw = f" barrier_wait={rec['barrier_wait_fraction']:.1%}" if mode == "shm" else ""
            print(f"[task3] trial {trial} {mode:8s} p={p}: {fmt(rec)}{bw}", flush=True)
    compare_with_task2(logs, wl, [r for r in recs])
    print(f"\n[task3] done -> {path}\nNow commit:  git add logs && git commit -m 'Task 3 logs'")


if __name__ == "__main__":
    main()
