#!/usr/bin/env python3
"""Task 4 - Iso-work all-pairs N-body, N(p) = round(sqrt(p) * N1), 25 timesteps.

Variant 'ipc': Pool.map serializes the full coordinate arrays every timestep.
Variant 'shm': persistent workers share positions via SharedMemory + Barrier(p).
Both use the exact same floating-point operations, so output hashes must match.
Pure standard library.
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import random
import resource
import sys
import time
import traceback
from array import array
from multiprocessing import shared_memory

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


TASK = "task4"
STEPS = 25
DT = 0.01
EPS2 = 1e-3
T1_TARGET = 160.0
SQRT = math.sqrt


def init_state(n):
    rng = random.Random(0xC0FFEE ^ n)     # machine independent => reproducible hashes
    xs = array("d", (rng.uniform(-1, 1) for _ in range(n)))
    ys = array("d", (rng.uniform(-1, 1) for _ in range(n)))
    zs = array("d", (rng.uniform(-1, 1) for _ in range(n)))
    vx = array("d", (rng.uniform(-0.1, 0.1) for _ in range(n)))
    vy = array("d", (rng.uniform(-0.1, 0.1) for _ in range(n)))
    vz = array("d", (rng.uniform(-0.1, 0.1) for _ in range(n)))
    ms = array("d", (rng.uniform(0.5, 1.5) for _ in range(n)))
    return xs, ys, zs, vx, vy, vz, ms


def slice_bounds(n, p, w):
    return (w * n) // p, ((w + 1) * n) // p


def accel_range(xs, ys, zs, ms, lo, hi):
    ax, ay, az = array("d"), array("d"), array("d")
    for i in range(lo, hi):
        xi, yi, zi = xs[i], ys[i], zs[i]
        sx = sy = sz = 0.0
        for xj, yj, zj, mj in zip(xs, ys, zs, ms):
            dx = xj - xi
            dy = yj - yi
            dz = zj - zi
            r2 = dx * dx + dy * dy + dz * dz + EPS2
            f = mj / (r2 * SQRT(r2))
            sx += dx * f
            sy += dy * f
            sz += dz * f
        ax.append(sx)
        ay.append(sy)
        az.append(sz)
    return ax, ay, az


def integrate(xs, ys, zs, vx, vy, vz, ax, ay, az, lo):
    """Symplectic Euler on slice starting at global index lo (v-arrays indexed globally)."""
    for k in range(len(ax)):
        i = lo + k
        vx[i] += ax[k] * DT
        vy[i] += ay[k] * DT
        vz[i] += az[k] * DT
        xs[i] += vx[i] * DT
        ys[i] += vy[i] * DT
        zs[i] += vz[i] * DT


def state_digest(xs, ys, zs):
    h = hashlib.sha256()
    h.update(xs)
    h.update(ys)
    h.update(zs)
    return h.hexdigest()


# ------------------------------- variant (a): Pool.map -------------------------------
_MS = None


def _pool_init(ms):
    global _MS
    _MS = ms


def _pool_task(args):
    xs, ys, zs, lo, hi = args
    t0 = time.perf_counter_ns()
    ax, ay, az = accel_range(xs, ys, zs, _MS, lo, hi)
    return ax, ay, az, os.getpid(), (time.perf_counter_ns() - t0) / 1e9, rusage_snapshot()


def run_ipc(p, n, steps):
    ru_s0, ru_c0 = rusage_snapshot(), rusage_snapshot(resource.RUSAGE_CHILDREN)
    t_start = time.perf_counter_ns()
    xs, ys, zs, vx, vy, vz, ms = init_state(n)
    pool = mp.Pool(p, initializer=_pool_init, initargs=(ms,))
    pool.map(_warm, range(p), chunksize=1)
    a = time.perf_counter()
    t_setup = a - t_start / 1e9
    bounds = [slice_bounds(n, p, w) for w in range(p)]
    t_parent_serial = 0.0
    pids, ru_last, comp = set(), {}, [0.0] * p
    for _ in range(steps):
        out = pool.map(_pool_task, [(xs, ys, zs, lo, hi) for lo, hi in bounds], chunksize=1)
        s0 = time.perf_counter()
        for w, (ax, ay, az, pid, tc, ru) in enumerate(out):
            integrate(xs, ys, zs, vx, vy, vz, ax, ay, az, bounds[w][0])
            pids.add(pid)
            ru_last[pid] = ru
            comp[w] += tc
        t_parent_serial += time.perf_counter() - s0
    b = time.perf_counter()
    digest = state_digest(xs, ys, zs)
    c = time.perf_counter()
    pool.close()
    pool.join()
    d = time.perf_counter()
    t_end = time.perf_counter_ns()
    phases = {"t_setup": t_setup, "t_parallel": b - a, "t_reduce": c - b, "t_teardown": d - c}
    return phases, t_start, t_end, digest, sorted(pids), list(ru_last.values()), \
        rusage_delta(ru_s0, rusage_snapshot()), \
        rusage_delta(ru_c0, rusage_snapshot(resource.RUSAGE_CHILDREN)), \
        {"t_parent_serial_integrate": t_parent_serial, "t_compute_per_worker": comp}


def _warm(i):
    time.sleep(0.05)
    return os.getpid()


# ------------------------------- variant (b): SharedMemory -------------------------------
def _attach(name):
    try:
        return shared_memory.SharedMemory(name=name, track=False)   # py>=3.13
    except TypeError:
        return shared_memory.SharedMemory(name=name)


def _shm_worker(w, p, n, steps, shm_name, barrier, go, q):
    try:
        shm = _attach(shm_name)
        buf = shm.buf.cast("B").cast("d")
        xs0, ys0, zs0, vx, vy, vz, ms = init_state(n)
        lo, hi = slice_bounds(n, p, w)
        q.put(("ready", w, os.getpid()))
        go.wait()
        t0 = time.perf_counter_ns()
        for _ in range(steps):
            xs, ys, zs = array("d"), array("d"), array("d")
            xs.frombytes(shm.buf[0:8 * n])
            ys.frombytes(shm.buf[8 * n:16 * n])
            zs.frombytes(shm.buf[16 * n:24 * n])
            ax, ay, az = accel_range(xs, ys, zs, ms, lo, hi)
            barrier.wait(600)          # everyone finished reading old positions
            integrate(xs, ys, zs, vx, vy, vz, ax, ay, az, lo)
            for k in range(hi - lo):   # publish own slice
                i = lo + k
                buf[i] = xs[i]
                buf[n + i] = ys[i]
                buf[2 * n + i] = zs[i]
            barrier.wait(600)          # everyone published new positions
        q.put(("done", w, os.getpid(), (time.perf_counter_ns() - t0) / 1e9, rusage_snapshot()))
        buf.release()
        shm.close()
    except BaseException:
        q.put(("error", w, traceback.format_exc()))
        try:
            barrier.abort()
        except Exception:
            pass


def run_shm(p, n, steps):
    ru_s0, ru_c0 = rusage_snapshot(), rusage_snapshot(resource.RUSAGE_CHILDREN)
    t_start = time.perf_counter_ns()
    xs, ys, zs, *_ = init_state(n)
    shm = shared_memory.SharedMemory(create=True, size=24 * n)
    buf = shm.buf.cast("B").cast("d")
    for i in range(n):
        buf[i], buf[n + i], buf[2 * n + i] = xs[i], ys[i], zs[i]
    barrier, go, q = mp.Barrier(p), mp.Event(), mp.Queue()
    procs = [mp.Process(target=_shm_worker, args=(w, p, n, steps, shm.name, barrier, go, q))
             for w in range(p)]
    for pr in procs:
        pr.start()
    pids, ru, comp = {}, {}, {}

    def collect(kind, count):
        got = 0
        while got < count:
            msg = q.get(timeout=3600)
            if msg[0] == "error":
                go.set()
                raise RuntimeError(f"worker {msg[1]} failed:\n{msg[2]}")
            if msg[0] == kind:
                got += 1
                pids[msg[1]] = msg[2]
                if kind == "done":
                    comp[msg[1]], ru[msg[1]] = msg[3], msg[4]
    try:
        collect("ready", p)
        a = time.perf_counter()
        t_setup = a - t_start / 1e9
        go.set()
        collect("done", p)
        b = time.perf_counter()
        fx = array("d")
        fx.frombytes(shm.buf[0:8 * n])
        fy = array("d")
        fy.frombytes(shm.buf[8 * n:16 * n])
        fz = array("d")
        fz.frombytes(shm.buf[16 * n:24 * n])
        digest = state_digest(fx, fy, fz)
        c = time.perf_counter()
        for pr in procs:
            pr.join()
        d = time.perf_counter()
    finally:
        for pr in procs:
            if pr.is_alive():
                pr.terminate()
        buf.release()
        shm.close()
        shm.unlink()
    t_end = time.perf_counter_ns()
    phases = {"t_setup": t_setup, "t_parallel": b - a, "t_reduce": c - b, "t_teardown": d - c}
    return phases, t_start, t_end, digest, [pids[w] for w in range(p)], \
        [ru[w] for w in range(p)], rusage_delta(ru_s0, rusage_snapshot()), \
        rusage_delta(ru_c0, rusage_snapshot(resource.RUSAGE_CHILDREN)), \
        {"t_compute_per_worker": [comp[w] for w in range(p)]}


def run_trial(variant, p, n1, steps, trial, baseline, smoke):
    n = int(round(math.sqrt(p) * n1))
    fn = run_ipc if variant == "ipc" else run_shm
    phases, t0, t1, digest, pids, wru, ru_s, ru_c, extra = fn(p, n, steps)
    extra["pairwise_interactions_per_step"] = n * n
    return build_record(
        task=TASK, variant=variant, kind="trial", p=p, trial=trial, w_rel=(n * n) / (n1 * n1),
        phases=phases, t_start_ns=t0, t_end_ns=t1, parent_pid=os.getpid(), worker_pids=pids,
        worker_ru=wru, ru_self=ru_s, ru_children=ru_c, digest=digest, baseline=baseline,
        smoke=smoke, params={"n1": n1, "n": n, "steps": steps}, extra=extra)


def calibrate(logs, target, steps):
    n0 = 600
    xs, ys, zs, vx, vy, vz, ms = init_state(n0)
    t0 = time.perf_counter()
    accel_range(xs, ys, zs, ms, 0, n0)
    c = (time.perf_counter() - t0) / (n0 * n0)          # sec per pair
    n1 = int(math.sqrt(target / (steps * c)))
    xs, ys, zs, vx, vy, vz, ms = init_state(n1)          # refine with 1 real step
    t0 = time.perf_counter()
    accel_range(xs, ys, zs, ms, 0, n1)
    t = time.perf_counter() - t0
    n1 = int(n1 * math.sqrt(target / (steps * t)))
    print(f"[calib] N1={n1} (N at p=8 = {int(round(math.sqrt(8)*n1))})", flush=True)
    calib_save(logs, TASK, n1)
    return n1


def main():
    ap = base_parser("Task 4: N-body weak scaling, IPC vs SharedMemory")
    args = ap.parse_args()
    logs, path = prepare_logs(args, "task4.jsonl")
    steps = STEPS
    target = args.target or (1.5 if args.smoke else T1_TARGET)
    n1 = calib_load(logs, TASK, args.recalibrate) or calibrate(logs, target, steps)
    baselines = {}
    for p in PS:
        digests = {}
        for variant in ("ipc", "shm"):
            rec = run_trial(variant, p, n1, steps, 1, baselines.get(variant), args.smoke)
            if p == 1:
                baselines[variant] = rec["t_total"]
                rec["e_weak"] = 1.0
            digests[variant] = rec["digest_sha256"]
            append_jsonl(path, rec)
            print(f"[task4] {variant} p={p} N={rec['params']['n']}: Tp={rec['t_total']:.1f}s "
                  f"alpha={rec['alpha_p']:.4f} E={rec['e_weak']:.3f} S={rec['s_scaled']:.2f}", flush=True)
        print(f"[task4] p={p} hashes {'MATCH' if digests['ipc'] == digests['shm'] else '*** MISMATCH ***'}",
              flush=True)
    print(f"[task4] done -> {path}\nNow commit:  git add logs && git commit -m 'Task 4 logs'")


if __name__ == "__main__":
    main()
