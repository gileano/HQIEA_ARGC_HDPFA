"""
End-to-end wall-clock time of one full QIEA run (63,000 evaluations) against worker count.
Run on an otherwise idle machine. Configurations:
  python-serial   original interpreted loops
  python-procs    compiled selection/replacement, interpreted decode+evaluation in processes
  numba-threads   everything compiled, Numba threads over decode+evaluation
  numba-procs     everything compiled, worker processes over decode+evaluation
Workers are pinned: P-cores first (one thread each), then E-cores, then the P-cores'
second hardware threads. Every repetition uses the same seed, so the work is identical.
Usage: python exp_scaling.py intra | throughput
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
ORDER = [0, 2, 4, 6, 8, 10] + list(range(12, 20)) + [1, 3, 5, 7, 9, 11]
import json, subprocess, time
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"
DATA = Path(__file__).resolve().parent.parent / "data" / "processed"
INST = ["A-n32-k5", "route2_199", "route1_334"]


def child(mode, name, w, reps, cpus):
    """One configuration in a fresh process, so thread-pool size and pinning are clean."""
    os.sched_setaffinity(0, set(cpus))
    os.environ["NUMBA_NUM_THREADS"] = str(max(1, w if mode == "numba-threads" else 1))
    import numpy as np
    from problem import CVRPInstance, CVRPProblem
    from qiea import QIEA
    data = json.load(open(DATA / f"{name}.json"))
    inst = CVRPInstance(data)
    pool, kw, backend = None, {}, "numba"
    if mode == "python-serial":
        backend, kw = "python", dict(engine="python")
    elif mode == "numba-threads" and w > 1:
        backend, kw = "threads", dict(threads=w)
    elif mode.endswith("procs"):
        from procpool import ProcessEvaluator
        # the parent sleeps while workers run, so it shares the first worker's core
        pool = ProcessEvaluator(data, 126, inst.n - 1, w, "python" if mode[0] == "p" else "numba", cpus)
        os.sched_setaffinity(0, {cpus[0]})
        kw = dict(evaluator=pool)
    P = CVRPProblem(inst, backend)
    QIEA(P, seed=1, **kw).run(5)  # warm-up: JIT cache, caches, clocks
    ts = []
    for _ in range(reps):
        a = QIEA(P, seed=1, **kw)
        spent = [0.0]
        ev = a.evaluate_population
        def timed(x):
            t = time.perf_counter(); r = ev(x); spent[0] += time.perf_counter() - t
            return r
        a.evaluate_population = timed
        t = time.perf_counter(); res = a.run(max_evals=63000); ts.append((time.perf_counter() - t, spent[0]))
    if pool:
        pool.close()
    print(json.dumps(dict(mode=mode, instance=name, workers=w, times=[x[0] for x in ts],
                          eval_times=[x[1] for x in ts], hvkey=float(res.F.sum()))))


def launch(mode, name, w, reps, cpus):
    r = subprocess.run([sys.executable, __file__, "child", mode, name, str(w), str(reps), ",".join(map(str, cpus))],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def intra():
    out = []
    for name in INST:
        out.append(launch("python-serial", name, 1, 3, ORDER[:1]))
        for w in (1, 2, 4, 6, 10, 14, 20):
            out.append(launch("numba-threads", name, w, 7, ORDER[:w]))
            out.append(launch("numba-procs", name, w, 5, ORDER[:w]))
            out.append(launch("python-procs", name, w, 3, ORDER[:w]))
        for r in out[-22:]:
            t = sorted(r["times"]); print(name, r["mode"], r["workers"], f"{t[len(t)//2]:.3f}s", flush=True)
        assert len({r["hvkey"] for r in out if r["instance"] == name}) == 1, "results differ"
    json.dump(out, open(RES / "rev_scaling_intra.json", "w"))


def throughput():
    """w independent serial runs at once, one per pinned core: total runs per second."""
    out = []
    for name in INST:
        for w in (1, 2, 4, 6, 10, 14, 20):
            ps = [subprocess.Popen([sys.executable, __file__, "child", "numba-threads", name, "1", "12", str(c)],
                                   stdout=subprocess.PIPE, text=True) for c in ORDER[:w]]
            med = []
            for p in ps:
                t = sorted(json.loads(p.communicate()[0].strip().splitlines()[-1])["times"][1:-1])
                med.append(t[len(t) // 2])
            rate = sum(1 / m for m in med)
            out.append(dict(instance=name, workers=w, rate=rate, per_core=med))
            print(name, w, f"{rate:.2f} runs/s  speedup {rate / out[-1 if w == 1 else [i for i, o in enumerate(out) if o['instance'] == name][0]]['rate']:.2f}", flush=True)
    json.dump(out, open(RES / "rev_scaling_throughput.json", "w"))


if __name__ == "__main__":
    if sys.argv[1] == "child":
        child(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), [int(c) for c in sys.argv[6].split(",")])
    else:
        {"intra": intra, "throughput": throughput}[sys.argv[1]]()
