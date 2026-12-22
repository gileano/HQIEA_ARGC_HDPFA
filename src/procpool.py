"""
Persistent worker processes for parallel decode + evaluation of one QIEA batch.

theta and F live in shared memory and workers are woken through pipes, so a call costs
two small messages per worker and no array pickling. This is close to the cheapest
process-based scheme Python offers, so measured overheads are not an artefact of a
naive Pool.map.
"""
import multiprocessing as mp
from multiprocessing import shared_memory

import numpy as np


def _worker(conn, name_t, name_f, H, n, inst_data, backend, cpu):
    import os

    import fast
    from problem import CVRPInstance, CVRPProblem

    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
    st, sf = shared_memory.SharedMemory(name=name_t), shared_memory.SharedMemory(name=name_f)
    theta = np.ndarray((H, n), buffer=st.buf)
    F = np.ndarray((H, 5), buffer=sf.buf)
    problem = CVRPProblem(CVRPInstance(inst_data), backend=backend)
    while True:
        msg = conn.recv()
        if msg is None:
            break
        a, b = msg
        out = {}
        if backend == "python":
            X = np.array([np.argsort(t, kind="stable") for t in theta[a:b]])
        else:
            X = fast.decode_batch(theta[a:b])
        problem._evaluate(X, out)
        F[a:b] = out["F"]
        conn.send(True)
    del theta, F
    st.close(), sf.close()


class ProcessEvaluator:
    def __init__(self, inst_data, H, n, workers, backend="numba", cpus=None):
        ctx = mp.get_context("spawn")
        self.st = shared_memory.SharedMemory(create=True, size=H * n * 8)
        self.sf = shared_memory.SharedMemory(create=True, size=H * 5 * 8)
        self.theta = np.ndarray((H, n), buffer=self.st.buf)
        self.F = np.ndarray((H, 5), buffer=self.sf.buf)
        self.conns, self.procs = [], []
        for w in range(workers):
            a, b = ctx.Pipe()
            cpu = None if cpus is None else cpus[w]
            p = ctx.Process(target=_worker, daemon=True,
                            args=(b, self.st.name, self.sf.name, H, n, inst_data, backend, cpu))
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        self.theta[:] = 0.5
        self(self.theta.copy())  # wait for start-up and JIT load

    def __call__(self, theta):
        m = len(theta)
        self.theta[:m] = theta
        edges = np.linspace(0, m, len(self.conns) + 1).astype(int)
        used = [(c, int(a), int(b)) for c, a, b in zip(self.conns, edges[:-1], edges[1:]) if b > a]
        for c, a, b in used:
            c.send((a, b))
        for c, _, _ in used:
            c.recv()
        return self.F[:m].copy()

    def close(self):
        for c in self.conns:
            c.send(None)
        for p in self.procs:
            p.join()
        del self.theta, self.F
        for s in (self.st, self.sf):
            s.close()
            s.unlink()
