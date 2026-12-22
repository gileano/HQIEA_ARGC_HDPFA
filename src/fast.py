"""
Compiled (Numba) kernels for the CVRP evaluator and the QIEA inner loops.

Every kernel mirrors an interpreted counterpart in problem.py / qiea.py operation by
operation (same summation order, no fastmath), so both engines give bit-identical
results for the same seed; src/exp_equivalence.py checks this. `*_par` kernels split
the batch over Numba threads with prange. All random numbers are drawn by the caller,
so the thread count cannot change a result either.
"""
import numpy as np
from numba import njit, prange


@njit(cache=True)
def _pairwise_sum(a, n):
    """numpy's pairwise summation for n <= 128, so f5 matches np.std to the last bit."""
    if n < 8:
        s = 0.0
        for i in range(n):
            s += a[i]
        return s
    r = a[:8].copy()
    i = 8
    while i < n - (n % 8):
        for k in range(8):
            r[k] += a[i + k]
        i += 8
    s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
    while i < n:
        s += a[i]
        i += 1
    return s


@njit(cache=True)
def _std(a, n):
    mean = _pairwise_sum(a, n) / n
    b = np.empty(n)
    for i in range(n):
        b[i] = (a[i] - mean) * (a[i] - mean)
    return np.sqrt(_pairwise_sum(b, n) / n)


@njit(cache=True)
def eval_one(perm, out, cust, depot, demand, cap, dist, time, cost, p, arrival_load):
    """p = (fixed_cost_per_vehicle, emission_per_km, emission_per_hour, emission_load)."""
    n = len(perm)
    T = np.empty(n)
    td = tt = tc = te = 0.0
    k = 0
    i = 0
    while i < n:
        load = 0.0
        rd = rt = rc = re = 0.0
        a = depot
        first = True
        while True:
            if i < n:
                c = cust[perm[i]]
                stop = (not first) and load + demand[c] > cap
            else:
                stop = True
            b = depot if stop else c
            d = dist[a, b]
            t = time[a, b]
            rd += d
            rt += t
            rc += cost[a, b]
            after = load if stop else load + demand[b]
            carried = after if arrival_load else load
            re += p[1] * d + p[2] * t + p[3] * d * carried
            load = after
            if stop:
                break
            a = b
            first = False
            i += 1
        td += rd
        tt += rt
        tc += rc
        te += re
        T[k] = rt
        k += 1
    out[0] = td
    out[1] = tt
    out[2] = tc + p[0] * k
    out[3] = te
    out[4] = _std(T, k) if k > 1 else 0.0


@njit(cache=True)
def eval_batch(X, cust, depot, demand, cap, dist, time, cost, p, arrival_load):
    F = np.empty((len(X), 5))
    for i in range(len(X)):
        eval_one(X[i], F[i], cust, depot, demand, cap, dist, time, cost, p, arrival_load)
    return F


@njit(cache=True, parallel=True)
def eval_batch_par(X, cust, depot, demand, cap, dist, time, cost, p, arrival_load):
    F = np.empty((len(X), 5))
    for i in prange(len(X)):
        eval_one(X[i], F[i], cust, depot, demand, cap, dist, time, cost, p, arrival_load)
    return F


@njit(cache=True)
def decode_batch(theta):
    X = np.empty(theta.shape, dtype=np.int64)
    for i in range(len(theta)):
        X[i] = np.argsort(theta[i], kind="mergesort")
    return X


@njit(cache=True, parallel=True)
def decode_batch_par(theta):
    X = np.empty(theta.shape, dtype=np.int64)
    for i in prange(len(theta)):
        X[i] = np.argsort(theta[i], kind="mergesort")
    return X


@njit(cache=True)
def tcheb(f, w, z, s):
    m = -np.inf
    for k in range(len(f)):
        v = max(w[k], 1e-6) * (abs(f[k] - z[k]) / s[k])
        if v > m:
            m = v
    return m


@njit(cache=True)
def guides(F, W, nbrs, z, s):
    g = np.empty(len(W), dtype=np.int64)
    for i in range(len(W)):
        best = np.inf
        for j in nbrs[i]:
            v = tcheb(F[j], W[i], z, s)
            if v < best:
                best = v
                g[i] = j
    return g


@njit(cache=True)
def replace(S, F, S_new, F_new, W, nbrs, z, s):
    """Sequential neighborhood replacement (S: solutions, one row per subproblem)."""
    for i in range(len(W)):
        for j in nbrs[i]:
            if tcheb(F_new[i], W[j], z, s) <= tcheb(F[j], W[j], z, s):
                S[j] = S_new[i]
                F[j] = F_new[i]


@njit(cache=True)
def nd_insert(A, n, F_new):
    """Insert rows of F_new into the non-dominated set A[:n] (duplicates dropped).
    Returns (A, n, accepted); A is grown when full."""
    m = A.shape[1]
    accepted = 0
    for r in range(len(F_new)):
        f = F_new[r]
        ok = True
        for i in range(n):
            le = True
            for k in range(m):
                if A[i, k] > f[k]:
                    le = False
                    break
            if le:  # dominated by, or equal to, a member
                ok = False
                break
        if not ok:
            continue
        w = 0
        for i in range(n):
            dom = True
            for k in range(m):
                if f[k] > A[i, k]:
                    dom = False
                    break
            if not dom:
                if w != i:
                    A[w] = A[i]
                w += 1
        n = w
        if n == len(A):
            B = np.empty((2 * len(A), m))
            B[:n] = A
            A = B
        A[n] = f
        n += 1
        accepted += 1
    return A, n, accepted
