import numpy as np
from dop853_flow import dop853_int, rhs_state
from scipy.linalg import cho_factor, cho_solve

def f_rhs(y, m3):
    out = np.empty(18)
    if not rhs_state(np.asarray(y, dtype=np.float64), float(m3), out):
        return None
    return out

def seg_x(x, m3, h, rtol=1e-12, atol=1e-14, max_steps=30000):
    arr, _, ok, ns = dop853_int(np.asarray(x, dtype=np.float64), float(m3), float(h), 1, float(rtol), float(atol), int(max_steps), False)
    if not ok:
        return (None, False, ns)
    return (arr[1].copy(), True, ns)

def seg_phi(x, m3, h, rtol=1e-11, atol=1e-13, max_steps=22000):
    arr, Phi, ok, ns = dop853_int(np.asarray(x, dtype=np.float64), float(m3), float(h), 1, float(rtol), float(atol), int(max_steps), True)
    if not ok:
        return (None, None, False, ns)
    return (Phi, arr[1].copy(), True, ns)

def pack_u(X, T):
    return np.concatenate([X.ravel(), [T]])

def unpack_u(u, K):
    return (u[:18 * K].reshape(K, 18), float(u[18 * K]))

def ms_res(u, m3, K, cvec, cref_dot):
    X, T = unpack_u(u, K)
    hs = T / K
    r = np.empty(18 * K + 1)
    used = 0
    for k in range(K):
        e, ok, ns = seg_x(X[k], m3, hs, 1e-12, 1e-14, 30000)
        used += ns
        if not ok:
            return (None, False, used)
        r[18 * k:18 * (k + 1)] = e - X[(k + 1) % K]
    r[18 * K] = np.dot(cvec, X[0]) - cref_dot
    return (r, True, used)

def ms_jac(u, m3, K, cvec, cref_dot):
    X, T = unpack_u(u, K)
    hs = T / K
    n = 18 * K + 1
    J = np.zeros((n, n))
    used = 0
    for k in range(K):
        Phi, e, ok, ns = seg_phi(X[k], m3, hs, 1e-11, 1e-13, 22000)
        used += ns
        if not ok:
            return (None, used)
        fe = f_rhs(e, m3)
        if fe is None:
            return (None, used)
        rows = slice(18 * k, 18 * (k + 1))
        J[rows, 18 * k:18 * (k + 1)] = Phi
        J[rows, 18 * ((k + 1) % K):18 * ((k + 1) % K) + 18] = -np.eye(18)
        J[rows, 18 * K] = fe / K
    J[18 * K, 0:18] = cvec
    return (J, used)

def solve_periodic_ms(x0_init, T_init, m3, K=16, max_iter=18, tol=2e-12, work_budget=80000, seed_u=None):
    x0 = np.array(x0_init, dtype=np.float64)
    m3 = float(m3)
    work_used = 0
    if seed_u is not None:
        u = np.array(seed_u, dtype=np.float64).copy()
    else:
        arr, _, ok, ns = dop853_int(x0, m3, float(T_init), K, 1e-12, 1e-14, 60000, False)
        work_used += ns
        if ok:
            X = arr[:K].copy()
        else:
            X = np.empty((K, 18))
            X[0] = x0
            xk = x0.copy()
            for k in range(K - 1):
                xn, okk, ns_k = seg_x(xk, m3, T_init / K, 1e-12, 1e-14, 30000)
                work_used += ns_k
                X[k + 1] = xn if okk else xk
                xk = X[k + 1]
        u = pack_u(X, T_init)
    f0 = f_rhs(x0, m3)
    if f0 is None:
        return (u, np.inf, False, work_used)
    cvec = f0 / (np.linalg.norm(f0) + 1e-30)
    cref_dot = float(np.dot(cvec, x0))
    r, ok, w1 = ms_res(u, m3, K, cvec, cref_dot)
    work_used += 0.05 * w1
    if not ok:
        return (u, np.inf, False, work_used)
    rn = float(np.linalg.norm(r, np.inf))
    best_u, best_rn = (u.copy(), rn)
    lam = 0.001
    n = len(u)
    stall = 0
    for it in range(max_iter):
        if best_rn < tol or work_used > work_budget:
            break
        J, wj = ms_jac(u, m3, K, cvec, cref_dot)
        work_used += wj
        if J is None:
            lam = min(lam * 10.0, 100000.0)
            if work_used > work_budget:
                break
            u = best_u.copy()
            u[:18 * K] += 1e-06 * np.sin(np.arange(18 * K) * (it + 1.0))
            r, ok, w1 = ms_res(u, m3, K, cvec, cref_dot)
            work_used += 0.05 * w1
            if not ok:
                break
            rn = float(np.linalg.norm(r, np.inf))
            continue
        dscale = np.sqrt(np.sum(J * J, axis=0)) + 1e-30
        Jn = J / dscale
        JtJ = Jn.T @ Jn
        Jtr = Jn.T @ r
        diag0 = np.diag(JtJ).copy()
        accepted = False
        prev_best = best_rn
        for _ in range(4):
            if work_used > work_budget:
                break
            A = JtJ.copy()
            A[np.diag_indices(n)] = diag0 + lam
            try:
                cf = cho_factor(A, lower=True, check_finite=False)
                dn = cho_solve(cf, -Jtr, check_finite=False)
            except Exception:
                lam = min(lam * 10.0, 100000.0)
                continue
            delta = dn / dscale
            pos_d = delta[:18 * K].reshape(K, 18)[:, :9]
            st = float(np.max(np.abs(pos_d)))
            sc = float(np.max(np.abs(u[:18 * K].reshape(K, 18)[:, :9]))) + 1.0
            frac = min(1.0, 0.35 * sc / (st + 1e-30)) if st > 0 else 1.0
            if abs(delta[18 * K]) > 0:
                frac = min(frac, 0.15 * abs(u[18 * K]) / abs(delta[18 * K]))
            for a in (1.0, 0.3):
                cand = u + frac * a * delta
                if cand[18 * K] <= 0.001:
                    continue
                rc, okc, wr = ms_res(cand, m3, K, cvec, cref_dot)
                work_used += 0.05 * wr
                if okc:
                    rnc = float(np.linalg.norm(rc, np.inf))
                    if rnc < rn:
                        u, r, rn = (cand, rc, rnc)
                        lam = max(lam * 0.2, 1e-16)
                        accepted = True
                        if rn < best_rn:
                            best_u, best_rn = (u.copy(), rn)
                        break
            if accepted:
                break
            lam = min(lam * 10.0, 100000.0)
        if not accepted:
            u = best_u.copy()
            stall += 2
            if work_used <= work_budget:
                r, ok, w1 = ms_res(u, m3, K, cvec, cref_dot)
                work_used += 0.05 * w1
                rn = best_rn
        elif best_rn < 0.7 * prev_best:
            stall = 0
        else:
            stall += 1
        if best_rn < 1e-09 and stall >= 1:
            break
        if stall >= 4:
            break
    return (best_u, float(best_rn), bool(best_rn < 1e-07), int(work_used))

def curves_from_ms(u, m3, K, npts=32768, rtol=1e-12, atol=1e-14):
    X, T = unpack_u(u, K)
    hs = T / K
    counts = np.full(K, npts // K, dtype=int)
    for i in range(npts % K):
        counts[i] += 1
    blocks = []
    ends = []
    for k in range(K):
        ck = int(counts[k])
        arr, _, ok, _ = dop853_int(X[k], float(m3), hs, ck, float(rtol), float(atol), 20000, False)
        if not ok or not np.all(np.isfinite(arr)):
            return (None, np.inf, np.inf)
        ends.append(arr[ck].copy())
        blocks.append(arr[:ck])
    max_seam = 0.0
    for k in range(K - 1):
        jmp = float(np.linalg.norm(ends[k] - X[k + 1], np.inf))
        if jmp > max_seam:
            max_seam = jmp
    close_res = float(np.linalg.norm(ends[-1] - X[0], np.inf))
    if close_res > max_seam:
        max_seam = close_res
    arr = np.vstack(blocks)
    curves = np.empty((3, len(arr), 3))
    for b in range(3):
        curves[b] = arr[:, 3 * b:3 * b + 3]
    return (curves, close_res, max_seam)

def split_u(u, K, m3):
    X, T = unpack_u(u, K)
    Xn = np.empty((2 * K, 18), dtype=np.float64)
    for k in range(K):
        Xn[2 * k] = X[k]
        mid, ok, _ = seg_x(X[k], m3, T / (2 * K))
        Xn[2 * k + 1] = mid if ok else X[k]
    return pack_u(Xn, T)
