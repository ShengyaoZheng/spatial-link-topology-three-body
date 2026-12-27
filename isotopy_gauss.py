import numpy as np
from gauss_exact import _exact_glk_core
from dmin_tiled import min_dist_tiled

def rdp_vec(P, eps):
    n = len(P)
    if n <= 2:
        return P
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack = [(0, n - 1)]
    e2 = float(eps) * float(eps)
    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        a = P[i0]
        ab = P[i1] - a
        seg = P[i0 + 1:i1] - a
        ab2 = float(np.dot(ab, ab))
        if ab2 > 1e-30:
            t = np.clip(seg @ ab / ab2, 0.0, 1.0)
        else:
            t = np.zeros(len(seg), dtype=np.float64)
        diff = seg - t[:, None] * ab[None, :]
        dd = np.einsum('ij,ij->i', diff, diff)
        rel = int(np.argmax(dd))
        maxd = float(dd[rel])
        if maxd > e2:
            idx = i0 + 1 + rel
            keep[idx] = True
            stack.append((i0, idx))
            stack.append((idx, i1))
    return P[keep]

def isotopic_gauss_pair(A, B, dp_hint=None, ec_cap=0.0002, max_prod=36000000):
    A = np.ascontiguousarray(A, dtype=np.float64)
    B = np.ascontiguousarray(B, dtype=np.float64)
    A_cl = A if np.linalg.norm(A[-1] - A[0]) < 1e-13 else np.ascontiguousarray(np.vstack([A, A[:1]]))
    B_cl = B if np.linalg.norm(B[-1] - B[0]) < 1e-13 else np.ascontiguousarray(np.vstack([B, B[:1]]))
    dp = float(dp_hint) if dp_hint is not None else float(ec_cap)
    scales = (0.1, 0.2, 0.35, 0.5, 0.7, 1.0)
    raw_eps = [min(sc * max(dp, ec_cap), ec_cap) for sc in scales] + [ec_cap, 0.0001, 5e-05, 3e-05, 2e-05, 1e-05, 6e-06]
    eps_list = sorted(set((round(max(min(e, ec_cap), 5e-06), 12) for e in raw_eps)), reverse=True)
    for ec in eps_list:
        Ac = np.ascontiguousarray(rdp_vec(A_cl, ec)[:-1])
        Bc = np.ascontiguousarray(rdp_vec(B_cl, ec)[:-1])
        prod = len(Ac) * len(Bc)
        if prod > max_prod:
            continue
        dmin = float(min_dist_tiled(Ac, Bc, Bsize=8))
        if dmin > 2.0 * ec:
            gv = float(_exact_glk_core(Ac, Bc))
            return (gv, ec, dmin, 2.0 * ec)
    return (None, None, None, None)
