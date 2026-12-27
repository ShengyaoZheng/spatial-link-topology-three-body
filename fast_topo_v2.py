import numpy as np
from scipy.spatial import cKDTree
from numba import njit
from link_vec import link_one_vec, NORMS
from dmin_tiled import min_dist_tiled
import shapely
from shapely.strtree import STRtree

@njit()
def _seg_d(p1, q1, p2, q2):
    u = q1 - p1
    v = q2 - p2
    w = p1 - p2
    a = np.dot(u, u)
    b = np.dot(u, v)
    c = np.dot(v, v)
    d = np.dot(u, w)
    e = np.dot(v, w)
    D = a * c - b * b
    sN = 0.0
    sD = D
    tN = 0.0
    tD = D
    if D < 1e-30:
        sN = 0.0
        sD = 1.0
        tN = e
        tD = c
    else:
        sN = b * e - c * d
        tN = a * e - b * d
        if sN < 0.0:
            sN = 0.0
            tN = e
            tD = c
        elif sN > sD:
            sN = sD
            tN = e + b
            tD = c
    if tN < 0.0:
        tN = 0.0
        if -d < 0.0:
            sN = 0.0
        elif -d > a:
            sN = sD
        else:
            sN = -d
            sD = a
    elif tN > tD:
        tN = tD
        if -d + b < 0.0:
            sN = 0.0
        elif -d + b > a:
            sN = sD
        else:
            sN = -d + b
            sD = a
    sc = sN / sD if abs(sD) > 1e-30 else 0.0
    tc = tN / tD if abs(tD) > 1e-30 else 0.0
    dp = w + sc * u - tc * v
    return np.sqrt(np.dot(dp, dp))

@njit()
def _exact_pairs_min(p1, q1, p2, q2):
    n = p1.shape[0]
    best = 1e+300
    for i in range(n):
        d = _seg_d(p1[i], q1[i], p2[i], q2[i])
        if d < best:
            best = d
    return best

def _brute_min(A, B):
    A2 = np.roll(A, -1, axis=0)
    B2 = np.roll(B, -1, axis=0)
    n1 = len(A)
    n2 = len(B)
    best = 1e+300
    for i in range(n1):
        for j in range(n2):
            d = float(_seg_d(A[i], A2[i], B[j], B2[j]))
            if d < best:
                best = d
    return best

@njit()
def _min_on_pairs_chunk(A, A2, B, B2, ii, jj, best_in):
    best = best_in
    for k in range(ii.shape[0]):
        i = ii[k]
        j = jj[k]
        ax0 = A[i, 0] if A[i, 0] < A2[i, 0] else A2[i, 0]
        ax1 = A[i, 0] if A[i, 0] > A2[i, 0] else A2[i, 0]
        ay0 = A[i, 1] if A[i, 1] < A2[i, 1] else A2[i, 1]
        ay1 = A[i, 1] if A[i, 1] > A2[i, 1] else A2[i, 1]
        az0 = A[i, 2] if A[i, 2] < A2[i, 2] else A2[i, 2]
        az1 = A[i, 2] if A[i, 2] > A2[i, 2] else A2[i, 2]
        bx0 = B[j, 0] if B[j, 0] < B2[j, 0] else B2[j, 0]
        bx1 = B[j, 0] if B[j, 0] > B2[j, 0] else B2[j, 0]
        by0 = B[j, 1] if B[j, 1] < B2[j, 1] else B2[j, 1]
        by1 = B[j, 1] if B[j, 1] > B2[j, 1] else B2[j, 1]
        bz0 = B[j, 2] if B[j, 2] < B2[j, 2] else B2[j, 2]
        bz1 = B[j, 2] if B[j, 2] > B2[j, 2] else B2[j, 2]
        dx = 0.0
        if ax0 > bx1:
            dx = ax0 - bx1
        elif bx0 > ax1:
            dx = bx0 - ax1
        dy = 0.0
        if ay0 > by1:
            dy = ay0 - by1
        elif by0 > ay1:
            dy = by0 - ay1
        dz = 0.0
        if az0 > bz1:
            dz = az0 - bz1
        elif bz0 > az1:
            dz = bz0 - az1
        if dx * dx + dy * dy + dz * dz >= best * best:
            continue
        d = _seg_d(A[i], A2[i], B[j], B2[j])
        if d < best:
            best = d
    return best

def fast_dmin_exact(A, B, chunk=1024):
    A = np.ascontiguousarray(A, dtype=float)
    B = np.ascontiguousarray(B, dtype=float)
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        return np.nan
    A2 = np.roll(A, -1, axis=0)
    B2 = np.roll(B, -1, axis=0)
    nA = len(A)
    S = max(1, nA // 256)
    Asub = A[::S]
    Asub2 = np.roll(Asub, -1, axis=0)
    Bsub = B[::S]
    Bsub2 = np.roll(Bsub, -1, axis=0)
    msub = min(len(Asub), len(Bsub))
    ii_s = np.repeat(np.arange(len(Asub)), len(Bsub)).astype(np.int64)
    jj_s = np.tile(np.arange(len(Bsub)), len(Asub)).astype(np.int64)
    best = _min_on_pairs_chunk(Asub, Asub2, Bsub, Bsub2, ii_s, jj_s, 1e+30)
    best = best * 1.05 + 1e-09
    bmin = np.minimum(A, A2)
    bmax = np.maximum(A, A2)
    boxes = shapely.box(bmin[:, 0], bmin[:, 1], bmax[:, 0], bmax[:, 1])
    treeB = STRtree(shapely.box(np.minimum(B[:, 0], B2[:, 0]), np.minimum(B[:, 1], B2[:, 1]), np.maximum(B[:, 0], B2[:, 0]), np.maximum(B[:, 1], B2[:, 1])))
    Bz0 = np.minimum(B[:, 2], B2[:, 2])
    Bz1 = np.maximum(B[:, 2], B2[:, 2])
    Az0 = bmin[:, 2]
    Az1 = bmax[:, 2]
    for i0 in range(0, nA, chunk):
        i1 = min(nA, i0 + chunk)
        if best <= 1e-15:
            return 0.0
        bq = boxes[i0:i1]
        qboxes = shapely.box(shapely.bounds(bq)[:, 0] - best, shapely.bounds(bq)[:, 1] - best, shapely.bounds(bq)[:, 2] + best, shapely.bounds(bq)[:, 3] + best)
        ia, ib = treeB.query(qboxes, predicate='intersects')
        if len(ia) == 0:
            continue
        ia_g = (ia + i0).astype(np.int64)
        ib = ib.astype(np.int64)
        zok = (Az0[ia_g] - Bz1[ib] < best) & (Bz0[ib] - Az1[ia_g] < best)
        ia_g = ia_g[zok]
        ib = ib[zok]
        if len(ia_g):
            best = float(_min_on_pairs_chunk(A, A2, B, B2, ia_g, ib, best))
    return float(best)

def curve_curvature_kmax(P):
    if len(P) < 3:
        return 0.0
    p0 = P[:-2]
    p1 = P[1:-1]
    p2 = P[2:]
    v1 = p2 - p1
    v2 = p1 - p0
    v3 = p2 - p0
    cr = np.cross(v1, v2)
    ncr = np.sqrt(np.sum(cr * cr, axis=1))
    l1 = np.sqrt(np.sum(v1 * v1, axis=1))
    l2 = np.sqrt(np.sum(v2 * v2, axis=1))
    l3 = np.sqrt(np.sum(v3 * v3, axis=1))
    den = l1 * l2 * l3
    k = np.where(den > 1e-30, 2.0 * ncr / np.maximum(den, 1e-30), 0.0)
    return float(np.max(k))

def max_subarc_len(A, stride):
    d = np.roll(A, -1, axis=0) - A
    e = np.sqrt(np.sum(d * d, axis=1))
    n = len(e)
    ext = np.concatenate([e, e[:stride]])
    cs = np.concatenate([[0.0], np.cumsum(ext)])
    wins = cs[stride:stride + n] - cs[:n]
    return float(np.max(wins))
EXTRA_NORMS = np.array([[0.23, -0.51, 0.827], [-0.71, 0.42, 0.566], [0.55, 0.79, -0.28], [-0.91, -0.18, 0.37], [0.44, -0.81, -0.39], [0.08, 0.97, -0.23], [-0.62, -0.35, -0.7]], dtype=float)
EXTRA_NORMS = EXTRA_NORMS / np.linalg.norm(EXTRA_NORMS, axis=1, keepdims=True)
NORMS12 = np.vstack([NORMS, EXTRA_NORMS])

def _window_kappa(A, stride):
    N = len(A)
    W = N // stride
    P0 = np.roll(A, 1, axis=0)
    P1 = A
    P2 = np.roll(A, -1, axis=0)
    a = np.linalg.norm(P1 - P0, axis=1)
    b = np.linalg.norm(P2 - P1, axis=1)
    c = np.linalg.norm(P2 - P0, axis=1)
    cr = np.cross(P1 - P0, P2 - P0)
    area2 = np.linalg.norm(cr, axis=1)
    denom = a * b * c
    kap = np.where(denom > 1e-30, 2.0 * area2 / np.maximum(denom, 1e-30), 0.0)
    kmax_w = np.zeros(W)
    for w in range(W):
        i0 = w * stride
        i1 = min(N, i0 + stride + 1)
        kmax_w[w] = float(np.max(kap[i0:i1]))
    return kmax_w

def _local_delta(A, stride):
    N = len(A)
    W = N // stride
    step_len = np.linalg.norm(np.roll(A, -1, axis=0) - A, axis=1)
    cs = np.concatenate([[0.0], np.cumsum(step_len)])
    idx0 = np.arange(W) * stride
    idx1 = np.minimum(N, idx0 + stride)
    seglen = cs[idx1] - cs[idx0]
    kap_w = _window_kappa(A, stride)
    per_win = kap_w * seglen ** 2 / 8.0
    return (float(np.max(per_win)), seglen)

def poly_lk_certified(A_poly, B_poly):
    res = []
    for nvec in NORMS12:
        tot, deg, _ = link_one_vec(A_poly, B_poly, nvec)
        if deg == 0 and abs(tot - round(tot)) < 1e-06:
            val = int(round(tot))
            rev_tot, rev_deg, _ = link_one_vec(B_poly, A_poly, nvec)
            if rev_deg == 0 and abs(rev_tot - round(rev_tot)) < 1e-06 and (int(round(rev_tot)) == val):
                res.append(val)
                if len(res) >= 3:
                    break
    if len(res) < 2:
        tot0, deg0, _ = link_one_vec(A_poly, B_poly, NORMS12[0])
        return (int(round(tot0)), False)
    ok = all((v == res[0] for v in res))
    return (int(res[0]), bool(ok))

def _pt_seg_dist_vec(P, A, B):
    AB = B - A
    den = np.sum(AB * AB, axis=1)
    t = np.sum((P - A) * AB, axis=1) / np.maximum(den, 1e-30)
    t = np.clip(t, 0.0, 1.0)
    proj = A + t[:, None] * AB
    return np.linalg.norm(P - proj, axis=1)

def hausdorff_eps_hi(A_hi, max_seam=0.0):
    poly = np.ascontiguousarray(A_hi[::2])
    odd = A_hi[1::2]
    d = _pt_seg_dist_vec(odd, poly, np.roll(poly, -1, axis=0))
    eps = 2.0 * float(np.max(d)) + 4.0 * float(max_seam) + 1e-12
    return (poly, eps)

def certify_pair_curve(A_hi, B_hi, max_seam=0.0):
    out = {'dmin': np.nan, 'dmin_lb': np.nan, 'L': 0, 'ok': False, 'cert_N': 0, 'disjoint_strict': False, 'L_coarse': np.nan, 'eps': np.nan}
    if A_hi is None or B_hi is None or (not (np.all(np.isfinite(A_hi)) and np.all(np.isfinite(B_hi)))):
        return out
    PA, epsA = hausdorff_eps_hi(A_hi, max_seam)
    PB, epsB = hausdorff_eps_hi(B_hi, max_seam)
    out['eps'] = float(epsA + epsB)
    dmin_poly = min_dist_tiled(PA, PB, Bsize=8)
    out['dmin'] = float(dmin_poly)
    dmin_lb = float(dmin_poly) - (epsA + epsB)
    out['dmin_lb'] = dmin_lb
    scale = float(np.sqrt(np.mean(np.sum((PA - np.mean(PA, axis=0)) ** 2, axis=1))))
    out['scale'] = scale
    tol_intersect = max(1e-06 * scale, 4.0 * max_seam, 1e-10)
    out['disjoint_strict'] = bool(dmin_lb > tol_intersect)
    L_full, ok_full = poly_lk_certified(PA, PB)
    out['L'] = int(L_full)
    L_c, ok_c = poly_lk_certified(np.ascontiguousarray(PA[::4]), np.ascontiguousarray(PB[::4]))
    out['L_coarse'] = int(L_c)
    gap_hom = float(dmin_poly) - 2.0 * (epsA + epsB)
    out['gap_hom'] = gap_hom
    if not out['disjoint_strict']:
        return out
    if ok_full and ok_c and (L_full == L_c) and (L_full == out['L_coarse']) and (gap_hom > 0):
        Lm, okm = poly_lk_certified(np.ascontiguousarray(PA[::2]), np.ascontiguousarray(PB[::2]))
        out['L_mid'] = int(Lm)
        out['ok'] = bool(okm and Lm == L_full and (gap_hom > epsA + epsB))
        out['cert_N'] = 32768 if out['ok'] else 0
    return out
