import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMBA_NUM_THREADS'] = '1'

import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from link_vec import link_one_vec
from fast_topo_v2 import poly_lk_certified
import prod_pipeline as pp


@njit
def _tri_omega(a, b, c):
    da = np.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    db = np.sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2])
    dc = np.sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2])
    if da < 1e-15 or db < 1e-15 or dc < 1e-15:
        return 0.0
    ux, uy, uz = a[0] / da, a[1] / da, a[2] / da
    vx, vy, vz = b[0] / db, b[1] / db, b[2] / db
    wx, wy, wz = c[0] / dc, c[1] / dc, c[2] / dc
    crx = vy * wz - vz * wy
    cry = vz * wx - vx * wz
    crz = vx * wy - vy * wx
    num = ux * crx + uy * cry + uz * crz
    den = 1.0 + (ux * vx + uy * vy + uz * vz) + (vx * wx + vy * wy + vz * wz) + (wx * ux + wy * uy + wz * uz)
    return 2.0 * np.arctan2(num, den)


@njit
def _exact_glk_core(PA, PB):
    na = len(PA)
    nb = len(PB)
    tot = 0.0
    for i in range(na):
        a0 = PA[i]
        a1 = PA[(i + 1) % na]
        for j in range(nb):
            b0 = PB[j]
            b1 = PB[(j + 1) % nb]
            p00 = a0 - b0
            p01 = a0 - b1
            p10 = a1 - b0
            p11 = a1 - b1
            tot += _tri_omega(p00, p01, p11) + _tri_omega(p00, p11, p10)
    return tot / (4.0 * np.pi)


@njit
def _seg_seg_dist3d(p1, q1, p2, q2):
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2]
    e = d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2]
    f = d2[0] * r[0] + d2[1] * r[1] + d2[2] * r[2]
    eps = 1e-30
    if a <= eps and e <= eps:
        return np.sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
    if a <= eps:
        s = 0.0
        t = f / e
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
    else:
        c = d1[0] * r[0] + d1[1] * r[1] + d1[2] * r[2]
        if e <= eps:
            t = 0.0
            s = -c / a
            if s < 0.0:
                s = 0.0
            elif s > 1.0:
                s = 1.0
        else:
            b = d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]
            denom = a * e - b * b
            if denom > eps:
                s = (b * f - c * e) / denom
            else:
                s = 0.0
            if s < 0.0:
                s = 0.0
            elif s > 1.0:
                s = 1.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = -c / a
                if s < 0.0:
                    s = 0.0
                elif s > 1.0:
                    s = 1.0
            elif t > 1.0:
                t = 1.0
                s = (b - c) / a
                if s < 0.0:
                    s = 0.0
                elif s > 1.0:
                    s = 1.0
    cx = (p1[0] + s * d1[0]) - (p2[0] + t * d2[0])
    cy = (p1[1] + s * d1[1]) - (p2[1] + t * d2[1])
    cz = (p1[2] + s * d1[2]) - (p2[2] + t * d2[2])
    return np.sqrt(cx * cx + cy * cy + cz * cz)


@njit
def _min_dist_core(PA, PB, best):
    na = len(PA)
    nb = len(PB)
    for i in range(na):
        p1 = PA[i]
        q1 = PA[(i + 1) % na]
        minax = p1[0] if p1[0] < q1[0] else q1[0]
        maxax = p1[0] if p1[0] > q1[0] else q1[0]
        minay = p1[1] if p1[1] < q1[1] else q1[1]
        maxay = p1[1] if p1[1] > q1[1] else q1[1]
        minaz = p1[2] if p1[2] < q1[2] else q1[2]
        maxaz = p1[2] if p1[2] > q1[2] else q1[2]
        for j in range(nb):
            p2 = PB[j]
            q2 = PB[(j + 1) % nb]
            minbx = p2[0] if p2[0] < q2[0] else q2[0]
            maxbx = p2[0] if p2[0] > q2[0] else q2[0]
            minby = p2[1] if p2[1] < q2[1] else q2[1]
            maxby = p2[1] if p2[1] > q2[1] else q2[1]
            minbz = p2[2] if p2[2] < q2[2] else q2[2]
            maxbz = p2[2] if p2[2] > q2[2] else q2[2]
            dx = (minbx - maxax) if maxax < minbx else ((minax - maxbx) if maxbx < minax else 0.0)
            dy = (minby - maxay) if maxay < minby else ((minay - maxby) if maxby < minay else 0.0)
            dz = (minbz - maxaz) if maxaz < minbz else ((minaz - maxbz) if maxbz < minaz else 0.0)
            if dx * dx + dy * dy + dz * dz >= best * best:
                continue
            d = _seg_seg_dist3d(p1, q1, p2, q2)
            if d < best:
                best = d
    return best


def min_dist_poly3d(PA, PB):
    PA = np.ascontiguousarray(PA, dtype=np.float64)
    PB = np.ascontiguousarray(PB, dtype=np.float64)
    Ma = 0.5 * (PA + np.roll(PA, -1, axis=0))
    Mb = 0.5 * (PB + np.roll(PB, -1, axis=0))
    d0, _ = cKDTree(Mb).query(Ma, k=min(16, len(Mb)))
    best0 = float(np.min(d0))
    return float(_min_dist_core(PA, PB, best0))


@njit
def rdp3d_open(P, eps):
    n = len(P)
    keep = np.zeros(n, dtype=np.bool_)
    keep[0] = True
    keep[n - 1] = True
    stack_i = np.empty(n, dtype=np.int64)
    stack_j = np.empty(n, dtype=np.int64)
    top = 0
    stack_i[top] = 0
    stack_j[top] = n - 1
    top += 1
    while top > 0:
        top -= 1
        i0 = stack_i[top]
        i1 = stack_j[top]
        if i1 - i0 <= 1:
            continue
        a = P[i0]
        b = P[i1]
        abx = b[0] - a[0]
        aby = b[1] - a[1]
        abz = b[2] - a[2]
        ab2 = abx * abx + aby * aby + abz * abz
        maxd = -1.0
        idx = -1
        for k in range(i0 + 1, i1):
            px = P[k][0] - a[0]
            py = P[k][1] - a[1]
            pz = P[k][2] - a[2]
            if ab2 > 1e-30:
                t = (px * abx + py * aby + pz * abz) / ab2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
            else:
                t = 0.0
            dx = px - t * abx
            dy = py - t * aby
            dz = pz - t * abz
            dd = dx * dx + dy * dy + dz * dz
            if dd > maxd:
                maxd = dd
                idx = k
        if maxd > eps * eps and idx > i0:
            keep[idx] = True
            stack_i[top] = i0
            stack_j[top] = idx
            top += 1
            stack_i[top] = idx
            stack_j[top] = i1
            top += 1
    cnt = 0
    for k in range(n):
        if keep[k]:
            cnt += 1
    out = np.empty((cnt, 3), dtype=np.float64)
    c = 0
    for k in range(n):
        if keep[k]:
            out[c, 0] = P[k][0]
            out[c, 1] = P[k][1]
            out[c, 2] = P[k][2]
            c += 1
    return out


def rdp_closed_3d(P, eps, max_pts=4200):
    P = np.ascontiguousarray(P, dtype=np.float64)
    n = len(P)
    loop = np.vstack([P, P[:1]])
    cur_eps = float(eps)
    out = rdp3d_open(np.ascontiguousarray(loop), cur_eps)[:-1]
    while len(out) > max_pts and cur_eps < 1.0:
        cur_eps *= 1.5
        out = rdp3d_open(np.ascontiguousarray(loop), cur_eps)[:-1]
    out = np.ascontiguousarray(out, dtype=np.float64)
    return out


@njit
def max_pt_to_poly_dist(S_pts, R_poly):
    nr = len(R_poly)
    worst = 0.0
    for k in range(len(S_pts)):
        p = S_pts[k]
        best = 1e30
        for j in range(nr):
            d = _seg_seg_dist3d(p, p, R_poly[j], R_poly[(j + 1) % nr])
            if d < best:
                best = d
        if best > worst:
            worst = best
    return worst


def rdp_fixed(P, eps, hard_cap_eps):
    P = np.ascontiguousarray(P, dtype=np.float64)
    loop = np.ascontiguousarray(np.vstack([P, P[:1]]))
    ce = float(eps)
    out = rdp3d_open(loop, ce)[:-1]
    while len(out) > 6000 and ce < hard_cap_eps:
        ce *= 1.5
        out = rdp3d_open(loop, ce)[:-1]
    return np.ascontiguousarray(out, dtype=np.float64), float(ce)


def exact_gauss_lk(PA, PB, eps=1e-6, hard_cap_eps=1e-4):
    Ar, ea = rdp_fixed(PA, eps, hard_cap_eps)
    Br, eb = rdp_fixed(PB, eps, hard_cap_eps)
    dmin_r = min_dist_poly3d(Ar, Br)
    lk = _exact_glk_core(Ar, Br)
    return lk, float(dmin_r), float(max(ea, eb)), int(len(Ar)), int(len(Br))


def make_hemisphere_dirs(k=24):
    dirs = []
    ga = np.pi * (3.0 - np.sqrt(5.0))
    for i in range(k):
        z = -0.92 + 1.84 * (i + 0.5) / k
        r = np.sqrt(max(0.0, 1.0 - z * z))
        th = i * ga
        v = np.array([r * np.cos(th), r * np.sin(th), z], dtype=float)
        v /= np.linalg.norm(v)
        if v[2] < 0 or (v[2] == 0 and v[0] < 0):
            v = -v
        dirs.append(v)
    return np.array(dirs)


def audit_pair(A, B, E=None, n_dirs=24, dirs=None):
    A = np.ascontiguousarray(A, dtype=np.float64)
    B = np.ascontiguousarray(B, dtype=np.float64)
    lb = float(pp._lb_pair(A, B, E)) if E is not None else np.nan
    Lc, okc = poly_lk_certified(A, B)
    eps_r = max(1e-8, min(2e-5, 0.03 * abs(lb))) if np.isfinite(lb) else 2e-6
    cap_r = max(eps_r * 4.0, min(5e-5, 0.1 * abs(lb))) if np.isfinite(lb) else 1e-5
    Ar, ea = rdp_fixed(A, eps_r, cap_r)
    Br, eb = rdp_fixed(B, eps_r, cap_r)
    d3 = float(min_dist_poly3d(Ar, Br))
    if dirs is None:
        dirs = make_hemisphere_dirs(n_dirs)
    vals = []
    for nv in dirs:
        tot, deg, _ = link_one_vec(Ar, Br, nv)
        if deg == 0:
            vals.append(int(round(tot)))
    uq = sorted(set(vals))
    modal = max(set(vals), key=lambda x: vals.count(x)) if vals else None
    frac_modal = (vals.count(modal) / len(vals)) if vals else 0.0
    glk = float(_exact_glk_core(Ar, Br))
    return {
        'd_poly3d': d3, 'lb': lb, 'L_cert': int(Lc) if okc else None, 'ok_cert': bool(okc),
        'naive_n_valid': len(vals), 'naive_unique': uq, 'naive_modal': modal, 'naive_modal_frac': frac_modal,
        'glk_exact': float(glk), 'glk_round': int(round(glk)), 'glk_abs_err_from_int': abs(float(glk) - round(glk)),
        'glk_dmin_rdp': float(d3), 'glk_hausdorff_eps': float(max(ea, eb)),
        'glk_nseg_A': int(len(Ar)), 'glk_nseg_B': int(len(Br)),
    }


def _selftest():
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    A = np.ascontiguousarray(np.column_stack([np.cos(t), np.sin(t), np.zeros_like(t)]))
    B = np.ascontiguousarray(np.column_stack([1 + 0.8 * np.cos(t), np.zeros_like(t), 0.8 * np.sin(t)]))
    lk, dm, haus, nra, nrb = exact_gauss_lk(A, B, eps=0.05, hard_cap_eps=0.08)
    assert 8 <= nra <= 100 and 8 <= nrb <= 100, (nra, nrb)
    assert haus <= 0.08, haus
    assert abs(lk - (-1.0)) < 1e-9, lk
    C = np.ascontiguousarray(np.column_stack([np.cos(t), np.sin(t), np.full_like(t, 2.0)]))
    lk0 = _exact_glk_core(rdp_closed_3d(A, 0.05), rdp_closed_3d(C, 0.05))
    dm_par = min_dist_poly3d(A, C)
    assert abs(lk0) < 1e-9, lk0
    assert abs(dm_par - 2.0) < 1e-9, dm_par
    print('exact_gauss_lk selftest OK: coarse RDP nseg=%d,%d (haus=%.4f), Hopf lk=%.12f, parallel unlinked lk=%.12f, 3D sep=%.9f' % (nra, nrb, haus, lk, lk0, dm_par), flush=True)


if __name__ == '__main__':
    _selftest()
