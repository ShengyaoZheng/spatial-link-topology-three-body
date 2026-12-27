import numpy as np
from numba import njit

@njit
def _tri_omega(a, b, c):
    da = np.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    db = np.sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2])
    dc = np.sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2])
    if da < 1e-15 or db < 1e-15 or dc < 1e-15:
        return 0.0
    ux, uy, uz = (a[0] / da, a[1] / da, a[2] / da)
    vx, vy, vz = (b[0] / db, b[1] / db, b[2] / db)
    wx, wy, wz = (c[0] / dc, c[1] / dc, c[2] / dc)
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
    cx = p1[0] + s * d1[0] - (p2[0] + t * d2[0])
    cy = p1[1] + s * d1[1] - (p2[1] + t * d2[1])
    cz = p1[2] + s * d1[2] - (p2[2] + t * d2[2])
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
            dx = minbx - maxax if maxax < minbx else minax - maxbx if maxbx < minax else 0.0
            dy = minby - maxay if maxay < minby else minay - maxby if maxby < minay else 0.0
            dz = minbz - maxaz if maxaz < minbz else minaz - maxbz if maxbz < minaz else 0.0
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

def rdp_fixed(P, eps, hard_cap_eps):
    P = np.ascontiguousarray(P, dtype=np.float64)
    loop = np.ascontiguousarray(np.vstack([P, P[:1]]))
    ce = float(eps)
    out = rdp3d_open(loop, ce)[:-1]
    while len(out) > 6000 and ce < hard_cap_eps:
        ce *= 1.5
        out = rdp3d_open(loop, ce)[:-1]
    return (np.ascontiguousarray(out, dtype=np.float64), float(ce))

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
