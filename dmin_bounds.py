import numpy as np
from numba import njit
from dmin_tiled import min_dist_tiled

@njit
def dmin_lb_core(x1, y1, z1, x2, y2, z2, ux1, uy1, uz1, ux2, uy2, uz2, e1, e2, B):
    nA = x1.shape[0]
    nB = x2.shape[0]
    nBA = (nA + B - 1) // B
    nBB = (nB + B - 1) // B
    ax0 = np.empty(nBA)
    ax1 = np.empty(nBA)
    ay0 = np.empty(nBA)
    ay1 = np.empty(nBA)
    az0 = np.empty(nBA)
    az1 = np.empty(nBA)
    ae1 = np.empty(nBA)
    for b in range(nBA):
        i0 = b * B
        i1 = min(nA, i0 + B)
        mx0 = min(x1[i0], ux1[i0])
        mx1 = max(x1[i0], ux1[i0])
        my0 = min(y1[i0], uy1[i0])
        my1 = max(y1[i0], uy1[i0])
        mz0 = min(z1[i0], uz1[i0])
        mz1 = max(z1[i0], uz1[i0])
        em = e1[i0]
        for jj in range(i0 + 1, i1):
            v0 = min(x1[jj], ux1[jj])
            v1 = max(x1[jj], ux1[jj])
            if v0 < mx0:
                mx0 = v0
            if v1 > mx1:
                mx1 = v1
            w0 = min(y1[jj], uy1[jj])
            w1 = max(y1[jj], uy1[jj])
            if w0 < my0:
                my0 = w0
            if w1 > my1:
                my1 = w1
            zz0 = min(z1[jj], uz1[jj])
            zz1 = max(z1[jj], uz1[jj])
            if zz0 < mz0:
                mz0 = zz0
            if zz1 > mz1:
                mz1 = zz1
            if e1[jj] > em:
                em = e1[jj]
        ax0[b] = mx0
        ax1[b] = mx1
        ay0[b] = my0
        ay1[b] = my1
        az0[b] = mz0
        az1[b] = mz1
        ae1[b] = em
    bbx0 = np.empty(nBB)
    bbx1 = np.empty(nBB)
    bby0 = np.empty(nBB)
    bby1 = np.empty(nBB)
    bbz0 = np.empty(nBB)
    bbz1 = np.empty(nBB)
    be2 = np.empty(nBB)
    for b in range(nBB):
        i0 = b * B
        i1 = min(nB, i0 + B)
        mx0 = min(x2[i0], ux2[i0])
        mx1 = max(x2[i0], ux2[i0])
        my0 = min(y2[i0], uy2[i0])
        my1 = max(y2[i0], uy2[i0])
        mz0 = min(z2[i0], uz2[i0])
        mz1 = max(z2[i0], uz2[i0])
        em = e2[i0]
        for jj in range(i0 + 1, i1):
            v0 = min(x2[jj], ux2[jj])
            v1 = max(x2[jj], ux2[jj])
            if v0 < mx0:
                mx0 = v0
            if v1 > mx1:
                mx1 = v1
            w0 = min(y2[jj], uy2[jj])
            w1 = max(y2[jj], uy2[jj])
            if w0 < my0:
                my0 = w0
            if w1 > my1:
                my1 = w1
            zz0 = min(z2[jj], uz2[jj])
            zz1 = max(z2[jj], uz2[jj])
            if zz0 < mz0:
                mz0 = zz0
            if zz1 > mz1:
                mz1 = zz1
            if e2[jj] > em:
                em = e2[jj]
        bbx0[b] = mx0
        bbx1[b] = mx1
        bby0[b] = my0
        bby1[b] = my1
        bbz0[b] = mz0
        bbz1[b] = mz1
        be2[b] = em
    best = 1e+300
    SA = max(1, nA // 256)
    SB = max(1, nB // 256)
    for i in range(0, nA, SA):
        for j in range(0, nB, SB):
            dx = x1[i] - x2[j]
            dy = y1[i] - y2[j]
            dz = z1[i] - z2[j]
            d = np.sqrt(dx * dx + dy * dy + dz * dz) - e1[i] - e2[j]
            if d < best:
                best = d
    for ba in range(nBA):
        i0 = ba * B
        i1 = min(nA, i0 + B)
        for bb in range(nBB):
            j0 = bb * B
            j1 = min(nB, j0 + B)
            dx = 0.0
            if ax0[ba] > bbx1[bb]:
                dx = ax0[ba] - bbx1[bb]
            elif bbx0[bb] > ax1[ba]:
                dx = bbx0[bb] - ax1[ba]
            dy = 0.0
            if ay0[ba] > bby1[bb]:
                dy = ay0[ba] - bby1[bb]
            elif bby0[bb] > ay1[ba]:
                dy = bby0[bb] - ay1[ba]
            dz = 0.0
            if az0[ba] > bbz1[bb]:
                dz = az0[ba] - bbz1[bb]
            elif bbz0[bb] > az1[ba]:
                dz = bbz0[bb] - az1[ba]
            bdist = np.sqrt(dx * dx + dy * dy + dz * dz) - ae1[ba] - be2[bb]
            if bdist >= best:
                continue
            for i in range(i0, i1):
                ix0 = min(x1[i], ux1[i])
                ix1 = max(x1[i], ux1[i])
                iy0 = min(y1[i], uy1[i])
                iy1 = max(y1[i], uy1[i])
                iz0 = min(z1[i], uz1[i])
                iz1 = max(z1[i], uz1[i])
                for j in range(j0, j1):
                    jx0 = min(x2[j], ux2[j])
                    jx1 = max(x2[j], ux2[j])
                    if jx0 - ix1 - e1[i] - e2[j] >= best or ix0 - jx1 - e1[i] - e2[j] >= best:
                        continue
                    ux = ux1[i] - x1[i]
                    uy = uy1[i] - y1[i]
                    uz = uz1[i] - z1[i]
                    vx = ux2[j] - x2[j]
                    vy = uy2[j] - y2[j]
                    vz = uz2[j] - z2[j]
                    wx = x1[i] - x2[j]
                    wy = y1[i] - y2[j]
                    wz = z1[i] - z2[j]
                    a = ux * ux + uy * uy + uz * uz
                    b_ = ux * vx + uy * vy + uz * vz
                    c = vx * vx + vy * vy + vz * vz
                    d_ = ux * wx + uy * wy + uz * wz
                    e = vx * wx + vy * wy + vz * wz
                    D = a * c - b_ * b_
                    if D > 1e-30:
                        s = (b_ * e - c * d_) / D
                        t = (a * e - b_ * d_) / D
                    else:
                        s = 0.0
                        t = e / c if c > 1e-30 else 0.0
                    if s < 0.0:
                        s = 0.0
                        t = e / c if c > 1e-30 else 0.0
                    elif s > 1.0:
                        s = 1.0
                        t = (e + b_) / c if c > 1e-30 else 0.0
                    if t < 0.0:
                        t = 0.0
                        ss = -d_ / a if a > 1e-30 else 0.0
                        s = 0.0 if ss < 0.0 else 1.0 if ss > 1.0 else ss
                    elif t > 1.0:
                        t = 1.0
                        ss = (b_ - d_) / a if a > 1e-30 else 0.0
                        s = 0.0 if ss < 0.0 else 1.0 if ss > 1.0 else ss
                    rx = wx + s * ux - t * vx
                    ry = wy + s * uy - t * vy
                    rz = wz + s * uz - t * vz
                    val = np.sqrt(rx * rx + ry * ry + rz * rz) - e1[i] - e2[j]
                    if val < best:
                        best = val
    return best

def segment_local_eps(V, Mid, max_seam=0.0):
    A = V
    B = np.roll(V, -1, axis=0)
    AB = B - A
    t = np.sum((Mid - A) * AB, axis=1) / np.maximum(np.sum(AB * AB, axis=1), 1e-30)
    t = np.clip(t, 0.0, 1.0)
    proj = A + t[:, None] * AB
    d = np.linalg.norm(Mid - proj, axis=1)
    return 2.0 * d + max_seam + 1e-11

def curve_separation_interval(V1, Mid1, V2, Mid2, max_seam=0.0):
    e1 = np.ascontiguousarray(segment_local_eps(V1, Mid1, max_seam), dtype=np.float64)
    e2 = np.ascontiguousarray(segment_local_eps(V2, Mid2, max_seam), dtype=np.float64)
    V1c = np.ascontiguousarray(V1, dtype=np.float64)
    V2c = np.ascontiguousarray(V2, dtype=np.float64)
    u1 = np.roll(V1c, -1, axis=0)
    u2 = np.roll(V2c, -1, axis=0)
    lb = float(dmin_lb_core(V1c[:, 0], V1c[:, 1], V1c[:, 2], V2c[:, 0], V2c[:, 1], V2c[:, 2], u1[:, 0], u1[:, 1], u1[:, 2], u2[:, 0], u2[:, 1], u2[:, 2], e1, e2, 16))
    dmin_poly = min_dist_tiled(V1c, V2c, Bsize=8)
    ub = float(dmin_poly + np.max(e1) + np.max(e2))
    return (lb, ub, float(np.mean(e1) + np.mean(e2)))
