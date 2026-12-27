import numpy as np
from numba import njit

@njit
def dmin_core(x1, y1, z1, x2, y2, z2, ux1, uy1, uz1, ux2, uy2, uz2, B):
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
    for b in range(nBA):
        i0 = b * B
        i1 = min(nA, i0 + B)
        mx0 = x1[i0] if x1[i0] < ux1[i0] else ux1[i0]
        mx1 = x1[i0] if x1[i0] > ux1[i0] else ux1[i0]
        my0 = y1[i0] if y1[i0] < uy1[i0] else uy1[i0]
        my1 = y1[i0] if y1[i0] > uy1[i0] else uy1[i0]
        mz0 = z1[i0] if z1[i0] < uz1[i0] else uz1[i0]
        mz1 = z1[i0] if z1[i0] > uz1[i0] else uz1[i0]
        for jj in range(i0 + 1, i1):
            v0 = x1[jj] if x1[jj] < ux1[jj] else ux1[jj]
            v1 = x1[jj] if x1[jj] > ux1[jj] else ux1[jj]
            if v0 < mx0:
                mx0 = v0
            if v1 > mx1:
                mx1 = v1
            w0 = y1[jj] if y1[jj] < uy1[jj] else uy1[jj]
            w1 = y1[jj] if y1[jj] > uy1[jj] else uy1[jj]
            if w0 < my0:
                my0 = w0
            if w1 > my1:
                my1 = w1
            zz0 = z1[jj] if z1[jj] < uz1[jj] else uz1[jj]
            zz1 = z1[jj] if z1[jj] > uz1[jj] else uz1[jj]
            if zz0 < mz0:
                mz0 = zz0
            if zz1 > mz1:
                mz1 = zz1
        ax0[b] = mx0
        ax1[b] = mx1
        ay0[b] = my0
        ay1[b] = my1
        az0[b] = mz0
        az1[b] = mz1
    bbx0 = np.empty(nBB)
    bbx1 = np.empty(nBB)
    bby0 = np.empty(nBB)
    bby1 = np.empty(nBB)
    bbz0 = np.empty(nBB)
    bbz1 = np.empty(nBB)
    for b in range(nBB):
        i0 = b * B
        i1 = min(nB, i0 + B)
        mx0 = x2[i0] if x2[i0] < ux2[i0] else ux2[i0]
        mx1 = x2[i0] if x2[i0] > ux2[i0] else ux2[i0]
        my0 = y2[i0] if y2[i0] < uy2[i0] else uy2[i0]
        my1 = y2[i0] if y2[i0] > uy2[i0] else uy2[i0]
        mz0 = z2[i0] if z2[i0] < uz2[i0] else uz2[i0]
        mz1 = z2[i0] if z2[i0] > uz2[i0] else uz2[i0]
        for jj in range(i0 + 1, i1):
            v0 = x2[jj] if x2[jj] < ux2[jj] else ux2[jj]
            v1 = x2[jj] if x2[jj] > ux2[jj] else ux2[jj]
            if v0 < mx0:
                mx0 = v0
            if v1 > mx1:
                mx1 = v1
            w0 = y2[jj] if y2[jj] < uy2[jj] else uy2[jj]
            w1 = y2[jj] if y2[jj] > uy2[jj] else uy2[jj]
            if w0 < my0:
                my0 = w0
            if w1 > my1:
                my1 = w1
            zz0 = z2[jj] if z2[jj] < uz2[jj] else uz2[jj]
            zz1 = z2[jj] if z2[jj] > uz2[jj] else uz2[jj]
            if zz0 < mz0:
                mz0 = zz0
            if zz1 > mz1:
                mz1 = zz1
        bbx0[b] = mx0
        bbx1[b] = mx1
        bby0[b] = my0
        bby1[b] = my1
        bbz0[b] = mz0
        bbz1[b] = mz1
    SA = max(1, nA // 256)
    SB = max(1, nB // 256)
    best = 1e+300
    for i in range(0, nA, SA):
        for j in range(0, nB, SB):
            dx = x1[i] - x2[j]
            dy = y1[i] - y2[j]
            dz = z1[i] - z2[j]
            dd = dx * dx + dy * dy + dz * dz
            if dd < best * best:
                best = np.sqrt(dd)
    best *= 1.0001
    for ba in range(nBA):
        i0 = ba * B
        i1 = min(nA, i0 + B)
        for bb in range(nBB):
            dx = 0.0
            if ax0[ba] > bbx1[bb]:
                dx = ax0[ba] - bbx1[bb]
            elif bbx0[bb] > ax1[ba]:
                dx = bbx0[bb] - ax1[ba]
            if dx >= best:
                continue
            dy = 0.0
            if ay0[ba] > bby1[bb]:
                dy = ay0[ba] - bby1[bb]
            elif bby0[bb] > ay1[ba]:
                dy = bby0[bb] - ay1[ba]
            if dx * dx + dy * dy >= best * best:
                continue
            dz = 0.0
            if az0[ba] > bbz1[bb]:
                dz = az0[ba] - bbz1[bb]
            elif bbz0[bb] > az1[ba]:
                dz = bbz0[bb] - az1[ba]
            if dx * dx + dy * dy + dz * dz >= best * best:
                continue
            j0 = bb * B
            j1 = min(nB, j0 + B)
            for i in range(i0, i1):
                ix0 = x1[i] if x1[i] < ux1[i] else ux1[i]
                ix1 = x1[i] if x1[i] > ux1[i] else ux1[i]
                iy0 = y1[i] if y1[i] < uy1[i] else uy1[i]
                iy1 = y1[i] if y1[i] > uy1[i] else uy1[i]
                iz0 = z1[i] if z1[i] < uz1[i] else uz1[i]
                iz1 = z1[i] if z1[i] > uz1[i] else uz1[i]
                for j in range(j0, j1):
                    jx0 = x2[j] if x2[j] < ux2[j] else ux2[j]
                    jx1 = x2[j] if x2[j] > ux2[j] else ux2[j]
                    if jx0 - ix1 >= best or ix0 - jx1 >= best:
                        continue
                    jy0 = y2[j] if y2[j] < uy2[j] else uy2[j]
                    jy1 = y2[j] if y2[j] > uy2[j] else uy2[j]
                    if jy0 - iy1 >= best or iy0 - jy1 >= best:
                        continue
                    jz0 = z2[j] if z2[j] < uz2[j] else uz2[j]
                    jz1 = z2[j] if z2[j] > uz2[j] else uz2[j]
                    if jz0 - iz1 >= best or iz0 - jz1 >= best:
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
                    dist2 = rx * rx + ry * ry + rz * rz
                    if dist2 < best * best:
                        best = np.sqrt(dist2)
    return best

def min_dist_tiled(A, B, Bsize=32):
    A = np.ascontiguousarray(A, dtype=np.float64)
    B = np.ascontiguousarray(B, dtype=np.float64)
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        return np.nan
    A2 = np.roll(A, -1, axis=0)
    B2 = np.roll(B, -1, axis=0)
    return float(dmin_core(A[:, 0], A[:, 1], A[:, 2], B[:, 0], B[:, 1], B[:, 2], A2[:, 0], A2[:, 1], A2[:, 2], B2[:, 0], B2[:, 1], B2[:, 2], Bsize))
