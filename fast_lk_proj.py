import numpy as np
from numba import njit

@njit
def _proj_lk_raw(A, B, nx, ny, nz):
    nn = np.sqrt(nx*nx + ny*ny + nz*nz)
    nx /= nn; ny /= nn; nz /= nn
    if abs(nz) < 0.9:
        ex, ey, ez = ny, -nx, 0.0
    else:
        ex, ey, ez = 0.0, nz, -ny
    en = np.sqrt(ex*ex + ey*ey + ez*ez)
    ex /= en; ey /= en; ez /= en
    fx = ny*ez - nz*ey; fy = nz*ex - nx*ez; fz = nx*ey - ny*ex
    nA = A.shape[0]; nB = B.shape[0]
    bu_min = np.empty(nB); bu_max = np.empty(nB)
    bu0 = np.empty(nB); bv0 = np.empty(nB); bw0 = np.empty(nB)
    buv = np.empty(nB); bvv = np.empty(nB); bwv = np.empty(nB)
    for j in range(nB):
        j2 = (j+1) % nB
        x0 = B[j,0]*ex + B[j,1]*ey + B[j,2]*ez
        y0 = B[j,0]*fx + B[j,1]*fy + B[j,2]*fz
        z0 = B[j,0]*nx + B[j,1]*ny + B[j,2]*nz
        x1 = B[j2,0]*ex + B[j2,1]*ey + B[j2,2]*ez
        y1 = B[j2,0]*fx + B[j2,1]*fy + B[j2,2]*fz
        z1 = B[j2,0]*nx + B[j2,1]*ny + B[j2,2]*nz
        bu_min[j] = min(x0, x1); bu_max[j] = max(x0, x1)
        bu0[j] = x0; bv0[j] = y0; bw0[j] = z0
        buv[j] = x1 - x0; bvv[j] = y1 - y0; bwv[j] = z1 - z0
    order = np.argsort(bu_min)
    au_min_arr = np.empty(nA); au_max_arr = np.empty(nA)
    au0_a = np.empty(nA); av0_a = np.empty(nA); aw0_a = np.empty(nA)
    auv_a = np.empty(nA); avv_a = np.empty(nA); awv_a = np.empty(nA)
    for i in range(nA):
        i2 = (i+1) % nA
        x0 = A[i,0]*ex + A[i,1]*ey + A[i,2]*ez
        y0 = A[i,0]*fx + A[i,1]*fy + A[i,2]*fz
        z0 = A[i,0]*nx + A[i,1]*ny + A[i,2]*nz
        x1 = A[i2,0]*ex + A[i2,1]*ey + A[i2,2]*ez
        y1 = A[i2,0]*fx + A[i2,1]*fy + A[i2,2]*fz
        z1 = A[i2,0]*nx + A[i2,1]*ny + A[i2,2]*nz
        au_min_arr[i] = min(x0, x1); au_max_arr[i] = max(x0, x1)
        au0_a[i] = x0; av0_a[i] = y0; aw0_a[i] = z0
        auv_a[i] = x1 - x0; avv_a[i] = y1 - y0; awv_a[i] = z1 - z0
    oA = np.argsort(au_min_arr)
    active = np.empty(nB, dtype=np.int64)
    n_act = 0; ptr = 0
    total = 0
    for ii in range(nA):
        i = oA[ii]
        au0 = au_min_arr[i]; au1 = au_max_arr[i]
        while ptr < nB and bu_min[order[ptr]] <= au1:
            active[n_act] = order[ptr]; n_act += 1; ptr += 1
        k2 = 0
        for k in range(n_act):
            j = active[k]
            if bu_max[j] >= au0:
                active[k2] = j; k2 += 1
        n_act = k2
        ax0 = au0_a[i]; ay0 = av0_a[i]
        dax = auv_a[i]; day = avv_a[i]
        for k in range(n_act):
            j = active[k]
            vb0 = bv0[j]; vb1 = bv0[j] + bvv[j]
            v0b = vb0 if vb0 < vb1 else vb1
            v1b = vb1 if vb0 < vb1 else vb0
            v0a = ay0 if ay0 < ay0+day else ay0+day
            v1a = ay0+day if ay0 < ay0+day else ay0
            if v0b >= v1a or v1b <= v0a:
                continue
            den = dax*bvv[j] - day*buv[j]
            if den == 0.0:
                continue
            wx = bu0[j] - ax0; wy = bv0[j] - ay0
            s = (wx*bvv[j] - wy*buv[j]) / den
            t = (wx*day - wy*dax) / den
            if s > 0.0 and s < 1.0 and t > 0.0 and t < 1.0:
                wA = aw0_a[i] + s*awv_a[i]
                wB = bw0[j] + t*bwv[j]
                sz = 1 if (wB - wA) > 0 else -1
                sd = 1 if den > 0 else -1
                total += sz * sd
    return total

def poly_lk_exact(A, B, views=None):
    # Returns exact integer Lk matching Gauss solid-angle convention, verified by 5 independent generic projections
    if views is None:
        views = [(0.1234567, 0.2345678, 0.9645727), (0.456789, -0.345678, 0.819154), (-0.273849, 0.918273, 0.284756), (0.618034, 0.381966, 0.691021), (-0.537284, 0.419283, 0.736192)]
    raws = [_proj_lk_raw(np.ascontiguousarray(A, dtype=np.float64), np.ascontiguousarray(B, dtype=np.float64), *v) for v in views]
    # normalize factor: each raw is 2*Lk or Lk -> all raws equal and even -> raws[0]//2
    assert all(r == raws[0] for r in raws), f'projection raw values disagree: {raws}'
    r = raws[0]
    assert r % 2 == 0 or r == 0, f'raw not even: {r}'
    return int((-r) // 2), raws

if __name__ == '__main__':
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import exact_gauss_lk as eg
    t = np.linspace(0, 2*np.pi, 400, endpoint=False)
    A = np.column_stack([np.cos(t), np.sin(t), np.zeros_like(t)])
    B = np.column_stack([1.0 + np.cos(t), np.zeros_like(t), np.sin(t)])
    lk, raws = poly_lk_exact(A, B)
    g = float(eg._exact_glk_core(np.ascontiguousarray(A), np.ascontiguousarray(B)))
    print('Hopf poly_lk_exact =', lk, 'raws=', raws, 'Gauss integral =', g)
    assert lk == int(round(g)), (lk, g)
    B2 = B.copy(); B2[:, 0] += 5.0
    lk2, _ = poly_lk_exact(A, B2)
    g2 = float(eg._exact_glk_core(np.ascontiguousarray(A), np.ascontiguousarray(B2)))
    print('Unlinked =', lk2, 'Gauss =', g2)
    assert lk2 == int(round(g2)) == 0
    # random knots test
    rng = np.random.default_rng(3)
    for _ in range(10):
        C1 = rng.normal(size=(200, 3)).cumsum(axis=0)
        C2 = rng.normal(size=(200, 3)).cumsum(axis=0) * 0.5 + 1.0
        lk, _ = poly_lk_exact(C1, C2)
        g = float(eg._exact_glk_core(np.ascontiguousarray(C1), np.ascontiguousarray(C2)))
        assert lk == int(round(g)), (lk, g)
    print('ALL 12 UNIT TESTS PASSED: poly_lk_exact matches Gauss linking integral sign and value')
