import numpy as np
import shapely
from shapely.strtree import STRtree
NORMS = np.array([[0.1234567, 0.2345678, 0.9647259], [-0.3456789, 0.8765432, 0.3456781], [0.8761234, -0.2345123, -0.4234567], [-0.5123456, -0.4321654, 0.7412345], [0.3141592, -0.9265358, 0.2071888]], dtype=float)
NORMS = NORMS / np.linalg.norm(NORMS, axis=1, keepdims=True)

def basis_for(n):
    n = n / np.linalg.norm(n)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(n, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return (e1, e2, n)

def link_one_vec(A, B, n):
    e1, e2, n = basis_for(n)
    nA, nB = (len(A), len(B))
    A2 = np.empty((nA, 2))
    B2 = np.empty((nB, 2))
    A2[:, 0] = A @ e1
    A2[:, 1] = A @ e2
    B2[:, 0] = B @ e1
    B2[:, 1] = B @ e2
    Ahp = A @ n
    Bhp = B @ n
    segsA = np.stack([A2, np.roll(A2, -1, axis=0)], axis=1)
    segsB = np.stack([B2, np.roll(B2, -1, axis=0)], axis=1)
    geomsB = shapely.linestrings(segsB)
    geomsA = shapely.linestrings(segsA)
    treeB = STRtree(geomsB)
    idxA, idxB = treeB.query(geomsA, predicate='intersects')
    if len(idxA) == 0:
        return (0.0, 0, 0)
    a0 = A2[idxA]
    da = A2[(idxA + 1) % nA] - a0
    b0 = B2[idxB]
    db = B2[(idxB + 1) % nB] - b0
    den = da[:, 0] * db[:, 1] - da[:, 1] * db[:, 0]
    nonpar = np.abs(den) > 1e-16
    n_deg_parallel = int(np.sum(~nonpar))
    if np.any(nonpar):
        da_v = da[nonpar]
        db_v = db[nonpar]
        den_v = den[nonpar]
        a0_v = a0[nonpar]
        b0_v = b0[nonpar]
        r = b0_v - a0_v
        s = (r[:, 0] * db_v[:, 1] - r[:, 1] * db_v[:, 0]) / den_v
        t = (r[:, 0] * da_v[:, 1] - r[:, 1] * da_v[:, 0]) / den_v
        near_seg = (s >= -1e-09) & (s <= 1.0 + 1e-09) & (t >= -1e-09) & (t <= 1.0 + 1e-09)
        s = s[near_seg]
        t = t[near_seg]
        idxA_v = idxA[nonpar][near_seg]
        idxB_v = idxB[nonpar][near_seg]
        eps = 1e-09
        graze_mask = (s < eps) | (s > 1.0 - eps) | (t < eps) | (t > 1.0 - eps)
        n_graze = int(np.sum(graze_mask))
        keep = ~graze_mask
        s_k = s[keep]
        t_k = t[keep]
        ia_k = idxA_v[keep]
        ib_k = idxB_v[keep]
        zA = Ahp[ia_k] + s_k * (Ahp[(ia_k + 1) % nA] - Ahp[ia_k])
        zB = Bhp[ib_k] + t_k * (Bhp[(ib_k + 1) % nB] - Bhp[ib_k])
        tie_mask = np.abs(zA - zB) < 1e-08
        n_tie = int(np.sum(tie_mask))
        final = ~tie_mask
        ia_f = ia_k[final]
        ib_f = ib_k[final]
        zA_f = zA[final]
        zB_f = zB[final]
        TA = A[(ia_f + 1) % nA] - A[ia_f]
        TB = B[(ib_f + 1) % nB] - B[ib_f]
        cr_AB = np.cross(TA, TB)
        dc_AB = cr_AB @ n
        sign_cross = np.where(zA_f > zB_f, np.sign(dc_AB), -np.sign(dc_AB))
        n_zero_cross = int(np.sum(np.abs(dc_AB) < 1e-30))
        total = float(0.5 * np.sum(sign_cross))
        n_deg = n_deg_parallel + n_graze + n_tie + n_zero_cross
        return (total, n_deg, int(len(ia_f)))
    return (0.0, n_deg_parallel, 0)

def certify_pair_vec(A, B, n_normals=5):
    vals = []
    deg = 0
    for m in range(n_normals):
        v, dg, _ = link_one_vec(A, B, NORMS[m])
        vals.append(v)
        deg += dg
    vrev, dgr, _ = link_one_vec(B, A, NORMS[0])
    deg += dgr
    all_int = all((abs(v - round(v)) < 1e-09 for v in vals)) and abs(vrev - round(vrev)) < 1e-09
    agree = all((abs(v - vals[0]) < 1e-09 for v in vals))
    sym_ok = abs(vrev - vals[0]) < 1e-09
    ok = deg == 0 and all_int and agree and sym_ok
    return (int(round(vals[0])), bool(ok))

def certify_orbit_vec(A, B, C):
    L12, ok12 = certify_pair_vec(A, B, 5)
    L13, ok13 = certify_pair_vec(A, C, 5)
    L23, ok23 = certify_pair_vec(B, C, 5)
    return (L12, L13, L23, bool(ok12 and ok13 and ok23))
