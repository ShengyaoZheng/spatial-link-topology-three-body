import numpy as np
from numba import njit
from dop853_flow import D_A, D_B, D_E3, D_E5, rhs_state

@njit
def _h_pos(z, f0, y1, f1, h, u, out):
    u2 = u * u
    u3 = u2 * u
    c0 = 2.0 * u3 - 3.0 * u2 + 1.0
    c1 = u3 - 2.0 * u2 + u
    c2 = -2.0 * u3 + 3.0 * u2
    c3 = u3 - u2
    for b in range(9):
        out[b] = c0 * z[b] + c1 * h * f0[b] + c2 * y1[b] + c3 * h * f1[b]

@njit
def _refine_step_into(z, f0, y1, f1, h, tol, max_depth, us_out, es_out, st_ua, st_ub, st_dep, za, zb, fa, fb):
    za[0:9] = z[0:9]
    zb[0:9] = y1[0:9]
    st_ua[0] = 0.0
    st_ub[0] = 1.0
    st_dep[0] = 0
    sp = 1
    nout = 0
    cap = us_out.shape[0] - 2
    while sp > 0:
        sp -= 1
        ua = st_ua[sp]
        ub = st_ub[sp]
        dep = st_dep[sp]
        _h_pos(z, f0, y1, f1, h, ua, za)
        _h_pos(z, f0, y1, f1, h, ub, zb)
        span = ub - ua
        hsub = h * span
        for b in range(9):
            ua2 = ua * ua
            ub2 = ub * ub
            dua = (6.0 * ua2 - 6.0 * ua) * (z[b] - y1[b]) + (3.0 * ua2 - 4.0 * ua + 1.0) * (h * f0[b]) + (3.0 * ua2 - 2.0 * ua) * (h * f1[b])
            dub = (6.0 * ub2 - 6.0 * ub) * (z[b] - y1[b]) + (3.0 * ub2 - 4.0 * ub + 1.0) * (h * f0[b]) + (3.0 * ub2 - 2.0 * ub) * (h * f1[b])
            fa[b] = dua / h
            fb[b] = dub / h
        dm = 0.0
        for q in range(3):
            s = 0.25 * (q + 1)
            s2 = s * s
            s3 = s2 * s
            c0 = 2.0 * s3 - 3.0 * s2 + 1.0
            c1 = s3 - 2.0 * s2 + s
            c2 = -2.0 * s3 + 3.0 * s2
            c3 = s3 - s2
            for body in range(3):
                j = 3 * body
                ax = za[j]
                ay = za[j + 1]
                az = za[j + 2]
                bx = zb[j]
                by = zb[j + 1]
                bz = zb[j + 2]
                px = c0 * ax + c1 * hsub * fa[j] + c2 * bx + c3 * hsub * fb[j]
                py = c0 * ay + c1 * hsub * fa[j + 1] + c2 * by + c3 * hsub * fb[j + 1]
                pz = c0 * az + c1 * hsub * fa[j + 2] + c2 * bz + c3 * hsub * fb[j + 2]
                vx = bx - ax
                vy = by - ay
                vz = bz - az
                wx = px - ax
                wy = py - ay
                wz = pz - az
                vv = vx * vx + vy * vy + vz * vz
                tpar = 0.0 if vv <= 1e-300 else (wx * vx + wy * vy + wz * vz) / vv
                if tpar < 0.0:
                    tpar = 0.0
                elif tpar > 1.0:
                    tpar = 1.0
                dx = wx - tpar * vx
                dy = wy - tpar * vy
                dz = wz - tpar * vz
                dd = np.sqrt(dx * dx + dy * dy + dz * dz)
                if dd > dm:
                    dm = dd
        if dm <= tol or dep >= max_depth or nout >= cap:
            if nout < us_out.shape[0]:
                us_out[nout] = ub
                es_out[nout] = 2.0 * dm
                nout += 1
        elif sp + 2 < 126:
            um = 0.5 * (ua + ub)
            st_ua[sp] = um
            st_ub[sp] = ub
            st_dep[sp] = dep + 1
            sp += 1
            st_ua[sp] = ua
            st_ub[sp] = um
            st_dep[sp] = dep + 1
            sp += 1
    return nout

@njit
def orbit_polyline_fast(xnodes, T, m3, tol, rtol=1e-12, atol=1e-14, max_steps_seg=40000, max_total_pts=250000, max_depth=14):
    K = xnodes.shape[0]
    hs = T / K
    n = 18
    Vpos = np.empty((3, max_total_pts, 3))
    Eall = np.empty(max_total_pts)
    nv = 0
    z = np.empty(n)
    Kmat = np.zeros((13, n))
    ystage = np.empty(n)
    kbuf = np.empty(n)
    ynew = np.empty(n)
    ptbuf = np.empty(n)
    us_sub = np.empty(4096)
    es_sub = np.empty(4096)
    st_ua = np.empty(128)
    st_ub = np.empty(128)
    st_dep = np.empty(128, dtype=np.int64)
    za = np.empty(9)
    zb = np.empty(9)
    fa = np.empty(9)
    fb = np.empty(9)
    max_seam = 0.0
    max_steps_ok = True
    for k in range(K):
        for i in range(n):
            z[i] = xnodes[k, i]
        if nv == 0:
            for b in range(3):
                Vpos[b, nv, 0] = z[3 * b]
                Vpos[b, nv, 1] = z[3 * b + 1]
                Vpos[b, nv, 2] = z[3 * b + 2]
            Eall[nv] = 0.0
            nv += 1
        t = 0.0
        dt_free = hs / 100.0
        if dt_free <= 0.0:
            dt_free = 1e-05
        nsteps = 0
        while t < hs - 1e-14 * abs(hs):
            if nsteps >= max_steps_seg or nv >= max_total_pts - 5000:
                max_steps_ok = False
                break
            nsteps += 1
            hstep = dt_free
            if t + hstep > hs:
                hstep = hs - t
            for s in range(12):
                for i in range(n):
                    acc = 0.0
                    for q in range(s):
                        a = D_A[s, q]
                        if a != 0.0:
                            acc += a * Kmat[q, i]
                    ystage[i] = z[i] + hstep * acc
                if not rhs_state(ystage, m3, Kmat[s]):
                    return (Vpos[:, :0, :], Eall[:0], 0, np.inf, False)
            for i in range(n):
                acc = 0.0
                for q in range(12):
                    acc += D_B[q] * Kmat[q, i]
                ynew[i] = z[i] + hstep * acc
            if not rhs_state(ynew, m3, kbuf):
                return (Vpos[:, :0, :], Eall[:0], 0, np.inf, False)
            for i in range(n):
                Kmat[12, i] = kbuf[i]
            sc5 = 0.0
            sc3 = 0.0
            for i in range(18):
                e5 = 0.0
                e3 = 0.0
                for q in range(13):
                    e5 += D_E5[q] * Kmat[q, i]
                    e3 += D_E3[q] * Kmat[q, i]
                sc = atol + rtol * max(abs(z[i]), abs(ynew[i]))
                sc5 += (e5 * hstep / sc) ** 2
                sc3 += (e3 * hstep / sc) ** 2
            err = 0.0 if sc5 == 0.0 and sc3 == 0.0 else sc5 / np.sqrt((sc5 + 0.01 * sc3) * 18.0)
            if err <= 1.0:
                nsub = _refine_step_into(z, Kmat[0], ynew, kbuf, hstep, tol, max_depth, us_sub, es_sub, st_ua, st_ub, st_dep, za, zb, fa, fb)
                for q in range(nsub):
                    if nv >= max_total_pts - 5:
                        max_steps_ok = False
                        break
                    uu = us_sub[q]
                    _h_pos(z, Kmat[0], ynew, kbuf, hstep, uu, ptbuf)
                    for b in range(3):
                        Vpos[b, nv, 0] = ptbuf[3 * b]
                        Vpos[b, nv, 1] = ptbuf[3 * b + 1]
                        Vpos[b, nv, 2] = ptbuf[3 * b + 2]
                    Eall[nv] = es_sub[q]
                    nv += 1
                for i in range(n):
                    z[i] = ynew[i]
                t += hstep
                fac = 5.0 if err == 0.0 else min(5.0, max(0.2, 0.9 * (1.0 / err) ** 0.125))
                dt_free = hstep * fac
            else:
                fac = max(0.1, min(0.5, 0.9 * (1.0 / err) ** 0.25))
                dt_free = hstep * fac
            if not max_steps_ok:
                break
        if not max_steps_ok:
            return (Vpos[:, :0, :], Eall[:0], 0, np.inf, False)
        xnext = xnodes[(k + 1) % K]
        jmp = 0.0
        for i in range(9):
            d = abs(z[i] - xnext[i])
            if d > jmp:
                jmp = d
        if jmp > max_seam:
            max_seam = jmp
        if k < K - 1:
            if nv >= max_total_pts - 5:
                return (Vpos[:, :0, :], Eall[:0], 0, np.inf, False)
            for b in range(3):
                Vpos[b, nv, 0] = xnext[3 * b]
                Vpos[b, nv, 1] = xnext[3 * b + 1]
                Vpos[b, nv, 2] = xnext[3 * b + 2]
            Eall[nv] = jmp + 1e-12
            nv += 1
        Eall[0] = jmp + 1e-12
    Vout = Vpos[:, :nv, :].copy()
    Eout = np.empty(nv)
    for j in range(nv):
        Eout[j] = Eall[j]
    return (Vout, Eout, nv, max_seam, max_seam < 0.001)
