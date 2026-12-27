import numpy as np
from numba import njit
D_C = np.array([0.0, 0.05260015195876773, 0.0789002279381516, 0.1183503419072274, 0.2816496580927726, 0.3333333333333333, 0.25, 0.3076923076923077, 0.6512820512820513, 0.6, 0.8571428571428571, 1.0, 1.0, 0.1, 0.2, 0.7777777777777778], dtype=np.float64)
D_A = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.05260015195876773, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0197250569845379, 0.0591751709536137, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.02958758547680685, 0.0, 0.08876275643042054, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.2413651341592667, 0.0, -0.8845494793282861, 0.924834003261792, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.037037037037037035, 0.0, 0.0, 0.17082860872947386, 0.12546768756682242, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.037109375, 0.0, 0.0, 0.17025221101954405, 0.06021653898045596, -0.017578125, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.03709200011850479, 0.0, 0.0, 0.17038392571223998, 0.10726203044637328, -0.015319437748624402, 0.008273789163814023, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.6241109587160757, 0.0, 0.0, -3.3608926294469414, -0.868219346841726, 27.59209969944671, 20.154067550477894, -43.48988418106996, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.47766253643826434, 0.0, 0.0, -2.4881146199716677, -0.590290826836843, 21.230051448181193, 15.279233632882423, -33.28821096898486, -0.020331201708508627, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [-0.9371424300859873, 0.0, 0.0, 5.186372428844064, 1.0914373489967295, -8.149787010746927, -18.52006565999696, 22.739487099350505, 2.4936055526796523, -3.0467644718982196, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [2.273310147516538, 0.0, 0.0, -10.53449546673725, -2.0008720582248625, -17.9589318631188, 27.94888452941996, -2.8589982771350235, -8.87285693353063, 12.360567175794303, 0.6433927460157636, 0.0, 0.0, 0.0, 0.0, 0.0], [0.054293734116568765, 0.0, 0.0, 0.0, 0.0, 4.450312892752409, 1.8915178993145003, -5.801203960010585, 0.3111643669578199, -0.1521609496625161, 0.20136540080403034, 0.04471061572777259, 0.0, 0.0, 0.0, 0.0], [0.056167502283047954, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25350021021662483, -0.2462390374708025, -0.12419142326381637, 0.15329179827876568, 0.00820105229563469, 0.007567897660545699, -0.008298, 0.0, 0.0, 0.0], [0.03183464816350214, 0.0, 0.0, 0.0, 0.0, 0.028300909672366776, 0.053541988307438566, -0.05492374857139099, 0.0, 0.0, -0.00010834732869724932, 0.0003825710908356584, -0.00034046500868740456, 0.1413124436746325, 0.0, 0.0], [-0.42889630158379194, 0.0, 0.0, 0.0, 0.0, -4.697621415361164, 7.683421196062599, 4.06898981839711, 0.3567271874552811, 0.0, 0.0, 0.0, -0.0013990241651590145, 2.9475147891527724, -9.15095847217987, 0.0]], dtype=np.float64)
D_B = np.array([0.054293734116568765, 0.0, 0.0, 0.0, 0.0, 4.450312892752409, 1.8915178993145003, -5.801203960010585, 0.3111643669578199, -0.1521609496625161, 0.20136540080403034, 0.04471061572777259], dtype=np.float64)
D_E3 = np.array([-0.18980075407240762, 0.0, 0.0, 0.0, 0.0, 4.450312892752409, 1.8915178993145003, -5.801203960010585, -0.4226823213237919, -0.1521609496625161, 0.20136540080403034, 0.02265179219836082, 0.0], dtype=np.float64)
D_E5 = np.array([0.01312004499419488, 0.0, 0.0, 0.0, 0.0, -1.2251564463762044, -0.4957589496572502, 1.6643771824549864, -0.35032884874997366, 0.3341791187130175, 0.08192320648511571, -0.022355307863886294, 0.0], dtype=np.float64)

@njit
def rhs_state(y, m3, out):
    out[0] = y[9]
    out[1] = y[10]
    out[2] = y[11]
    out[3] = y[12]
    out[4] = y[13]
    out[5] = y[14]
    out[6] = y[15]
    out[7] = y[16]
    out[8] = y[17]
    ax0 = 0.0
    ay0 = 0.0
    az0 = 0.0
    ax1 = 0.0
    ay1 = 0.0
    az1 = 0.0
    ax2 = 0.0
    ay2 = 0.0
    az2 = 0.0
    dx = y[3] - y[0]
    dy = y[4] - y[1]
    dz = y[5] - y[2]
    r2 = dx * dx + dy * dy + dz * dz
    if r2 < 1e-20:
        return False
    ir3 = 1.0 / (r2 * np.sqrt(r2))
    ax0 += dx * ir3
    ay0 += dy * ir3
    az0 += dz * ir3
    ax1 -= dx * ir3
    ay1 -= dy * ir3
    az1 -= dz * ir3
    dx = y[6] - y[0]
    dy = y[7] - y[1]
    dz = y[8] - y[2]
    r2 = dx * dx + dy * dy + dz * dz
    if r2 < 1e-20:
        return False
    ir3 = 1.0 / (r2 * np.sqrt(r2))
    ax0 += m3 * dx * ir3
    ay0 += m3 * dy * ir3
    az0 += m3 * dz * ir3
    ax2 -= dx * ir3
    ay2 -= dy * ir3
    az2 -= dz * ir3
    dx = y[6] - y[3]
    dy = y[7] - y[4]
    dz = y[8] - y[5]
    r2 = dx * dx + dy * dy + dz * dz
    if r2 < 1e-20:
        return False
    ir3 = 1.0 / (r2 * np.sqrt(r2))
    ax1 += m3 * dx * ir3
    ay1 += m3 * dy * ir3
    az1 += m3 * dz * ir3
    ax2 -= dx * ir3
    ay2 -= dy * ir3
    az2 -= dz * ir3
    out[9] = ax0
    out[10] = ay0
    out[11] = az0
    out[12] = ax1
    out[13] = ay1
    out[14] = az1
    out[15] = ax2
    out[16] = ay2
    out[17] = az2
    return True

@njit
def rhs_var(z, m3, out, with_phi):
    if not rhs_state(z, m3, out):
        return False
    if not with_phi:
        return True
    G = np.zeros((9, 9))
    for b1 in range(3):
        r1x = z[3 * b1]
        r1y = z[3 * b1 + 1]
        r1z = z[3 * b1 + 2]
        for b2 in range(3):
            if b1 == b2:
                continue
            m2 = 1.0 if b2 < 2 else m3
            dx = z[3 * b2] - r1x
            dy = z[3 * b2 + 1] - r1y
            dz = z[3 * b2 + 2] - r1z
            r2 = dx * dx + dy * dy + dz * dz
            if r2 < 1e-20:
                return False
            ir3 = m2 / (r2 * np.sqrt(r2))
            invr = 1.0 / r2
            g00 = ir3 * (3.0 * dx * dx * invr - 1.0)
            g11 = ir3 * (3.0 * dy * dy * invr - 1.0)
            g22 = ir3 * (3.0 * dz * dz * invr - 1.0)
            g01 = ir3 * (3.0 * dx * dy * invr)
            g02 = ir3 * (3.0 * dx * dz * invr)
            g12 = ir3 * (3.0 * dy * dz * invr)
            r = 3 * b1
            c = 3 * b2
            G[r, c] -= g00
            G[r + 1, c + 1] -= g11
            G[r + 2, c + 2] -= g22
            G[r, c + 1] -= g01
            G[r + 1, c] -= g01
            G[r, c + 2] -= g02
            G[r + 2, c] -= g02
            G[r + 1, c + 2] -= g12
            G[r + 2, c + 1] -= g12
            G[r, r] += g00
            G[r + 1, r + 1] += g11
            G[r + 2, r + 2] += g22
            G[r, r + 1] += g01
            G[r + 1, r] += g01
            G[r, r + 2] += g02
            G[r + 2, r] += g02
            G[r + 1, r + 2] += g12
            G[r + 2, r + 1] += g12
    for i in range(9):
        for j in range(18):
            out[18 + i * 18 + j] = z[18 + (i + 9) * 18 + j]
    for r in range(9):
        for j in range(18):
            acc = 0.0
            for c in range(9):
                acc += G[r, c] * z[18 + c * 18 + j]
            out[18 + (9 + r) * 18 + j] = acc
    return True

@njit
def dop853_int(x0, m3, h, nout, rtol, atol, max_steps, with_phi):
    n = 342 if with_phi else 18
    z = np.empty(n)
    z[:18] = x0
    if with_phi:
        for i in range(18):
            for j in range(18):
                z[18 + i * 18 + j] = 1.0 if i == j else 0.0
    arr = np.empty((nout + 1, 18))
    arr[0] = z[:18]
    K = np.zeros((13, n))
    ystage = np.empty(n)
    kbuf = np.empty(n)
    ynew = np.empty(n)
    t = 0.0
    dt_free = h / (nout * 40.0)
    if dt_free <= 0.0:
        dt_free = 1e-05
    ig = 1
    t_next = h * ig / nout if nout > 0 else h * 1000000000.0
    nsteps = 0
    while t < h - 1e-14 * abs(h):
        if nsteps >= max_steps:
            return (arr, np.zeros((18, 18)), False, nsteps)
        nsteps += 1
        hstep = dt_free
        if t + hstep > t_next:
            hstep = t_next - t
        if t + hstep > h:
            hstep = h - t
        if hstep <= 1e-16 * abs(h):
            t_next = t_next + 1e-11 * abs(h)
            continue
        for s in range(12):
            for i in range(n):
                acc = 0.0
                for q in range(s):
                    a = D_A[s, q]
                    if a != 0.0:
                        acc += a * K[q, i]
                ystage[i] = z[i] + hstep * acc
            if with_phi:
                if not rhs_var(ystage, m3, kbuf, True):
                    return (arr, np.zeros((18, 18)), False, nsteps)
                for i in range(n):
                    K[s, i] = kbuf[i]
            elif not rhs_state(ystage, m3, K[s]):
                return (arr, np.zeros((18, 18)), False, nsteps)
        for i in range(n):
            acc = 0.0
            for q in range(12):
                acc += D_B[q] * K[q, i]
            ynew[i] = z[i] + hstep * acc
        if with_phi:
            if not rhs_var(ynew, m3, kbuf, True):
                return (arr, np.zeros((18, 18)), False, nsteps)
        elif not rhs_state(ynew, m3, kbuf):
            return (arr, np.zeros((18, 18)), False, nsteps)
        for i in range(n):
            K[12, i] = kbuf[i]
        scmax5 = 0.0
        scmax3 = 0.0
        for i in range(18):
            e5 = 0.0
            e3 = 0.0
            for q in range(13):
                e5 += D_E5[q] * K[q, i]
                e3 += D_E3[q] * K[q, i]
            sc = atol + rtol * max(abs(z[i]), abs(ynew[i]))
            scmax5 += (e5 * hstep / sc) ** 2
            scmax3 += (e3 * hstep / sc) ** 2
        if scmax5 == 0.0 and scmax3 == 0.0:
            err = 0.0
        else:
            err = scmax5 / np.sqrt((scmax5 + 0.01 * scmax3) * 18.0)
        if err <= 1.0:
            for i in range(n):
                z[i] = ynew[i]
            t += hstep
            if ig <= nout and t_next - t <= 1e-12 * abs(h) + 1e-15:
                arr[ig] = z[:18]
                ig += 1
                if ig <= nout:
                    t_next = h * ig / nout
            if err == 0.0:
                fac = 5.0
            else:
                fac = min(5.0, max(0.2, 0.9 * (1.0 / err) ** 0.125))
            dt_free = hstep * fac
        else:
            fac = max(0.1, min(0.5, 0.9 * (1.0 / err) ** 0.125))
            dt_free = hstep * fac
    if ig != nout + 1:
        return (arr, np.zeros((18, 18)), False, nsteps)
    Phi = np.zeros((18, 18))
    if with_phi:
        for i in range(18):
            for j in range(18):
                Phi[i, j] = z[18 + i * 18 + j]
    return (arr, Phi, True, nsteps)
