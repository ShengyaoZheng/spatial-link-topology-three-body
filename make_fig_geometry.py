import os, sys, json
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_k] = '1'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _pkg_paths import out_dir, u_state_file
import numpy as np
from solver_nb import unpack_u
from dop853_flow import dop853_int, rhs_state
from scipy.integrate import solve_ivp
from scipy.optimize import minimize


def continuous_pos(oid, m3, nt=8192):
    u = np.load(u_state_file(oid))['u'].astype(float)
    Ku = (len(u) - 1) // 18
    X, T = unpack_u(u, Ku)
    arr, _, ok, _ = dop853_int(np.ascontiguousarray(X[0], dtype=float), float(m3), float(T), int(nt), 1e-11, 1e-13, 400000, False)
    assert ok
    P = arr[:-1, :].reshape(arr.shape[0] - 1, 6, 3)[:, :3, :]
    return np.ascontiguousarray(P, dtype=np.float64), float(T)


def main():
    out = {}
    for oid in (143926, 144379, 143461, 143656, 144686, 144641):
        P, T = continuous_pos(oid, 1.0, 8192)
        out[f'r_{oid}'] = P.astype(np.float32)
        out[f'T_{oid}'] = np.float64(T)

    specs = [
        (144686, (1, 2), 1.0, '23', (0.5702, 0.2357)),
        (143105, (0, 2), 0.9, '13', (0.8861, 0.0511)),
    ]
    meta = []
    for idx, (oid, (i, j), m3, ptag, seed_pair) in enumerate(specs):
        u = np.load(u_state_file(oid))['u'].astype(float)
        Ku = (len(u) - 1) // 18
        X, T = unpack_u(u, Ku)
        T = float(T)

        def ode(t, y):
            out18 = np.empty(18, dtype=np.float64)
            rhs_state(np.ascontiguousarray(y, dtype=np.float64), m3, out18)
            return out18

        sol = solve_ivp(ode, (0.0, T), np.asarray(X[0], dtype=float), method='DOP853', rtol=1e-12, atol=1e-14, dense_output=True, max_step=T / 3000.0)
        assert sol.success

        def ri(tau, b):
            return sol.sol(np.mod(tau, 1.0) * T)[3 * b:3 * b + 3]

        def obj(v):
            return float(np.sum((ri(v[0], i) - ri(v[1], j)) ** 2))

        r = minimize(obj, list(seed_pair), method='Nelder-Mead', options={'xatol': 1e-13, 'fatol': 1e-26, 'maxiter': 4000})
        t1, t2 = float(np.mod(r.x[0], 1.0)), float(np.mod(r.x[1], 1.0))
        dmin = float(np.sqrt(max(0.0, r.fun)))
        sim_t1 = float(np.linalg.norm(ri(t1, i) - ri(t1, j)))
        tt = np.linspace(0.0, 1.0, 3000, endpoint=False)
        PA = np.array([ri(t, i) for t in tt])
        PB = np.array([ri(t, j) for t in tt])
        out[f'phs{idx}_A'] = PA.astype(np.float32)
        out[f'phs{idx}_B'] = PB.astype(np.float32)
        out[f'phs{idx}_closest'] = np.concatenate([ri(t1, i), ri(t2, j)])
        meta.append({
            'oid': int(oid), 'pair': ptag, 'm3': float(m3), 'd_local_approach': dmin,
            't1_frac': t1, 't2_frac': t2, 'phase_sep_frac': float(abs((t1 - t2 + 0.5) % 1.0 - 0.5)),
            'sim_sep_at_t1': sim_t1,
        })
        print('phantom local approach:', meta[-1], flush=True)
    out['phs_meta_json'] = np.array(json.dumps(meta))
    np.savez_compressed(os.path.join(out_dir('repro_fig_geometry'), 'fig_geometry.npz'), **out)
    print('saved fig_geometry.npz', flush=True)


if __name__ == '__main__':
    main()
