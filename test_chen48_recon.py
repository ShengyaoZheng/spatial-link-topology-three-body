import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMBA_NUM_THREADS'] = '1'
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _pkg_paths import in_res, out_dir
OUT_DIR = out_dir('repro_chen_baseline')
CH_U_OUT = os.path.join(OUT_DIR, 'chen48_u')
import time
import numpy as np
import pandas as pd
from chen_certs import load_census_certs, load_mass_claims, qw_to_bary, integrate_nodes_from_bary, physical_J
from prod_pipeline import hamiltonian, certify_orbit
from solver_nb import pack_u, unpack_u, solve_periodic_ms, seg_x
from dop853_flow import dop853_int

os.makedirs(CH_U_OUT, exist_ok=True)
certs = load_census_certs()
claims = load_mass_claims()
s1 = pd.read_parquet(in_res('chen_tableS1_154.parquet')).reset_index(drop=True)
t2 = pd.read_parquet(in_res('chen_table2_mass_intervals48.parquet'))
t2map = t2.set_index('entry')

warm_x = np.array([-1., 0, 0, 1., 0, 0, 0, 0, 0.5, 0.1, 0.2, 0.3, 0.1, 0.2, -0.3, -0.2, -0.4, 0.])
seg_x(warm_x, 1.0, 0.05, 1e-12, 1e-14, 100)
u_dummy = pack_u(np.repeat(warm_x[None, :], 4, axis=0), 1.0)
try:
    solve_periodic_ms(warm_x, 0.5, 1.0, K=4, max_iter=1, tol=1e-6, work_budget=10, seed_u=u_dummy)
except Exception:
    pass

rows = []
ts0 = time.time()
for c in certs:
    ci = c['ci']
    x0 = qw_to_bary(c['nodes12'][0], 1.0)
    H0 = hamiltonian(x0, 1.0)
    J0 = physical_J(x0, 1.0)
    absJ0 = float(np.linalg.norm(J0))
    Kc = float(c['T']**2 * (-H0)**3)
    relK = np.abs(s1['K'].values - Kc) / np.abs(s1['K'].values)
    jbest = int(np.argmin(relK))
    entry = int(s1.loc[jbest, 'entry'])
    dK_s1 = float(relK[jbest])
    xs, ok_seg = integrate_nodes_from_bary(x0, c['durs'], 1.0)
    dev_seg = max(float(np.max(np.abs(xs[i] - qw_to_bary(c['nodes12'][i], 1.0)))) for i in range(c['n']))
    close_dev = float(np.max(np.abs(xs[-1] - x0)))
    Tc = c['T']
    arr, phi, okd, ns = dop853_int(x0, 1.0, Tc, 32, 1e-12, 1e-14, 60000, False)
    X = arr[:32].copy()
    u32 = pack_u(X, Tc)
    u_ms, mrn_ms, ok_ms, wu = solve_periodic_ms(x0, Tc, 1.0, K=32, max_iter=14, tol=1e-12, work_budget=80000, seed_u=u32)
    Xr, Tref = unpack_u(u_ms, 32)
    Hr = hamiltonian(Xr[0], 1.0)
    Kr = float(Tref*Tref*(-Hr)**3)
    mclaim = claims[ci]
    m3_lo, m3_hi = mclaim['m3_lo'], mclaim['m3_hi']
    t2_lo = float(t2map.loc[entry, 'm3_from']) if entry in t2map.index else np.nan
    t2_hi = float(t2map.loc[entry, 'm3_to']) if entry in t2map.index else np.nan
    t2_match = bool(abs(m3_lo - t2_lo) < 2e-6 and abs(m3_hi - t2_hi) < 2e-6) if np.isfinite(t2_lo) else False
    cert_res = {}
    if np.isfinite(mrn_ms) and mrn_ms < 1e-8:
        np.savez_compressed(os.path.join(CH_U_OUT, f'u_{ci}.npz'), u=u_ms, T=Tref, mrn=mrn_ms, entry=entry, K_chen=Kc)
        cert_res, _ = certify_orbit(u_ms, 1.0)
    L12 = cert_res.get('L12', -999999)
    L13 = cert_res.get('L13', -999999)
    L23 = cert_res.get('L23', -999999)
    rows.append({
        'ci': ci, 'entry': entry, 'S1_ID': str(s1.loc[jbest, 'ID']), 'S1_KAM': str(s1.loc[jbest, 'KAM']),
        'S1_Mass': str(s1.loc[jbest, 'Mass']), 'n_nodes': c['n'],
        'T_chen': Tc, 'T_off_s3': float(s1.loc[jbest, 'T']), 'H': H0, 'absJ': absJ0,
        'K_cert': Kc, 'K_S1': float(s1.loc[jbest, 'K']), 'dK_S1_rel': dK_s1,
        'dev_seg_nodes': dev_seg, 'close_dev': close_dev, 'ok_seg': ok_seg,
        'mrn_ms': float(mrn_ms), 'T_ref': float(Tref), 'K_scale': Kr,
        'dK_ms_chen_rel': float(abs(Kr - Kc) / Kc) if np.isfinite(Kr) else np.nan,
        'm3_lo': m3_lo, 'm3_hi': m3_hi, 't2_lo': t2_lo, 't2_hi': t2_hi, 't2_match': t2_match,
        'poly_ok': bool(cert_res.get('poly_ok_coarse', False)),
        'ok12': bool(cert_res.get('ok12', False)), 'ok13': bool(cert_res.get('ok13', False)), 'ok23': bool(cert_res.get('ok23', False)),
        'L12': L12, 'L13': L13, 'L23': L23,
        'dlb12': float(cert_res.get('dlb12', np.nan)), 'dlb13': float(cert_res.get('dlb13', np.nan)), 'dlb23': float(cert_res.get('dlb23', np.nan)),
        'seam_max': float(cert_res.get('seam_max', np.nan)),
    })
    print(f"ci={ci:2d} entry={entry:3d} ID={rows[-1]['S1_ID']:>3s} dK_S1={dK_s1:.2e} devSeg={dev_seg:.2e} clos={close_dev:.2e} mrnMS={mrn_ms:.2e} Krel={rows[-1]['dK_ms_chen_rel']:.2e} t2m={t2_match} ok={int(rows[-1]['ok12'])}{int(rows[-1]['ok13'])}{int(rows[-1]['ok23'])} L={L12},{L13},{L23} dlb13={rows[-1]['dlb13']:.2e}", flush=True)

df = pd.DataFrame(rows)
df.to_parquet(os.path.join(OUT_DIR, 'chen48_baseline.parquet'), index=False)
print('elapsed', time.time() - ts0)
print('unique entries matched:', df['entry'].nunique(), '/ 48')
print('max dK_S1_rel:', df['dK_S1_rel'].max(), 'max dev_seg:', df['dev_seg_nodes'].max(), 'max close_dev:', df['close_dev'].max())
print('mrn<1e-8 count:', int((df['mrn_ms'] < 1e-8).sum()), '/ 48')
print('t2_match among Mass==yes:', int(df[df['S1_Mass'] == 'yes']['t2_match'].sum()), '/', int((df['S1_Mass'] == 'yes').sum()), 'Mass yes count=', int((df['S1_Mass'] == 'yes').sum()))
print('ok12/13/23 rates:', df[['ok12', 'ok13', 'ok23']].mean().tolist(), 'all3:', int((df['ok12'] & df['ok13'] & df['ok23']).sum()))
