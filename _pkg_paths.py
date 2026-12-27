import os
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, 'reference_data')
IN_RES = os.path.join(REF, 'results')
IN_FIN = os.path.join(REF, 'results_final')
IN_REV = os.path.join(IN_FIN, 'revision_v2')
IN_SUB = os.path.join(REF, 'submission_files')
IN_FIG = os.path.join(REF, 'figures')
DEF_PROJECT = os.environ.get('THREE_BODY_ROOT', HERE)


def out_dir(name):
    d = os.path.join(HERE, *name.split('/'))
    real_ref = os.path.realpath(REF)
    real_d = os.path.realpath(d)
    assert real_d != real_ref and not real_d.startswith(real_ref + os.sep), 'output directory must never be inside reference_data/'
    os.makedirs(d, exist_ok=True)
    return d


def in_res(*parts):
    return os.path.join(IN_RES, *parts)


def in_fin(*parts):
    return os.path.join(IN_FIN, *parts)


def in_rev(*parts):
    return os.path.join(IN_REV, *parts)


def in_sub(*parts):
    return os.path.join(IN_SUB, *parts)


def ensure_bundle(zip_rel, sub_name):
    dst = os.path.join(HERE, 'repro_cache', sub_name)
    marker = os.path.join(dst, '.extract_done')
    if not os.path.exists(marker):
        zp = os.path.join(REF, *zip_rel.split('/'))
        os.makedirs(dst, exist_ok=True)
        with zipfile.ZipFile(zp) as zf:
            zf.extractall(dst)
        with open(marker, 'w', encoding='utf-8') as fh:
            fh.write('ok\n')
    return dst


def ci0_u_dir():
    return ensure_bundle('results_final/ci0_chain_u_bundle.zip', 'ci0_chain_u')


def chen48_u_dir():
    return ensure_bundle('results/chen48_u_bundle.zip', 'chen48_u')


def u_state_file(oid):
    oid = int(oid)
    cands = []
    env_dir = os.environ.get('CENSUS_U_DIR')
    if env_dir:
        cands.append(os.path.join(env_dir, f'u_{oid}.npz'))
    cands.extend([
        os.path.join(REF, 'u_states', f'u_{oid}.npz'),
        os.path.join(HERE, 'repro_out', 'u_states', f'u_{oid}.npz'),
        os.path.join(HERE, 'u_states', f'u_{oid}.npz'),
        in_res('census_full_ckpt', 'u_states', f'u_{oid}.npz'),
    ])
    for p in cands:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f'u_{oid}.npz not found. Either run run_01_ms_and_census.py to generate census u states, '
        f'or pass --u-dir / set CENSUS_U_DIR pointing to the directory of cached u_*.npz files.'
    )
