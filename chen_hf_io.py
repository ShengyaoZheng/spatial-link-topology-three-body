import json
import os
import urllib.request
from fractions import Fraction
import numpy as np
from solver_nb import seg_x
HF_BASE = 'https://huggingface.co/datasets/OpenPhysics-Bench/three-body-stability/resolve/main'

def download_chen_files(chen_dir):
    os.makedirs(chen_dir, exist_ok=True)
    for rel in ('paper/data/census.json', 'paper/data/mass.json'):
        local = os.path.join(chen_dir, os.path.basename(rel))
        url = HF_BASE + '/' + rel
        if not os.path.exists(local):
            req = urllib.request.Request(url, headers={'User-Agent': 'three-body-linking-repro/1.0'})
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            with open(local + '.part', 'wb') as out:
                out.write(data)
            os.replace(local + '.part', local)
    return chen_dir

def qw_to_bary(y12, m3):
    y = np.asarray(y12, dtype=np.float64)
    q1, q2, w1, w2 = (y[0:3], y[3:6], y[6:9], y[9:12])
    s = 2.0 + float(m3)
    r3 = -(q1 + q2) / s
    r1 = r3 + q1
    r2 = r3 + q2
    v3 = -(w1 + w2) / s
    v1 = v3 + w1
    v2 = v3 + w2
    return np.concatenate([r1, r2, r3, v1, v2, v3])

def bary_to_qw(x18):
    x = np.asarray(x18, dtype=np.float64)
    r1, r2, r3 = (x[0:3], x[3:6], x[6:9])
    v1, v2, v3 = (x[9:12], x[12:15], x[15:18])
    return np.concatenate([r1 - r3, r2 - r3, v1 - v3, v2 - v3])

def physical_J(x, m3):
    x = np.asarray(x, dtype=np.float64)
    r1, r2, r3 = (x[0:3], x[3:6], x[6:9])
    v1, v2, v3 = (x[9:12], x[12:15], x[15:18])
    return np.cross(r1, v1) + np.cross(r2, v2) + float(m3) * np.cross(r3, v3)

def load_census_certs(chen_dir):
    obj = json.loads(open(os.path.join(chen_dir, 'census.json'), encoding='utf-8').read())['orbits']
    out = []
    for ci, c in enumerate(obj):
        n = len(c['nodes'])
        h = int(c['h']) / 2.0 ** 192
        w = np.array([int(v) / 65536.0 for v in c['weights']], dtype=np.float64)
        durs = h * w
        tst = np.concatenate([[0.0], np.cumsum(durs)[:-1]])
        T = float(n * h)
        nodes12 = np.array([[int(v) / 2.0 ** 192 for v in row] for row in c['nodes']], dtype=np.float64)
        out.append({'ci': ci, 'n': n, 'h': h, 'durs': durs, 'tst': tst, 'T': T, 'nodes12': nodes12})
    return out

def load_mass_claims(chen_dir):
    obj = json.loads(open(os.path.join(chen_dir, 'mass.json'), encoding='utf-8').read())['orbits']
    out = {}
    for row in obj:
        ci = int(row['census_index'])
        lo = float(Fraction(row['path_m3'][0]))
        hi = float(Fraction(row['path_m3'][1]))
        out[ci] = {'m3_lo': lo, 'm3_hi': hi, 'box_radius': float(Fraction(row['box_radius']))}
    return out

def integrate_nodes_from_bary(x0, durs, m3):
    xs = [np.array(x0, dtype=np.float64)]
    x = np.array(x0, dtype=np.float64)
    ok_all = True
    for dt in durs:
        xn, okk, _ = seg_x(x, float(m3), float(dt), 1e-12, 1e-14, 30000)
        ok_all = ok_all and bool(okk)
        x = xn if okk else x
        xs.append(x)
    return (xs, ok_all)
