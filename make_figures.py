import os, sys, json, gc, math, re
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(HERE, 'reference_data')) and not os.path.exists(os.path.join(HERE, 'results_final', 'master_stats.json')):
    STANDALONE = True
    ROOT = HERE
    IN_RES = os.path.join(HERE, 'reference_data', 'results')
    IN_FIN = os.path.join(HERE, 'reference_data', 'results_final')
    OUT_BASE = os.path.join(HERE, 'repro_figures')
    sys.path.insert(0, HERE)
else:
    STANDALONE = False
    ROOT = os.environ.get('THREE_BODY_ROOT', HERE)
    IN_RES = os.path.join(ROOT, 'results')
    IN_FIN = os.path.join(ROOT, 'results_final')
    OUT_BASE = IN_FIN
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    sys.path.insert(0, os.path.join(ROOT, 'results_final', 'github_repo'))
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statsmodels.stats.proportion import proportion_confint

from matplotlib import font_manager as _fm
_DEJAVU_DIR = os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf')


def _local_dejavu_findfont(self, prop, fontext='ttf', directory=None, fallback_to_default=True, rebuild_if_missing=True):
    try:
        w = prop.get_weight()
        wnum = 700 if isinstance(w, str) and w.lower() in ('bold', 'heavy', 'black', 'demibold', 'semibold') else (int(w) if isinstance(w, (int, float)) and float(w) >= 600 else 400)
    except Exception:
        wnum = 400
    italic = False
    try:
        italic = str(prop.get_style()).lower() in ('italic', 'oblique')
    except Exception:
        italic = False
    if italic and wnum >= 600:
        fn = 'DejaVuSans-BoldOblique.ttf'
    elif italic:
        fn = 'DejaVuSans-Oblique.ttf'
    elif wnum >= 600:
        fn = 'DejaVuSans-Bold.ttf'
    else:
        fn = 'DejaVuSans.ttf'
    p = os.path.join(_DEJAVU_DIR, fn)
    if os.path.exists(p):
        return p
    return os.path.join(_DEJAVU_DIR, 'DejaVuSans.ttf')


_fm.FontManager.findfont = _local_dejavu_findfont
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.path import Path
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from matplotlib.colors import LinearSegmentedColormap, LogNorm

TEAL = '#0F6B78'
CORAL = '#E76F51'
AMBER = '#E9A03B'
INK = '#222222'
N1 = '#4D4D4D'
N2 = '#8C8C8C'
N3 = '#D9D9D9'
BG_SOFT = '#F4F7F8'
TEAL_LIGHT = '#CBE3E7'

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.sans-serif': ['DejaVu Sans'],
    'mathtext.fontset': 'dejavusans',
    'font.size': 8.5,
    'axes.titlesize': 8.8,
    'axes.labelsize': 8.5,
    'xtick.labelsize': 7.6,
    'ytick.labelsize': 7.6,
    'axes.edgecolor': N1,
    'axes.linewidth': 0.75,
    'axes.labelcolor': INK,
    'text.color': INK,
    'xtick.color': INK,
    'ytick.color': INK,
    'xtick.major.width': 0.7,
    'ytick.major.width': 0.7,
    'xtick.major.size': 3.0,
    'ytick.major.size': 3.0,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'legend.frameon': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'lines.solid_capstyle': 'round',
})

OUT_PDF = os.path.join(OUT_BASE, 'figures')
OUT_PREV = os.path.join(OUT_BASE, 'previews')
OUT_TIF = os.path.join(OUT_BASE, 'figures_tif')
for d in (OUT_PDF, OUT_PREV, OUT_TIF):
    os.makedirs(d, exist_ok=True)

M = json.load(open(os.path.join(IN_FIN, 'master_stats.json')))
C = pd.read_parquet(os.path.join(IN_RES, 'census_full.parquet'))
REV_EXTRA = json.load(open(os.path.join(IN_FIN, 'revision_v2', 'rev2_extra_tests.json')))
REV_ADAPT = json.load(open(os.path.join(IN_FIN, 'revision_v2', 'adapt_full_log_summary.json')))
REV_CROSS = json.load(open(os.path.join(IN_FIN, 'revision_v2', 'ci0_final_certified_crossings.json')))
S3_META_OUT = os.path.join(OUT_BASE, 's3_example_meta.json')
os.makedirs(os.path.dirname(S3_META_OUT), exist_ok=True)


def u_state_file(oid):
    cands = [
        os.path.join(IN_RES, 'census_full_ckpt', 'u_states', f'u_{int(oid)}.npz'),
        os.path.join(IN_FIN, 'u_states', f'u_{int(oid)}.npz'),
        os.path.join(HERE, 'reference_data', 'u_states', f'u_{int(oid)}.npz'),
    ]
    for cp in cands:
        if os.path.exists(cp):
            return cp
    raise FileNotFoundError(f'u state for orbit {oid} not found')
CMAP_DENS = LinearSegmentedColormap.from_list('census_dense', ['#F4F8F8', '#CBE3E7', '#6BA8B3', TEAL, AMBER, CORAL], N=256)
CMAP_SYM = LinearSegmentedColormap.from_list('m3_range', [TEAL, AMBER, CORAL], N=256)


def ptag(ax, letter, x=-0.16, y=1.09):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=12.5, fontweight='bold', color=INK, va='top', ha='left')


def compact_word(w):
    w = str(w)
    m = re.fullmatch(r'\(([0-9]+)\)\^(\d+)', w)
    if m:
        u, k = m.group(1), int(m.group(2))
    else:
        assert w.isdigit(), w
        u, k = w, 1
    orig_expanded = u * k
    L = len(u)
    p_prim = L
    for p in range(1, L + 1):
        if L % p == 0 and u[:p] * (L // p) == u:
            p_prim = p
            break
    u0 = u[:p_prim]
    m_rep = (L // p_prim) * k
    out = u0 if m_rep == 1 else f'({u0})^{m_rep}'
    m2 = re.fullmatch(r'\(([0-9]+)\)\^(\d+)', out)
    exp = (m2.group(1) * int(m2.group(2))) if m2 else out
    assert exp == orig_expanded, (w, orig_expanded, out)
    return out


def _sci_str(v, sig=3):
    s = f"{float(v):.{sig}e}"
    m, ex = s.split('e')
    m = m.rstrip('0').rstrip('.')
    ex_i = int(ex)
    sup = str(ex_i).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))
    return f"{m} × 10{sup}"


def save_main(fig, name, dpi=1000):
    assert abs(fig.get_figwidth() - 7.48) < 1e-9
    pdf_p = os.path.join(OUT_PDF, name + '.pdf')
    fig.savefig(pdf_p, format='pdf', dpi=dpi)
    fig.savefig(os.path.join(OUT_PREV, name + '.png'), format='png', dpi=180)
    tmp_png = os.path.join(OUT_PREV, name + '_hi.png')
    fig.savefig(tmp_png, format='png', dpi=dpi)
    plt.close(fig)
    gc.collect()
    im = Image.open(tmp_png).convert('RGB')
    assert im.size[0] == 7480, f'{name} width {im.size[0]} != 7480'
    tif_p = os.path.join(OUT_TIF, name + '.tif')
    im.save(tif_p, format='TIFF', compression='tiff_lzw', dpi=(float(dpi), float(dpi)))
    del im
    gc.collect()
    im2 = Image.open(tif_p)
    assert im2.size[0] == 7480 and im2.info.get('compression') == 'tiff_lzw'
    sz_mb = os.path.getsize(tif_p) / 1e6
    assert sz_mb < 25.0, f'{name} TIFF too large: {sz_mb:.2f} MB'
    os.remove(tmp_png)
    print(f'Saved {name}: PDF {os.path.getsize(pdf_p)/1e6:.2f} MB, TIFF {sz_mb:.2f} MB {im2.size} px LZW 1000dpi', flush=True)


def save_si(fig, name):
    pdf_p = os.path.join(OUT_PDF, name + '.pdf')
    fig.savefig(pdf_p, format='pdf')
    fig.savefig(os.path.join(OUT_PREV, name + '.png'), format='png', dpi=180)
    plt.close(fig)
    gc.collect()
    print(f'Saved SI {name}', flush=True)


def best_proj_pair(P1, P2):
    n = np.array([0.0, 0.0, 1.0])
    best = None
    # choose viewing basis that maximizes area / aspect balance and non-degeneracy of projected trace
    rng = np.random.default_rng(42)
    cands = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), np.array([1, 1, 0.4]), np.array([0.3, 1, 0.7])]
    for n in cands + [rng.normal(size=3) for _ in range(30)]:
        n = n / np.linalg.norm(n)
        ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u1 = np.cross(n, ref)
        u1 /= np.linalg.norm(u1)
        u2 = np.cross(n, u1)
        allp = np.vstack([P1, P2])
        X, Y = allp @ u1, allp @ u2
        area = np.ptp(X) * np.ptp(Y)
        asp = min(np.ptp(X), np.ptp(Y)) / max(np.ptp(X), np.ptp(Y))
        score = area * (0.35 + asp)
        if best is None or score > best[0]:
            best = (score, u1, u2)
    return best[1], best[2]


def tint(hexcol, frac_white):
    h = hexcol.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    r = int(round(r + (255 - r) * frac_white))
    g = int(round(g + (255 - g) * frac_white))
    b = int(round(b + (255 - b) * frac_white))
    return f'#{r:02x}{g:02x}{b:02x}'


def draw_two_curves(ax, r_arr, oids_title, sub_text, L_info, compact=False):
    P1 = r_arr[:, 0, :].astype(float)
    P2 = r_arr[:, 1, :].astype(float)
    u1, u2 = best_proj_pair(P1, P2)
    X1, Y1 = P1 @ u1, P1 @ u2
    X2, Y2 = P2 @ u1, P2 @ u2
    if compact:
        P3 = r_arr[:, 2, :].astype(float)
        X3, Y3 = P3 @ u1, P3 @ u2
        ax.plot(X3, Y3, color=N2, lw=0.40, alpha=0.60, zorder=1)
        ax.plot(X1, Y1, color=TEAL, lw=0.52, alpha=0.90, zorder=2)
        ax.plot(X2, Y2, color=CORAL, lw=0.52, alpha=0.90, zorder=3)
        xmin = min(X1.min(), X2.min(), X3.min())
        xmax = max(X1.max(), X2.max(), X3.max())
        ymin = min(Y1.min(), Y2.min(), Y3.min())
        ymax = max(Y1.max(), Y2.max(), Y3.max())
        cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
        half = 0.55 * max(xmax - xmin, ymax - ymin)
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(N3)
            s.set_linewidth(0.7)
        ax.set_title(oids_title, fontsize=8.2, fontweight='bold', pad=4)
        ax.text(0.5, -0.04, sub_text, transform=ax.transAxes, ha='center', va='top', fontsize=7.0, color=INK, linespacing=1.25)
        return
    ax.plot(X1, Y1, color=TEAL, lw=0.42, alpha=0.85, zorder=2)
    ax.plot(X2, Y2, color=CORAL, lw=0.42, alpha=0.85, zorder=3)
    xmin = min(X1.min(), X2.min())
    xmax = max(X1.max(), X2.max())
    ymin = min(Y1.min(), Y2.min())
    ymax = max(Y1.max(), Y2.max())
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    half = 0.54 * max(xmax - xmin, ymax - ymin)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(N3)
        s.set_linewidth(0.7)
    ax.set_title(oids_title, fontsize=8.0, fontweight='bold', pad=4)
    ax.text(0.5, -0.05, sub_text, transform=ax.transAxes, ha='center', va='top', fontsize=7.3, color=INK)


def fmt_lk(rr, pt):
    ok = rr[f'ok{pt}']
    okb = bool(ok) if ok is not None and str(ok) != 'nan' else False
    if isinstance(ok, float) and np.isnan(ok):
        okb = False
    return str(int(rr[f'L{pt}'])) if okb else 'n.r.'


def fmt_triple(rr):
    return '(' + ', '.join(fmt_lk(rr, pt) for pt in ('12', '13', '23')) + ')'


def wbox(alpha=0.90):
    return dict(facecolor='white', edgecolor='none', alpha=alpha, pad=1.6)


def fig1():
    from matplotlib.ticker import FuncFormatter
    H = 9.05
    fig = plt.figure(figsize=(7.48, H))
    gs = GridSpec(3, 2, figure=fig, left=0.095, right=0.975, top=0.968, bottom=0.062, wspace=0.33, hspace=0.48,
                  height_ratios=[1.16, 1.0, 1.0])

    ok12 = C['ok12'].fillna(False).astype(bool)
    ok13 = C['ok13'].fillna(False).astype(bool)
    ok23 = C['ok23'].fillna(False).astype(bool)
    ok_all = C['ok_all3'].fillna(False).astype(bool)
    n_tot = len(C)
    n12, n13, n23, n_all = int(ok12.sum()), int(ok13.sum()), int(ok23.sum()), int(ok_all.sum())
    n_s, n_u = int((C['stability'] == 'S').sum()), int((C['stability'] == 'U').sum())
    both13_23 = ok13 & ok23
    n_both23 = int(both13_23.sum())
    n_eq_sym = int((C.loc[both13_23, 'L13'] == C.loc[both13_23, 'L23']).sum())
    lo_s, hi_s = proportion_confint(n_eq_sym, n_both23, method='wilson')
    ce = M['census']

    # Panel A: rounded streamline workflow
    axA = fig.add_subplot(gs[0, :])
    axA.set_xlim(0, 10)
    axA.set_ylim(0, 11.2)
    axA.axis('off')
    ptag(axA, 'A', x=-0.035, y=1.05)
    cards = [
        (9.85, TEAL, '10,059 spatial periodic orbits from Li–Liao',
         '20 mass slices (m₃ = 0.1 to 2.0), four-offset parametrization',
         f'Linear stability from variational integration: S = {n_s:,}, U = {n_u:,}'),
        (7.05, TEAL, 'Multiple shooting with DOP853',
         f"MS residual < 10⁻⁵ on {int(ce['poly_closed_ok']['k']):,}/{int(ce['poly_closed_ok']['n']):,} ({100*ce['poly_closed_ok']['p']:.2f}%)",
         'Polyline separation envelopes and curve-validity checks'),
        (4.25, CORAL, 'Two-tier polyline and multi-view link gates',
         f'Pair (1,2): {n12:,} ({100*n12/n_tot:.2f}%)   Pair (1,3): {n13:,} ({100*n13/n_tot:.2f}%)   Pair (2,3): {n23:,} ({100*n23/n_tot:.2f}%)',
         f'Three-pair resolved: {n_all:,} orbits ({100*n_all/n_tot:.2f}%)'),
        (1.45, AMBER, 'Topology, symmetry, and reconnection audits',
         f'Reversible symmetry: Lk₁₃ = Lk₂₃ on {n_eq_sym:,}/{n_both23:,} orbits resolved on both pairs',
         'Syzygy-word non-determinism, phantom geometry, mass continuation'),
    ]
    for yc, acc, t1, t2, t3 in cards:
        card = FancyBboxPatch((0.35, yc - 1.12), 9.3, 2.24,
                              boxstyle='round,pad=0.02,rounding_size=0.24',
                              facecolor=tint(acc, 0.93), edgecolor='none', zorder=1)
        axA.add_patch(card)
        bar = Rectangle((0.35, yc - 1.03), 0.13, 2.06, facecolor=acc, edgecolor='none', zorder=2)
        axA.add_patch(bar)
        axA.text(0.75, yc + 0.64, t1, fontsize=8.4, fontweight='bold', color=INK, va='center', ha='left')
        axA.text(0.75, yc + 0.0, t2, fontsize=7.4, color=INK, va='center', ha='left')
        axA.text(0.75, yc - 0.64, t3, fontsize=7.1, color=N1, va='center', ha='left')
    for ytop, ybot in [(9.85 - 1.12, 7.05 + 1.12), (7.05 - 1.12, 4.25 + 1.12), (4.25 - 1.12, 1.45 + 1.12)]:
        axA.annotate('', xy=(5.0, ybot - 0.03), xytext=(5.0, ytop + 0.03),
                     arrowprops=dict(arrowstyle='-|>', color=N1, lw=1.3, mutation_scale=11))

    # Panel B: (Lk12, Lk13) symlog scatter with Lk12 = Lk13 subset highlighted
    axB = fig.add_subplot(gs[1, 0])
    sub_all = C[ok_all]
    xb = sub_all['L12'].values.astype(float)
    yb = sub_all['L13'].values.astype(float)
    eqm = xb == yb
    n_eq12_13 = int(eqm.sum())
    n_neq = int((~eqm).sum())
    axB.plot([-300.0, 1800.0], [-300.0, 1800.0], color=N1, ls=(0, (4, 3)), lw=0.95, zorder=1)
    axB.scatter(xb[~eqm], yb[~eqm], s=9, color=TEAL, alpha=0.38, edgecolors='none', rasterized=True, zorder=2)
    axB.scatter(xb[eqm], yb[eqm], s=14, color=AMBER, alpha=0.85, edgecolors='none', rasterized=True, zorder=3)
    axB.set_xscale('symlog', linthresh=20, linscale=0.55)
    axB.set_yscale('symlog', linthresh=20, linscale=0.55)
    axB.set_xlim(-220, 1850)
    axB.set_ylim(-420, 1850)
    bt = [-100, -20, 0, 20, 100, 400, 1000]
    axB.set_xticks(bt)
    axB.set_yticks(bt)
    axB.get_xaxis().set_major_formatter(FuncFormatter(lambda v, p: f'{int(round(v)):d}'))
    axB.get_yaxis().set_major_formatter(FuncFormatter(lambda v, p: f'{int(round(v)):d}'))
    axB.tick_params(labelsize=7.0)
    axB.set_xlabel('Lk₁₂ on three-pair-resolved orbits (symlog)', fontsize=7.8)
    axB.set_ylabel('Lk₁₃ (symlog)', fontsize=7.8)
    handles_b = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor=AMBER, markersize=5.5,
               label=f'Lk₁₂ = Lk₁₃: {n_eq12_13}/{n_all} ({100*n_eq12_13/n_all:.2f}%)'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=TEAL, markersize=5.0,
               label=f'Lk₁₂ ≠ Lk₁₃: {n_neq:,} orbits'),
    ]
    axB.legend(handles=handles_b, loc='upper left', frameon=False, fontsize=7.0, borderpad=0.1, handletextpad=0.35, labelspacing=0.35)
    ptag(axB, 'B', x=-0.20, y=1.12)

    # Panel C: histogram of Lk13 - Lk23 residuals on both-resolved orbits
    axC = fig.add_subplot(gs[1, 1])
    diff1323 = C.loc[both13_23, 'L13'].values - C.loc[both13_23, 'L23'].values
    krange = np.arange(-3, 4)
    cnts = np.array([int((diff1323 == k).sum()) for k in krange])
    assert cnts.sum() == n_both23 and int((diff1323 == 0).sum()) == n_eq_sym
    axC.bar(krange, cnts, width=0.60, color=TEAL, edgecolor='none', zorder=3)
    axC.axhline(0, color=N1, lw=0.8, zorder=2)
    for k, ct in zip(krange, cnts):
        if k != 0:
            axC.text(k, n_both23 * 0.025, '0', ha='center', va='bottom', fontsize=7.2, color=N1)
    axC.text(0, n_both23 * 0.53, 'Lk₁₃ − Lk₂₃ = 0', ha='center', va='center', fontsize=6.8, color='white', fontweight='bold', rotation=90)
    axC.text(0, n_both23 * 1.05, f'{n_eq_sym:,}/{n_both23:,} (100.00%)', ha='center', va='bottom', fontsize=8.2, fontweight='bold', color=TEAL)
    axC.text(0, n_both23 * 1.19, f'Wilson 95% CI [{100*lo_s:.2f}%, {100*min(hi_s, 1.0):.2f}%]', ha='center', va='bottom', fontsize=7.0, color=N1)
    n_sl_sym = sum(int(((np.abs(C['m3'] - mv) < 1e-9) & both13_23).sum() > 0) for mv in sorted(C['m3'].unique()))
    n_sl_ok = sum(int((((np.abs(C['m3'] - mv) < 1e-9) & both13_23) & (C['L13'] != C['L23'])).sum() == 0) for mv in sorted(C['m3'].unique()))
    axC.text(0.97, 0.56, f'{n_sl_ok}/{n_sl_sym} mass slices\nwith non-empty cohort\nall obey identity', transform=axC.transAxes,
             ha='right', va='center', fontsize=6.9, color=N1, linespacing=1.3)
    axC.set_xlim(-3.65, 3.65)
    axC.set_ylim(0, n_both23 * 1.40)
    axC.set_xticks(krange)
    axC.set_yticks([0, 1000, 2000, 3000, 4000])
    axC.set_yticklabels(['0', '1,000', '2,000', '3,000', '4,000'], fontsize=7.0)
    axC.set_xlabel('Lk₁₃ − Lk₂₃ on orbits resolved on both pairs', fontsize=7.8)
    axC.set_ylabel(f'Number of orbits (n = {n_both23:,})', fontsize=7.8)
    axC.set_title('Reversible-symmetry identity verified empirically', fontsize=8.2, pad=6)
    ptag(axC, 'C', x=-0.20, y=1.12)

    # Panel D: per-slice non-zero prevalence among resolved for Lk12 and Lk13
    axD = fig.add_subplot(gs[2, 0])
    m3_sorted = np.array(sorted(C['m3'].unique()), dtype=float)
    r12_s, r12_lo, r12_hi, r13_s, r13_lo, r13_hi = [], [], [], [], [], []
    for mv in m3_sorted:
        sm = (np.abs(C['m3'] - mv) < 1e-9)
        s12 = C.loc[sm & ok12, 'L12'].values
        s13 = C.loc[sm & ok13, 'L13'].values
        k12, k13 = int((s12 != 0).sum()), int((s13 != 0).sum())
        p12, p13 = k12 / len(s12), k13 / len(s13)
        a12, b12 = proportion_confint(k12, len(s12), method='wilson')
        a13, b13 = proportion_confint(k13, len(s13), method='wilson')
        r12_s.append(p12); r12_lo.append(a12); r12_hi.append(b12)
        r13_s.append(p13); r13_lo.append(a13); r13_hi.append(b13)
    r12_s, r12_lo, r12_hi = map(np.array, (r12_s, r12_lo, r12_hi))
    r13_s, r13_lo, r13_hi = map(np.array, (r13_s, r13_lo, r13_hi))
    axD.fill_between(m3_sorted, r13_lo, r13_hi, color=TEAL, alpha=0.12, lw=0)
    axD.fill_between(m3_sorted, r12_lo, r12_hi, color=N2, alpha=0.14, lw=0)
    axD.plot(m3_sorted, r13_s, '-o', color=TEAL, lw=1.5, ms=3.4)
    axD.plot(m3_sorted, r12_s, '--s', color=N1, lw=1.2, ms=3.0, mfc='white', mew=0.9)
    axD.text(2.07, r13_s[-1], 'Lk₁₃', color=TEAL, fontsize=8.0, fontweight='bold', va='center', ha='left')
    axD.text(2.07, r12_s[-1], 'Lk₁₂', color=N1, fontsize=8.0, fontweight='bold', va='center', ha='left')
    axD.set_xlim(0.05, 2.36)
    axD.set_ylim(-0.03, 1.05)
    axD.set_xticks([0.2, 0.6, 1.0, 1.4, 1.8])
    axD.set_xticklabels(['0.2', '0.6', '1.0', '1.4', '1.8'], fontsize=7.2)
    axD.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axD.set_yticklabels(['0%', '25%', '50%', '75%', '100%'], fontsize=7.2)
    axD.set_xlabel('Third-body mass m₃', fontsize=7.8)
    axD.set_ylabel('Non-zero share among pair-resolved', fontsize=7.8)
    axD.set_title('Pair-specific non-zero prevalence across mass slices', fontsize=8.2, pad=6)
    ptag(axD, 'D', x=-0.20, y=1.12)

    # Panel E: survival curves P(|Lk13| >= x) with Wilson bands and exact grid crossover
    axE = fig.add_subplot(gs[2, 1])
    s13v = np.sort(np.abs(C.loc[ok13 & (C['stability'] == 'S'), 'L13'].values.astype(float)))
    u13v = np.sort(np.abs(C.loc[ok13 & (C['stability'] == 'U'), 'L13'].values.astype(float)))
    xs = np.unique(np.concatenate([np.geomspace(1.0, 1700.0, 400), s13v[(s13v >= 1) & (s13v <= 1700)], u13v[(u13v >= 1) & (u13v <= 1700)]]))
    def surv_and_ci(arr, grid):
        n = len(arr)
        k = n - np.searchsorted(arr, grid, side='left')
        p = k / n
        z = 1.959963984540054
        den = 1.0 + z * z / n
        cen = (p + z * z / (2 * n)) / den
        hw = z * np.sqrt(p * (1.0 - p) / n + z * z / (4 * n * n)) / den
        return p, np.maximum(0.0, cen - hw), np.minimum(1.0, cen + hw)
    ps, psl, psh = surv_and_ci(s13v, xs)
    pu, pul, puh = surv_and_ci(u13v, xs)
    cross_idx = np.where((xs >= 5.0) & (ps > pu))[0]
    x_c = float(xs[cross_idx[0]])
    axE.fill_between(xs, psl, psh, color=TEAL, alpha=0.13, lw=0)
    axE.fill_between(xs, pul, puh, color=CORAL, alpha=0.13, lw=0)
    axE.plot(xs, ps, color=TEAL, lw=1.6, label=f'S (linearly stable, n = {len(s13v):,})')
    axE.plot(xs, pu, color=CORAL, lw=1.4, ls=(0, (5, 3)), label=f'U (unstable, n = {len(u13v):,})')
    axE.axvline(x_c, color=N2, ls=':', lw=1.0, zorder=1)
    axE.annotate(f'crossover\nx = {x_c:.2f}', xy=(x_c, 0.48), xytext=(x_c * 1.55, 0.83),
                 color=N1, fontsize=7.0, va='top', ha='left', linespacing=1.3,
                 arrowprops=dict(arrowstyle='->', color=N2, lw=0.8))
    axE.set_xscale('log')
    axE.set_xlim(1.0, 1700.0)
    axE.set_ylim(0.0, 1.04)
    axE.set_xticks([1, 10, 100, 1000])
    axE.get_xaxis().set_major_formatter(FuncFormatter(lambda v, p: f'{int(round(v)):,}'))
    axE.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axE.set_yticklabels(['0%', '25%', '50%', '75%', '100%'], fontsize=7.2)
    axE.set_xlabel('|Lk₁₃| threshold x (log scale)', fontsize=7.8)
    axE.set_ylabel('Survival P(|Lk₁₃| ≥ x | resolved)', fontsize=7.8)
    axE.legend(loc='upper right', frameon=False, fontsize=7.0, handlelength=1.9, borderpad=0.1)
    axE.set_title('Link magnitude tail among Lk₁₃-resolved orbits', fontsize=8.2, pad=6)
    ptag(axE, 'E', x=-0.19, y=1.12)

    save_main(fig, 'Fig1_census_symmetry_landscape')


def _expand_stored_word(w):
    m = re.fullmatch(r'\(([0-9]+)\)\^(\d+)', w)
    if m:
        return m.group(1) * int(m.group(2))
    assert re.fullmatch(r'[0-9]+', w), w[:30]
    return w


def _short_word_tag(w):
    cw = compact_word(w)
    if len(cw) <= 12:
        return cw
    E = _expand_stored_word(w)
    L = len(E)
    p = next(d for d in range(1, L + 1) if L % d == 0 and E[:d] * (L // d) == E)
    return f'L={L}, p={p}'


def fig2():
    H = 8.55
    fig = plt.figure(figsize=(7.48, H))
    gs = GridSpec(3, 1, figure=fig, left=0.09, right=0.975, top=0.912, bottom=0.065,
                  height_ratios=[1.88, 1.0, 1.12], hspace=0.72)

    s1 = C[(np.isclose(C['m3'], 1.0)) & C['ok_all3'].fillna(False).astype(bool)]
    assert bool((s1['L13'] == s1['L23']).all()), 'Lk13=Lk23 expected on all three-pair-resolved orbits'
    vc = s1['reduced_topological_sequence'].value_counts()
    n_shared_words = int((vc >= 2).sum())
    n_orbits_shared_words = int(vc[vc >= 2].sum())
    n_s1_all = int(len(s1))

    grp_stats = []
    for w, grp in s1.groupby('reduced_topological_sequence'):
        n_trip = int(grp[['L12', 'L13', 'L23']].drop_duplicates().shape[0])
        if len(grp) >= 2:
            grp_stats.append((str(w), int(len(grp)), n_trip))
    grp_stats.sort(key=lambda x: (-x[2], -x[1]))
    top12 = grp_stats[:12]
    n_top12_orbits = sum(x[1] for x in top12)
    assert len(top12) == 12 and compact_word(top12[0][0]) == '(12)^66'

    # Panel A: 3x4 small multiples of (Lk12, Lk13) for W1..W12
    gsA = GridSpecFromSubplotSpec(3, 4, subplot_spec=gs[0, :], hspace=0.74, wspace=0.30)
    w12_list = [x[0] for x in top12]
    sub12 = s1[s1['reduced_topological_sequence'].isin(w12_list)]
    xmin_g, xmax_g = float(sub12['L12'].min()), float(sub12['L12'].max())
    ymin_g, ymax_g = float(sub12['L13'].min()), float(sub12['L13'].max())
    pad_x = 0.14 * (xmax_g - xmin_g)
    pad_y = 0.14 * (ymax_g - ymin_g)
    xl = (-80.0, 1120.0)
    yl = (-80.0, 1100.0)
    axA_list = []
    for i, (w, norb, ntr) in enumerate(top12):
        ax = fig.add_subplot(gsA[i // 4, i % 4])
        axA_list.append(ax)
        grp = s1[s1['reduced_topological_sequence'] == w]
        assert len(grp) == norb and len(grp[['L12', 'L13', 'L23']].drop_duplicates()) == ntr
        col = AMBER if i == 0 else TEAL
        ax.scatter(grp['L12'].values, grp['L13'].values, s=24, facecolor=col, edgecolor='white', lw=0.5, alpha=0.82, zorder=3)
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.tick_params(labelsize=6.0, length=2.2, pad=1.5)
        if i % 4 != 0:
            ax.tick_params(labelleft=False)
        if i // 4 != 2:
            ax.tick_params(labelbottom=False)
        tag = _short_word_tag(w)
        ax.set_title(f'W{i+1}: {tag}\nn = {norb}, k = {ntr}', fontsize=6.6, pad=3.5, linespacing=1.25)
        if i // 4 == 2:
            ax.set_xlabel('Lk₁₂', fontsize=6.8, labelpad=1.5)
        if i % 4 == 0:
            ax.set_ylabel('Lk₁₃', fontsize=6.8, labelpad=1.5)
    fig.canvas.draw()
    posA0 = axA_list[0].get_position()
    fig.text(posA0.x0 - 0.042, 0.994, 'A', fontsize=12.5, fontweight='bold', color=INK, va='top', ha='left')
    fig.text(posA0.x0 - 0.015, 0.990,
             f'W1–W12: 12 shared reduced words with largest k (distinct link triples) at m₃ = 1, ties broken by orbit count n.\nShared (Lk₁₂, Lk₁₃) axis limits; Lk₁₃ = Lk₂₃ on all {n_s1_all} three-pair-resolved m₃ = 1 orbits ({n_orbits_shared_words} on {n_shared_words} shared words).',
             fontsize=6.9, color=INK, va='top', ha='left', linespacing=1.35)

    # Panels B and C: full-word counterexample pairs, pair (1,2) highlighted with body 3 in grey
    zg = np.load(os.path.join(IN_FIN, 'fig_geometry.npz'))
    gsBC = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, :], wspace=0.24)
    ex1 = M['word_link']['m3_1__topological_sequence']['top_examples'][0]
    ex2 = M['word_link']['m3_1__topological_sequence']['top_examples'][1]
    for idx_pair, (ex, letter) in enumerate([(ex1, 'B'), (ex2, 'C')]):
        subgs = GridSpecFromSubplotSpec(1, 2, subplot_spec=gsBC[0, idx_pair], wspace=0.13)
        oids = [int(ex['A']['orbit_id']), int(ex['B']['orbit_id'])]
        axes_pair = []
        for j, oid in enumerate(oids):
            rr = C[C['orbit_id'] == oid].iloc[0]
            ax = fig.add_subplot(subgs[0, j])
            draw_two_curves(
                ax, zg[f'r_{oid}'],
                f"{rr['label']} [{rr['stability']}]",
                f"Lk₁₃ = {int(rr['L13'])}\nLk₁₂ = {int(rr['L12'])}",
                None, compact=True,
            )
            axes_pair.append(ax)
        ax0 = axes_pair[0]
        fig.canvas.draw()
        pos0 = axes_pair[0].get_position()
        pos1 = axes_pair[1].get_position()
        gap_lk = abs(int(ex['A']['L12']) - int(ex['B']['L12']))
        fig.text(pos0.x0, pos0.y1 + 0.082,
                 f"Same full word ({int(ex['word_len'])} chars) at m₃ = 1\nLk₁₂ differs by {gap_lk} between U and S",
                 fontsize=6.8, color=INK, fontweight='bold', va='top', ha='left', linespacing=1.25)
        fig.text(pos0.x0 - 0.042, pos0.y1 + 0.090, letter, fontsize=12.5, fontweight='bold', color=INK, va='top', ha='left')
        handles_tr = [
            Line2D([0], [0], color=TEAL, lw=1.2, label='body 1'),
            Line2D([0], [0], color=CORAL, lw=1.2, label='body 2'),
            Line2D([0], [0], color=N2, lw=1.2, label='body 3 (grey)'),
        ]
        leg = fig.legend(handles=handles_tr, ncol=3, frameon=False, fontsize=6.1, handlelength=1.0,
                         handletextpad=0.3, columnspacing=0.75, loc='lower left',
                         bbox_to_anchor=(pos0.x0 - 0.012, pos0.y1 + 0.027))
        fig.add_artist(leg)

    # Panels D and E: k distribution across 91 shared reduced words and 4-scope multi-valued forest
    gsDE = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2, :], wspace=0.50, width_ratios=[1.05, 1.0])
    axD1 = fig.add_subplot(gsDE[0, 0])
    counts_k = {}
    for w, grp in s1.groupby('reduced_topological_sequence'):
        if len(grp) >= 2:
            k = grp[['L12', 'L13', 'L23']].drop_duplicates().shape[0]
            counts_k[k] = counts_k.get(k, 0) + 1
    ks = sorted(counts_k.keys())
    assert sum(counts_k.values()) == n_shared_words
    cols = [N2 if k == 1 else TEAL for k in ks]
    for k in ks:
        axD1.plot([k, k], [0, counts_k[k]], color=N2 if k == 1 else TEAL, lw=1.4, zorder=2)
    axD1.scatter(ks, [counts_k[k] for k in ks], s=32, color=cols, zorder=3, edgecolor='white', lw=0.6)
    axD1.set_xlim(0.2, 10.8)
    axD1.set_ylim(0, 44)
    axD1.set_xticks(range(1, 11))
    axD1.tick_params(labelsize=7.0)
    axD1.set_xlabel('Distinct link triples k per shared reduced word', fontsize=7.2)
    axD1.set_ylabel('Number of shared reduced words', fontsize=7.2)
    wr = M['word_link']['m3_1__reduced_topological_sequence']
    axD1.text(0.56, 0.95, f"{wr['k_multi_orbit_words_with_distinct_links']}/{wr['n_multi_orbit_words']} ({100*wr['frac_multi_words_multi_links']['p']:.2f}%)\nhave k ≥ 2 (Wilson 95% CI\n[{100*wr['frac_multi_words_multi_links']['lo']:.1f}%, {100*wr['frac_multi_words_multi_links']['hi']:.1f}%])",
              transform=axD1.transAxes, fontsize=6.8, color=INK, va='top', linespacing=1.3)
    ptag(axD1, 'D', x=-0.23, y=1.13)

    axD2 = fig.add_subplot(gsDE[0, 1])
    defs = [
        ('m₃ = 1\nreduced', M['word_link']['m3_1__reduced_topological_sequence']),
        ('m₃ = 1\nfull', M['word_link']['m3_1__topological_sequence']),
        ('All m₃\nreduced', M['word_link']['all_m3__reduced_topological_sequence']),
        ('All m₃\nfull', M['word_link']['all_m3__topological_sequence']),
    ]
    ypos = np.array([4.05, 2.75, 1.45, 0.15])
    for y, (lab, d) in zip(ypos, defs):
        k = int(d['k_multi_orbit_words_with_distinct_links'])
        n = int(d['n_multi_orbit_words'])
        lo, hi = proportion_confint(k, n, method='wilson')
        col = TEAL if 'm₃ = 1' in lab else CORAL
        axD2.plot([lo, hi], [y, y], color=col, lw=2.0, solid_capstyle='butt')
        axD2.scatter([k / n], [y], s=30, color=col, zorder=4)
        axD2.text(1.305, y, f'{k}/{n}\n({100*k/n:.2f}%)', fontsize=6.4, color=col, fontweight='bold', va='center', ha='right', linespacing=1.2)
    axD2.set_yticks(ypos)
    axD2.set_yticklabels([x[0] for x in defs], fontsize=6.9, linespacing=1.2)
    axD2.set_xlim(0.80, 1.31)
    axD2.set_xticks([0.85, 0.90, 0.95, 1.00])
    axD2.set_xticklabels(['85%', '90%', '95%', '100%'], fontsize=6.2)
    axD2.set_ylim(-0.5, 4.7)
    axD2.set_xlabel('Multi-valued share with Wilson 95% CI', fontsize=7.2)
    ptag(axD2, 'E', x=-0.22, y=1.13)

    save_main(fig, 'Fig2_symbolic_words_non_function')


def fig3():
    H = 7.6
    fig = plt.figure(figsize=(7.48, H))
    gs = GridSpec(2, 2, figure=fig, left=0.085, right=0.975, top=0.945, bottom=0.095, wspace=0.44, hspace=0.56)

    pa = pd.read_parquet(os.path.join(IN_RES, 'phantom_pair_audit.parquet'))
    cert = pa[pa['ok_census'] == True]
    non = pa[pa['ok_census'] == False]
    ph = M['phantom']

    axA = fig.add_subplot(gs[0, 0])
    axA.scatter(cert['d_poly3d'], cert['d_same_time'], s=12, color=TEAL, alpha=0.42, edgecolors='none')
    axA.scatter(non['d_poly3d'], non['d_same_time'], s=13, facecolor=CORAL, alpha=0.55, edgecolors='none')
    axA.set_xscale('log')
    axA.set_yscale('log')
    axA.set_xlim(3e-15, 5.0)
    axA.set_ylim(1e-5, 5.0)
    axA.set_xlabel('3D non-simultaneous polyline separation')
    axA.set_ylabel('Simultaneous star separation')
    axA.axvline(1e-4, color=N2, ls=':', lw=0.9)
    axA.text(1.25e-4, 3.6, '10⁻⁴', fontsize=6.5, color=N1, va='top')
    handles_a = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor=CORAL, alpha=0.75, markersize=5.0, label=f'Unresolved (n = {len(non)})'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor=TEAL, alpha=0.75, markersize=5.0, label=f'Resolved (n = {len(cert)})'),
    ]
    axA.legend(handles=handles_a, loc='lower right', frameon=False, fontsize=7.0, borderpad=0.1, labelspacing=0.3)
    ptag(axA, 'A', x=-0.21, y=1.13)

    axB = fig.add_subplot(gs[0, 1])
    for arr, col, ls in [(non['d_poly3d'].values, CORAL, (0, (5, 3))), (cert['d_poly3d'].values, TEAL, '-')]:
        s = np.sort(arr)
        y = np.arange(1, len(s) + 1) / len(s)
        axB.plot(s, y, color=col, lw=1.7, drawstyle='steps-post', ls=ls)
        axB.plot([np.median(s), np.median(s)], [0, 1.0], color=col, ls=':', lw=0.9)
    axB.set_xscale('log')
    axB.set_xlim(2e-15, 3.0)
    axB.set_ylim(0, 1.52)
    axB.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axB.set_xlabel('3D non-simultaneous polyline separation')
    axB.set_ylabel('Empirical cumulative fraction')
    phc = REV_EXTRA['phantom_orbit_cluster_bootstrap_full']['d_poly3d']
    dv, dlo, dhi = float(phc['obs_cliffs_delta']), float(phc['ci95'][0]), float(phc['ci95'][1])
    assert abs(dv - (-0.883456893)) < 1e-6 and abs(dlo - (-0.91785861)) < 1e-6
    def _sci3(x):
        s = f'{x:.2e}'
        mant, ex = s.split('e')
        sup = str(int(ex)).replace('-', '⁻')
        for d in '0123456789':
            sup = sup.replace(d, '⁰¹²³⁴⁵⁶⁷⁸⁹'[int(d)])
        return f'{mant} × 10{sup}'
    _s_non = _sci3(float(np.median(non['d_poly3d'].values)))
    _s_cert = _sci3(float(np.median(cert['d_poly3d'].values)))
    assert _s_non == '9.63 × 10⁻⁷' and _s_cert == '1.88 × 10⁻⁴', (_s_non, _s_cert)
    axB.text(0.03, 0.985, f'Unresolved median: {_s_non}', color=CORAL, fontsize=6.5, fontweight='bold', transform=axB.transAxes, va='top')
    axB.text(0.03, 0.902, f'Resolved median: {_s_cert}', color=TEAL, fontsize=6.5, fontweight='bold', transform=axB.transAxes, va='top')
    axB.text(0.03, 0.819, f"Cliff δ = {dv:.3f} (95% CI [{dlo:.3f}, {dhi:.3f}])", color=N1, fontsize=6.2, transform=axB.transAxes, va='top')
    axB.text(0.03, 0.736, '10,000 orbit-cluster resamples', color=N1, fontsize=6.1, transform=axB.transAxes, va='top')
    ptag(axB, 'B', x=-0.20, y=1.13)

    gsC = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], hspace=0.86)
    rs = ph['resolution_sweep']
    tols = rs['TOLS']
    axC1 = fig.add_subplot(gsC[0, 0])
    for key, col, ls in [('noncert', CORAL, (0, (4, 2))), ('cert', TEAL, '-')]:
        rates = rs['adjacent_change_rates_from_parquet'][key]
        assert len(rates) == 4
        y = np.array([r['p'] for r in rates])
        lo = np.array([r['lo'] for r in rates])
        hi = np.array([r['hi'] for r in rates])
        axC1.errorbar(np.arange(4), y, yerr=[y - lo, hi - y], fmt='o' if key == 'noncert' else 's', color=col, ms=3.4, lw=1.2, capsize=2.4, elinewidth=0.9, mfc=CORAL if key == 'noncert' else TEAL, ls=ls)
    axC1.set_xticks(np.arange(4))
    axC1.set_xticklabels(['10⁻⁴→3×10⁻⁵', '3×10⁻⁵→10⁻⁵', '10⁻⁵→3×10⁻⁶', '3×10⁻⁶→10⁻⁶'], fontsize=6.1)
    axC1.set_xlim(-0.35, 3.35)
    axC1.set_ylim(-0.035, 0.50)
    axC1.set_yticks([0, 0.2, 0.4])
    axC1.set_yticklabels(['0%', '20%', '40%'], fontsize=6.8)
    axC1.set_title('(i) Ungated L_proj integer change vs next finer tolerance', fontsize=7.2, pad=4)
    axC1.text(0.08, 0.36, 'Unresolved', color=CORAL, fontsize=6.8, fontweight='bold')
    axC1.text(2.42, 0.03, 'Resolved', color=TEAL, fontsize=6.8, fontweight='bold')
    ptag(axC1, 'C', x=-0.23, y=1.28)

    axC2 = fig.add_subplot(gsC[1, 0])
    xpos5 = np.arange(len(tols))
    for key, col, ls, fmt in [('cert', TEAL, '-', 's'), ('noncert', CORAL, (0, (4, 2)), '^')]:
        rates = rs['lb_pos_rates_from_parquet'][key]
        y = np.array([r['p'] for r in rates])
        lo = np.array([r['lo'] for r in rates])
        hi = np.array([r['hi'] for r in rates])
        axC2.errorbar(xpos5, y, yerr=[y - lo, hi - y], fmt=fmt, color=col, ms=3.2, lw=1.2, capsize=2.4, elinewidth=0.9, mfc='white' if key == 'noncert' else TEAL, ls=ls)
    axC2.set_xticks(xpos5)
    axC2.set_xticklabels(['10⁻⁴', '3×10⁻⁵', '10⁻⁵', '3×10⁻⁶', '10⁻⁶'], fontsize=6.7)
    axC2.set_xlim(-0.35, 4.35)
    axC2.set_ylim(-0.04, 1.34)
    axC2.set_yticks([0, 0.5, 1.0])
    axC2.set_yticklabels(['0%', '50%', '100%'], fontsize=6.8)
    axC2.set_title('(ii) Polyline margin pass rate (lb > 0)', fontsize=7.2, pad=4)
    axC2.set_xlabel('Polyline integration tolerance (coarse → fine)', fontsize=7.3)
    axC2.text(-0.22, 0.76, 'Resolved', color=TEAL, fontsize=6.8, fontweight='bold')
    axC2.text(1.32, 0.40, f"5-tol change: {rs['test_OR_fisher_P']['noncert_k_n'][0]}/{rs['test_OR_fisher_P']['noncert_k_n'][1]} vs {rs['test_OR_fisher_P']['cert_k_n'][0]}/{rs['test_OR_fisher_P']['cert_k_n'][1]}\nOR {rs['OR_woolf_ci']['or']:.2f} [{rs['OR_woolf_ci']['lo']:.2f}, {rs['OR_woolf_ci']['hi']:.2f}]\nFisher P = {rs['test_OR_fisher_P']['P_fisher']:.4f}",
              transform=axC2.transData, fontsize=6.1, color=N1, va='center', ha='left', linespacing=1.25)

    axD = fig.add_subplot(gs[1, 1])
    fg = M['finegrid']['by_pair']
    rows_d = []
    for pt, plab in [('12', '(1,2)'), ('13', '(1,3)'), ('23', '(2,3)')]:
        d = fg[pt]
        rows_d.append((f'Pair {plab}\nre-resolved', d['still_cert_wilson'], 'open'))
        rows_d.append((f'Pair {plab}\nLk unchanged', d['integer_agreement_given_still_cert_wilson'], 'fill'))
    yp = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0])
    for y, (lab, w, style) in zip(yp, rows_d):
        cbar = N1 if style == 'open' else TEAL
        axD.plot([w['lo'], w['hi']], [y, y], color=cbar, lw=1.8, zorder=3)
        axD.scatter([w['p']], [y], s=28, facecolor=TEAL if style == 'fill' else 'white', edgecolor=cbar, lw=1.1, zorder=4)
        axD.text(1.38, y, f'{w["k"]}/{w["n"]} ({100*w["p"]:.2f}%)', va='center', ha='right', fontsize=6.4, color=N1)
    axD.axvline(1.0, color=N2, ls=':', lw=0.9, zorder=1)
    axD.set_yticks(yp)
    axD.set_yticklabels([r[0] for r in rows_d], fontsize=6.5, linespacing=1.2)
    axD.set_xlim(0.76, 1.39)
    axD.set_ylim(-0.65, 5.65)
    axD.set_xticks([0.8, 0.9, 1.0])
    axD.set_xticklabels(['80%', '90%', '100%'], fontsize=6.8)
    axD.set_xlabel('Proportion with Wilson 95% CI', fontsize=7.2)
    ka = int(M['finegrid']['total_integer_agreement_pair_evals'])
    na = int(M['finegrid']['total_still_cert_pair_evals'])
    loa, hia = proportion_confint(ka, na, method='wilson')
    axD.set_title(f"Integer retention given re-resolution\n{ka}/{na} (Wilson 95% CI [{100*loa:.2f}%, {100*min(hia, 1.0):.2f}%])",
                  fontsize=7.1, fontweight='bold', color=TEAL, pad=7, linespacing=1.3)
    ptag(axD, 'D', x=-0.14, y=1.13)

    save_main(fig, 'Fig3_phantoms_and_resolution')


def fig4():
    H = 9.1
    fig = plt.figure(figsize=(7.48, H))
    gs = GridSpec(3, 2, figure=fig, left=0.122, right=0.965, top=0.97, bottom=0.065, wspace=0.40, hspace=0.58,
                  height_ratios=[1.34, 1.0, 1.22])

    mrec = M['mass_adaptive']['recomputed_from_parquet']
    intervals = M['mass_adaptive']['intervals']

    axA = fig.add_subplot(gs[0, :])
    ord_int = sorted(intervals, key=lambda r: r['m3_width'])
    for y, r in enumerate(ord_int):
        lo_c, hi_c = r['m3_lo'], r['m3_hi']
        lo_in, hi_in = lo_c + 0.01*r['m3_width'], hi_c - 0.01*r['m3_width']
        axA.plot([lo_c, hi_c], [y, y], color=N3, lw=1.4, zorder=1)
        col = CORAL if r['any_pair_change'] else TEAL
        axA.plot([max(lo_in, r['m3_min_visited']), min(hi_in, r['m3_max_visited'])], [y, y], color=col, lw=1.7, alpha=0.9, zorder=2)
        for b in r['brackets']:
            axA.plot([b['m_a'], b['m_b']], [y, y], color=CORAL, lw=2.6, alpha=0.92, zorder=3)
    axA.axvline(1.0, color=N1, ls='--', lw=0.85, zorder=1)
    axA.text(1.0, 49.6, 'equal mass m₃ = 1', ha='center', va='bottom', fontsize=7.2, color=N1)
    axA.set_xlim(min(r['m3_lo'] for r in intervals) - 0.0008, max(r['m3_hi'] for r in intervals) + 0.004)
    axA.set_ylim(-3.2, 55.0)
    axA.set_yticks([0, 12, 24, 36, 47])
    axA.set_yticklabels(['1', '12', '24', '36', '48'], fontsize=7.0)
    axA.set_ylabel('Rank by m₃ width')
    axA.set_xlabel('Third-body mass ratio m₃ (each segment = one linearly stable interval)')
    xk = axA.get_xlim()[1] * 0.695
    xt = xk + 0.028
    for yy, col, txt in [(26.0, CORAL, f"Visited span with resolved Lk change ({mrec['intervals_with_ge1_pair_change']['k']}/{mrec['intervals_with_ge1_pair_change']['n']})"),
                         (20.0, TEAL, 'Visited inner span, no resolved change'),
                         (14.0, N3, 'Full Chen interval')]:
        axA.plot([xk, xk + 0.020], [yy, yy], color=col, lw=2.4)
        axA.text(xt, yy, txt, fontsize=6.9, color=col if col != N3 else N1, va='center', fontweight='bold' if col == CORAL else 'normal')
    adw = REV_ADAPT
    assert adw['n_outer_attempts_continuation_only'] == 3333 and adw['n_accepted_continuation_states'] == 2496
    axA.text(xk - 0.02, 4.3, f"3,333 outer-step attempts\n2,496 accepted (74.89%), 837 rejected\n2,544 saved states all MS-converged\n(48 anchors + 2,496 accepted states)",
             fontsize=6.6, color=N1, va='center', linespacing=1.35)
    ptag(axA, 'A', x=-0.075, y=1.09)

    axB = fig.add_subplot(gs[1, 0])
    sf = M['mass_adaptive']['stats_fixed_sensitivity']
    fp = sf['intervals_with_at_least_one_certified_pair_change']
    rows_b = [
        ('Adaptive\n(48)', mrec['intervals_with_ge1_pair_change'], 'fill', CORAL),
        ('Adaptive\n(base 32)', mrec['intervals_with_ge1_pair_change_among_base_all3'], 'open', CORAL),
        ('Fixed\n(48)', {'p': fp['p'], 'lo': fp['lo'], 'hi': fp['hi'], 'k': fp['k'], 'n': fp['n']}, 'open', N1),
        ('Pair chg.\n(144)', mrec['pair_intervals_total_change'], 'fill', CORAL),
        ('Full lock\n(144)', mrec['pair_intervals_full_lock'], 'fill', TEAL),
    ]
    yb = np.array([4.8, 3.6, 2.4, 1.2, 0.0])
    for y, (lab, w, st, col) in zip(yb, rows_b):
        axB.plot([w['lo'], w['hi']], [y, y], color=col, lw=1.8)
        axB.scatter([w['p']], [y], s=30, facecolor=col if st == 'fill' else 'white', edgecolor=col, lw=1.1, zorder=4)
        axB.text(1.40, y, f'{w["k"]}/{w["n"]} ({100*w["p"]:.2f}%)', va='center', ha='right', fontsize=6.5, color=INK)
    axB.set_yticks(yb)
    axB.set_yticklabels([r[0] for r in rows_b], fontsize=6.5, linespacing=1.2)
    axB.set_xlim(-0.03, 1.41)
    axB.set_xticks([0, 0.25, 0.5, 0.75])
    axB.set_xticklabels(['0%', '25%', '50%', '75%'], fontsize=7.0)
    axB.set_ylim(-0.6, 5.45)
    axB.set_xlabel('Proportion with Wilson 95% CI', fontsize=7.4)
    ptag(axB, 'B', x=-0.15, y=1.13)

    axC = fig.add_subplot(gs[1, 1])
    spans = np.array([b['span'] for r in intervals for b in r['brackets']], dtype=float)
    assert len(spans) == 183
    srt = np.sort(spans)
    ecdf_y = np.arange(1, len(srt) + 1) / len(srt)
    axC.plot(srt, ecdf_y, color=TEAL, lw=1.9, drawstyle='steps-post')
    med_all = float(np.median(spans))
    axC.axvline(float(srt.min()), color=CORAL, ls='--', lw=1.0)
    axC.axvline(med_all, color=N1, ls=':', lw=1.1)
    axC.set_xscale('log')
    axC.set_xlim(4e-7, 3e-1)
    axC.set_ylim(0, 1.04)
    axC.set_xlabel('Resolved transition-bracket width |Δm₃| (log scale)')
    axC.set_ylabel('Empirical cumulative fraction')
    axC.text(0.05, 0.96, f'Min: {_sci_str(srt.min(), 2)}', color=CORAL, fontsize=6.7, fontweight='bold', va='top', ha='left', transform=axC.transAxes, bbox=dict(facecolor='white', edgecolor='none', pad=0.6))
    axC.text(0.05, 0.87, f'Median (183): {_sci_str(med_all, 2)}', color=N1, fontsize=6.6, va='top', transform=axC.transAxes, bbox=dict(facecolor='white', edgecolor='none', pad=0.6))
    sp_r = M['mass_adaptive']['stats_json']['spearman_width_vs_retention']
    axC.text(0.05, 0.71, f'Width vs retention (n = {sp_r["n"]})\nSpearman ρ = {sp_r["rho"]:.3f}\nP = {sp_r["P"]:.4f}',
             transform=axC.transAxes, fontsize=6.6, color=N1, va='top', ha='left', linespacing=1.35,
             bbox=dict(facecolor='white', edgecolor='none', pad=0.8))
    ptag(axC, 'C', x=-0.20, y=1.13)

    st0 = M['ci0_seamfree']
    pdf = pd.read_parquet(os.path.join(IN_FIN, 'ci0_profile_for_figures.parquet')).sort_values('m3').reset_index(drop=True)
    m_lo_chen, m_hi_chen = M['ci0_collision_free']['m3_lo_chen'], M['ci0_collision_free']['m3_hi_chen']

    axD = fig.add_subplot(gs[2, 0])
    tb = st0['tight_brackets']
    for b in tb:
        axD.axvspan(b['m_lo'], b['m_hi'], color=CORAL, alpha=0.12, lw=0, zorder=1)
    # Plot resolved segments without connecting across unresolved gaps (NaN breaks preserved)
    for valcol, okcol, c in [('L12', 'ok12', TEAL), ('L23', 'ok23', CORAL)]:
        m_vals = pdf['m3'].values
        y_vals = np.where(pdf[okcol].values, pdf[valcol].values, np.nan)
        axD.plot(m_vals, y_vals, '-', color=c, lw=1.4, zorder=4)
        ok_m = pdf[okcol].values
        axD.plot(m_vals[ok_m], pdf.loc[ok_m, valcol].values.astype(float), 'o', color=c, ms=2.6, mec='white', mew=0.35, zorder=5)
    all_l = np.concatenate([pdf.loc[pdf['ok12'], 'L12'].values, pdf.loc[pdf['ok23'], 'L23'].values])
    ymin = float(np.floor(min(all_l) - 2.5))
    ymax = 57.0
    axD.set_ylim(ymin, ymax)
    axD.set_xlim(m_lo_chen, m_hi_chen)
    unc_any = (~pdf['ok12'].values) | (~pdf['ok23'].values)
    axD.plot(pdf.loc[unc_any, 'm3'].values, np.full(int(unc_any.sum()), ymin + 0.42), '|', color=N2, ms=4.5, mew=1.0, zorder=5)
    axD.axhline(float(st0['plateaus']['13']['distinct_cert_values'][0]), color=N2, ls=':', lw=0.9, zorder=2)
    p13_vals = st0['plateaus']['13']['distinct_cert_values']
    l13_txt = (f'Lk₁₃ = {str(p13_vals[0]).replace(chr(45), chr(8722))} at all 218 resolved points' if len(p13_vals) == 1 else f'Lk₁₃ values: {p13_vals}')
    n_l13_res = int(pdf['ok13'].sum())
    axD.text(0.44, 0.43, f'Lk₁₃ = {str(p13_vals[0]).replace(chr(45), chr(8722))} throughout' if len(p13_vals) == 1 else f'Lk₁₃: {p13_vals}',
             transform=axD.transAxes, ha='center', va='center', fontsize=6.8, color=TEAL, fontweight='bold',
             bbox=dict(facecolor='white', edgecolor='none', pad=0.8))
    m_star23 = float(REV_CROSS['pair23']['m3_star_mean'])
    m_star12 = float(REV_CROSS['pair12']['m3_star_mean'])
    for m_star in (m_star23, m_star12):
        axD.axvline(m_star, color=N1, ls='--', lw=0.95, zorder=2)
    b23 = [b for b in tb if b['pair'] == '23'][0]
    b12 = [b for b in tb if b['pair'] == '12'][0]
    axD.annotate('Lk₂₃ 52→44', xy=(b23['m_hi'] + 0.00003, 52.0),
                 xytext=(m_star23 + 0.00030, 54.3),
                 fontsize=6.4, color=CORAL, fontweight='bold', ha='left', va='bottom',
                 bbox=dict(facecolor='white', edgecolor='none', pad=0.6),
                 arrowprops=dict(arrowstyle='->', color=N1, lw=0.8))
    axD.annotate('Lk₁₂ 44→52', xy=(b12['m_hi'] + 0.00003, 52.0),
                 xytext=(m_star12 - 0.00025, 54.3),
                 fontsize=6.4, color=TEAL, fontweight='bold', ha='right', va='bottom',
                 bbox=dict(facecolor='white', edgecolor='none', pad=0.6),
                 arrowprops=dict(arrowstyle='->', color=N1, lw=0.8))
    axD.set_title('ci = 0 (entry 6): pair-selective reconnection', fontsize=7.8, pad=7)
    axD.set_xlabel('Third-body mass ratio m₃')
    axD.set_ylabel('Resolved linking number')
    axD.xaxis.set_major_formatter(FormatStrFormatter('%.4f'))
    axD.tick_params(axis='x', labelsize=6.6)
    for lbl in axD.get_xticklabels():
        lbl.set_rotation(20)
        lbl.set_ha('right')
    ptag(axD, 'D', x=-0.22, y=1.13)

    gsE = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[2, 1], hspace=0.24)
    axE1 = fig.add_subplot(gsE[0, 0])
    axE1.set_yscale('log')
    axE1.plot(pdf['m3'], pdf['dpoly23'], color=CORAL, lw=1.1, alpha=0.9)
    axE1.plot(pdf['m3'], pdf['dpoly12'], color=TEAL, lw=1.1, alpha=0.9)
    axE1.axhline(2.0e-5, color=N1, ls='--', lw=0.9)
    axE1.set_xlim(m_lo_chen, m_hi_chen)
    axE1.set_ylim(1e-7, 5e-1)
    axE1.set_yticks([1e-6, 1e-4, 1e-2])
    axE1.set_yticklabels(['10⁻⁶', '10⁻⁴', '10⁻²'], fontsize=6.5)
    axE1.set_ylabel('3D curve gap (log)', fontsize=7.0)
    axE1.tick_params(labelbottom=False)
    axE1.xaxis.set_major_formatter(FormatStrFormatter('%.4f'))
    axE1.text(0.01, 0.94, '(i) Curve separation', transform=axE1.transAxes, fontsize=7.0, fontweight='bold', va='top', color=INK)
    axE1.text(0.99, 0.90, 'coral: pair (2,3)   teal: pair (1,2)\ndashed: margin 2 × 10⁻⁵', transform=axE1.transAxes,
              fontsize=6.0, color=N1, ha='right', va='top', linespacing=1.25,
              bbox=dict(facecolor='white', edgecolor='none', pad=0.6))
    ptag(axE1, 'E', x=-0.22, y=1.18)

    axE2 = fig.add_subplot(gsE[1, 0])
    dsim_min_curve = np.minimum(np.minimum(pdf['dsim12'], pdf['dsim13']), pdf['dsim23'])
    axE2.plot(pdf['m3'], dsim_min_curve, color=N1, lw=1.4)
    axE2.axhline(float(st0['dsim_min_all']), color=CORAL, ls='--', lw=1.0)
    axE2.set_xlim(m_lo_chen, m_hi_chen)
    axE2.set_ylim(0.29, 0.72)
    axE2.set_yticks([0.4, 0.5, 0.6, 0.7])
    axE2.tick_params(labelsize=6.5)
    axE2.set_ylabel('Min star gap', fontsize=7.0)
    axE2.set_xlabel('Third-body mass ratio m₃', fontsize=7.4)
    axE2.text(0.01, 0.92, '(ii) Equal-time star separation', transform=axE2.transAxes, fontsize=7.0, fontweight='bold', va='top', color=INK)
    axE2.text(0.99, 0.05, f"solid: min star gap   dashed: global minimum {st0['dsim_min_all']:.4f}",
              transform=axE2.transAxes, fontsize=6.1, color=N1, ha='right', va='bottom')
    axE2.xaxis.set_major_formatter(FormatStrFormatter('%.4f'))
    for lbl in axE2.get_xticklabels():
        lbl.set_rotation(20)
        lbl.set_ha('right')

    save_main(fig, 'Fig4_stability_interval_reconnection')


def load_orbit_curves(oid):
    from solver_nb import unpack_u
    from dop853_flow import rhs_state
    from scipy.integrate import solve_ivp
    z = np.load(u_state_file(oid))['u']
    K = (len(z) - 1) // 18
    X, T = unpack_u(z, K)
    m3 = float(C[C['orbit_id'] == oid]['m3'].iloc[0])
    T = float(T)
    ts = np.linspace(0, T, 7000, endpoint=False)
    def ode(t, y):
        out = np.empty(18, dtype=float)
        rhs_state(np.ascontiguousarray(y, dtype=np.float64), m3, out)
        return out
    sol = solve_ivp(ode, (0, T), np.asarray(X[0], dtype=float), method='DOP853', t_eval=ts, rtol=1e-11, atol=1e-13, max_step=T/1800)
    assert sol.success and sol.y.shape == (18, len(ts)), sol.message
    Yf = sol.y.T
    Y = np.stack([Yf[:, 0:3], Yf[:, 3:6], Yf[:, 6:9]], axis=1)
    return Y, T, m3


def rr_title(i, meta_m=None):
    if meta_m is not None:
        oid = int(meta_m['oid'])
        lab = str(C.loc[C['orbit_id'] == oid, 'label'].iloc[0])
        p = str(meta_m['pair'])
        return f'{lab}, pair ({p[0]},{p[1]})'
    oid = 144686 if i == 0 else 143105
    return str(C.loc[C['orbit_id'] == oid, 'label'].iloc[0])


def fig_si():
    zg = np.load(os.path.join(IN_FIN, 'fig_geometry.npz'))
    fig = plt.figure(figsize=(7.48, 5.3))
    gs = GridSpec(2, 2, figure=fig, left=0.10, right=0.97, top=0.90, bottom=0.11, wspace=0.36, hspace=0.46)
    axA = fig.add_subplot(gs[0, 0])
    m3s = sorted(C['m3'].unique())
    for col, key, lab, dy in [(CORAL, '12', 'Lk₁₂ resolved', 0.0), (TEAL, '13', 'Lk₁₃ resolved', 0.025), (AMBER, 'all3', 'All three resolved', -0.03)]:
        ps = []
        for m in m3s:
            sm = C[np.isclose(C['m3'], m)]
            if key == 'all3':
                ps.append(sm['ok_all3'].fillna(False).astype(bool).mean())
            else:
                ps.append(sm[f'ok{key}'].fillna(False).astype(bool).mean())
        axA.plot(m3s, ps, '-o', color=col, ms=3, lw=1.2)
        axA.text(2.06, max(0.03, ps[-1] + dy), lab, color=col, fontsize=6.9, va='center')
    axA.set_xlim(0, 2.72)
    axA.set_ylim(0, 1.04)
    axA.set_xticks([0.1, 0.5, 1.0, 1.5, 2.0])
    axA.set_xlabel('m₃')
    axA.set_ylabel('Resolution fraction (n per slice ≈ 500)')
    ptag(axA, 'A', x=-0.24, y=1.14)

    axB = fig.add_subplot(gs[0, 1])
    n12b = int(C['ok12'].fillna(False).astype(bool).sum())
    n13b = int(C['ok13'].fillna(False).astype(bool).sum())
    for col, Lc, okc in [(CORAL, 'L12', 'ok12'), (TEAL, 'L13', 'ok13')]:
        vals = np.sort(C.loc[C[okc].fillna(False).astype(bool), Lc].astype(float).values)
        q = (np.arange(len(vals)) + 0.5) / len(vals)
        axB.plot(q, vals, color=col, lw=1.5)
    axB.set_yscale('symlog', linthresh=10)
    axB.axhline(0, color=N2, lw=0.8, ls=':')
    axB.set_xlabel('Quantile level q among resolved orbits')
    axB.set_ylabel('Signed Lk (symlog)')
    axB.text(0.06, 0.92, f'Lk₁₂ (n = {n12b:,})', color=CORAL, transform=axB.transAxes, fontsize=7.2, fontweight='bold')
    axB.text(0.06, 0.82, f'Lk₁₃ (n = {n13b:,})', color=TEAL, transform=axB.transAxes, fontsize=7.2, fontweight='bold')
    ptag(axB, 'B', x=-0.19, y=1.14)

    for j, (oid, ptag_L) in enumerate([(144686, 12), (144641, 13)]):
        rr = C[C['orbit_id'] == oid].iloc[0]
        ax = fig.add_subplot(gs[1, j])
        if ptag_L == 12:
            sub = f"triple (Lk₁₂, Lk₁₃, Lk₂₃) = {fmt_triple(rr)}\n(n.r. = not resolved)"
            draw_two_curves(ax, zg[f'r_{oid}'], f'Max Lk₁₂: {rr["label"]}', sub, None)
        else:
            r_arr = zg[f'r_{oid}']
            P1, P3 = r_arr[:, 0, :].astype(float), r_arr[:, 2, :].astype(float)
            u1, u2 = best_proj_pair(P1, P3)
            ax.plot(P1 @ u1, P1 @ u2, color=TEAL, lw=0.42, alpha=0.85)
            ax.plot(P3 @ u1, P3 @ u2, color=CORAL, lw=0.42, alpha=0.85)
            ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f'Max Lk₁₃: {rr["label"]}', fontsize=8.0, fontweight='bold')
            ax.text(0.5, -0.05, f"Lk₁₃ = {int(rr['L13'])}, Lk₂₃ = {int(rr['L23'])}\nLk₁₂: {fmt_lk(rr, '12')}", transform=ax.transAxes, ha='center', va='top', fontsize=7.1)
        ax.texts[-1].set_fontsize(7.0)
        ptag(ax, 'C' if j == 0 else 'D', x=-0.08, y=1.13)
    fig.subplots_adjust(bottom=0.14)
    save_si(fig, 'FigS1_census_slices_and_records')

    fig = plt.figure(figsize=(7.48, 4.05))
    gs = GridSpec(1, 2, figure=fig, left=0.05, right=0.97, top=0.86, bottom=0.19, wspace=0.18)
    meta = json.loads(str(zg['phs_meta_json']))
    for i in range(2):
        A = zg[f'phs{i}_A'].astype(float)
        B = zg[f'phs{i}_B'].astype(float)
        m = meta[i]
        ax = fig.add_subplot(gs[0, i])
        cl = zg[f'phs{i}_closest']
        pA_c, pB_c = cl[:3], cl[3:]
        v = pA_c - pB_c
        u1 = v / np.linalg.norm(v)
        ref = np.array([0.0, 0.0, 1.0]) if abs(u1[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u2 = np.cross(u1, ref)
        u2 /= np.linalg.norm(u2)
        mid = 0.5 * (pA_c + pB_c)
        ax.plot((A - mid) @ u1, (A - mid) @ u2, color=TEAL, lw=0.95, alpha=0.85)
        ax.plot((B - mid) @ u1, (B - mid) @ u2, color=CORAL, lw=0.95, alpha=0.85)
        pA_at_t2 = A[int(round(m['t2_frac'] * len(A))) % len(A)]
        ax.scatter([(pA_c - mid) @ u1], [(pA_c - mid) @ u2], s=24, color=TEAL, zorder=5)
        ax.scatter([(pB_c - mid) @ u1], [(pB_c - mid) @ u2], s=24, color=CORAL, zorder=5)
        ax.scatter([(pA_at_t2 - mid) @ u1], [(pA_at_t2 - mid) @ u2], s=28, facecolor='white', edgecolor=TEAL, lw=1.2, zorder=5)
        ax.plot([(pA_c - mid) @ u1, (pA_at_t2 - mid) @ u1], [(pA_c - mid) @ u2, (pA_at_t2 - mid) @ u2], color=TEAL, lw=0.8, ls='--', alpha=0.8)
        ax.set_aspect('equal')
        ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_color(N3)
        dmin_c = float(m['d_local_approach'])
        ax.set_title(f"{rr_title(i, m)}: curve gap {dmin_c:.2e}", fontsize=7.6, fontweight='bold')
        ax.text(0.0, -0.06, f"t₁/T = {m['t1_frac']:.4f}, t₂/T = {m['t2_frac']:.4f}\nsimultaneous star gap at t₁ = {m['sim_sep_at_t1']:.3f}; open circle = A at t₂",
                transform=ax.transAxes, fontsize=6.7, color=INK, va='top')
        axins = ax.inset_axes([0.56, 0.56, 0.42, 0.41])
        hw = max(6.0 * dmin_c, 5e-6)
        axins.plot((A - mid) @ u1, (A - mid) @ u2, color=TEAL, lw=1.5)
        axins.plot((B - mid) @ u1, (B - mid) @ u2, color=CORAL, lw=1.5)
        axins.plot([(pA_c - mid) @ u1, (pB_c - mid) @ u1], [(pA_c - mid) @ u2, (pB_c - mid) @ u2], color=N1, lw=1.1, ls='--')
        axins.scatter([(pA_c - mid) @ u1, (pB_c - mid) @ u1], [(pA_c - mid) @ u2, (pB_c - mid) @ u2], s=16, color=[TEAL, CORAL], zorder=5)
        axins.set_xlim(-hw, hw)
        axins.set_ylim(-hw, hw)
        axins.set_aspect('equal')
        axins.set_xticks([]); axins.set_yticks([])
        axins.set_axis_off()
        from matplotlib.patches import Rectangle as _Rect
        axins.add_patch(_Rect((0, 0), 1, 1, transform=axins.transAxes, fill=False, edgecolor=N1, linewidth=0.85, clip_on=False, zorder=20))
        xr_rng = np.ptp((A - mid) @ u1)
        ax.add_patch(Ellipse((0.0, 0.0), width=0.12 * xr_rng, height=0.12 * xr_rng, fill=False, ec=N1, ls=':', lw=0.9, zorder=6))
        ptag(ax, 'A' if i == 0 else 'B', x=-0.03, y=1.13)
    save_si(fig, 'FigS2_delayed_close_pass_geometry')

    fig2_oids = {143926, 144379, 143461, 143656}
    cok = C[C['ok12'].fillna(False).astype(bool) & C['ok13'].fillna(False).astype(bool) & C['ok23'].fillna(False).astype(bool) & C['ok_curve'].fillna(False).astype(bool)].copy()
    cok = cok[~cok['orbit_id'].isin(fig2_oids)]
    best_pair = None
    for w, grp in cok.groupby('reduced_topological_sequence'):
        if grp['m3'].nunique() < 2:
            continue
        recs = grp.to_dict('records')
        for a_i in range(len(recs)):
            for b_i in range(a_i + 1, len(recs)):
                ra, rb = recs[a_i], recs[b_i]
                if np.isclose(float(ra['m3']), float(rb['m3'])):
                    continue
                dl = abs(int(ra['L12']) - int(rb['L12']))
                if best_pair is None or (dl > best_pair[0] or (dl == best_pair[0] and min(int(ra['orbit_id']), int(rb['orbit_id'])) < min(best_pair[1], best_pair[2]))):
                    best_pair = (dl, min(int(ra['orbit_id']), int(rb['orbit_id'])), max(int(ra['orbit_id']), int(rb['orbit_id'])))
    assert best_pair is not None, 'No cross-m3 shared reduced word pair found'
    o1, o2 = best_pair[1], best_pair[2]
    rr1 = C[C['orbit_id'] == o1].iloc[0]
    rr2 = C[C['orbit_id'] == o2].iloc[0]
    fig = plt.figure(figsize=(7.48, 5.5))
    gs_top = GridSpec(1, 2, figure=fig, left=0.05, right=0.97, top=0.85, bottom=0.53, wspace=0.20)
    for j, (oid, rr) in enumerate([(o1, rr1), (o2, rr2)]):
        Ya, _, _ = load_orbit_curves(oid)
        ax = fig.add_subplot(gs_top[0, j])
        draw_two_curves(ax, Ya, f'{rr["label"]}  (m₃ = {float(rr["m3"]):.2f})',
                        f'Lk₁₂ = {int(rr["L12"])}; (Lk₁₃, Lk₂₃) = ({int(rr["L13"])}, {int(rr["L23"])})', None)
        ax.texts[-1].set_fontsize(6.9)
    cw3 = compact_word(str(rr1['reduced_topological_sequence']))
    cw3s = cw3 if len(cw3) <= 22 else cw3[:20] + '…'
    fig.text(0.025, 0.915, 'A', fontsize=12.5, fontweight='bold', color=INK, ha='left', va='center')
    fig.text(0.085, 0.915, f'Same reduced word {cw3s} at m₃ = {float(rr1["m3"]):.2f} vs m₃ = {float(rr2["m3"]):.2f}: |ΔLk₁₂| = {abs(int(rr1["L12"]) - int(rr2["L12"]))}',
             fontsize=7.3, color=CORAL, fontweight='bold', ha='left', va='center')

    gs_bot = GridSpec(1, 1, figure=fig, left=0.25, right=0.97, top=0.38, bottom=0.11)
    axB = fig.add_subplot(gs_bot[0, 0])
    defs = [
        ('Full word, m₃ = 1', M['word_link']['m3_1__topological_sequence']),
        ('Reduced word, m₃ = 1', M['word_link']['m3_1__reduced_topological_sequence']),
        ('Full word, all m₃', M['word_link']['all_m3__topological_sequence']),
        ('Reduced word, all m₃', M['word_link']['all_m3__reduced_topological_sequence']),
    ]
    yp = np.linspace(3.0, 0.0, len(defs))
    for y, (lab, d) in zip(yp, defs):
        k = int(d['same_word_different_link_pair_count'])
        n = int(d['same_word_pair_count'])
        lo, hi = proportion_confint(k, n, method='wilson')
        axB.plot([lo, hi], [y, y], color=TEAL, lw=2.2)
        axB.scatter([k/n], [y], s=38, color=CORAL, zorder=4)
        axB.text(1.004, y, f'{k:,}/{n:,} ({100*k/n:.2f}%)', va='center', fontsize=7.2)
    axB.set_yticks(yp)
    axB.set_yticklabels([d[0] for d in defs], fontsize=7.5)
    axB.set_xlim(0.89, 1.145)
    axB.set_xticks([0.90, 0.95, 1.0])
    axB.set_xticklabels(['90%', '95%', '100%'])
    axB.set_xlabel('Within-word orbit pairs with different resolved link triples (Wilson 95% CI)', fontsize=7.6)
    ptag(axB, 'B', x=-0.32, y=1.13)
    save_si(fig, 'FigS3_additional_words_and_pair_disagreement')
    json.dump({
        'orbit_id_A': int(o1), 'label_A': str(rr1['label']), 'm3_A': float(rr1['m3']),
        'L12_A': int(rr1['L12']), 'L13_A': int(rr1['L13']), 'L23_A': int(rr1['L23']),
        'orbit_id_B': int(o2), 'label_B': str(rr2['label']), 'm3_B': float(rr2['m3']),
        'L12_B': int(rr2['L12']), 'L13_B': int(rr2['L13']), 'L23_B': int(rr2['L23']),
        'delta_L12_abs': int(best_pair[0]), 'reduced_word_compact': compact_word(str(rr1['reduced_topological_sequence'])),
        'reduced_word_char_len': len(str(rr1['reduced_topological_sequence'])),
        'criterion': 'Maximum |Delta Lk12| among all-three-resolved MS-converged census orbits (excluding Fig 2B/2C pairs) sharing the exact reduced_topological_sequence string across distinct m3 slices',
    }, open(S3_META_OUT, 'w'), indent=2)


if __name__ == '__main__':
    fig1()
    fig2()
    fig3()
    fig4()
    fig_si()
    print('ALL FIGURES GENERATED OK')
