# -*- coding: utf-8 -*-
import json, os, re

tex_path = os.path.join(BUILD, 'Supplementary_Material.tex')
raw_full = open(tex_path, 'rb').read().decode('utf-8')
b_ = chr(92)
tex_clean = re.sub(b_*4 + r'(?=[a-zA-Z])', lambda m: b_, raw_full)
tex_clean = tex_clean.replace(b_*2 + '_', b_ + '_').replace(b_*2 + '%', b_ + '%')
assert '$$' not in tex_clean, 'Double dollar $$ found in LaTeX (adjacent inline math collision)'
assert tex_clean.count(chr(96)*2) == tex_clean.count(chr(39)*2), "Unbalanced LaTeX double quotes `` or ''"
_bd = 0
for _mb in re.finditer(r"(?<!\\)[{}]", tex_clean):
    _bd += 1 if _mb.group(0) == "{" else -1
    assert _bd >= 0, "Unbalanced closing brace in .tex"
assert _bd == 0, "Unbalanced braces in .tex"
for _nm, _ch in [('TAB', '\t'), ('CR', '\r'), ('BS', '\x08'), ('FF', '\x0c'), ('VT', '\x0b'), ('BEL', '\x07')]:
    assert _ch not in tex_clean, f'Control char {_nm} found in final LaTeX!'

with open(tex_path, 'w', encoding='utf-8') as f:
    f.write(tex_clean)

lines = tex_clean.splitlines()
for ln_no, ln in enumerate(lines, 1):
    pos = 0
    while True:
        p_pct = ln.find('%', pos)
        if p_pct == -1:
            break
        nb = 0
        k = p_pct - 1
        while k >= 0 and ln[k] == '\\':
            nb += 1
            k -= 1
        assert nb % 2 == 1, f'Unescaped or double-backslash % at line {ln_no}: {ln!r}'
        pos = p_pct + 1
    dollars = 0
    for m_d in re.finditer(r'\$', ln):
        p_d = m_d.start()
        nb = 0
        k = p_d - 1
        while k >= 0 and ln[k] == '\\':
            nb += 1
            k -= 1
        if nb % 2 == 0:
            dollars += 1
    assert dollars % 2 == 0, f'Odd unescaped $ count on line {ln_no}: {ln!r}'

for env_name in ['table', 'longtable', 'tabularx', 'equation', 'aligned', 'align*', 'proof', 'theorem', 'lemma', 'corollary', 'enumerate', 'itemize', 'figure', 'center']:
    nb_b = len(re.findall(r'\\begin\{' + re.escape(env_name) + r'\}', tex_clean))
    nb_e = len(re.findall(r'\\end\{' + re.escape(env_name) + r'\}', tex_clean))
    assert nb_b == nb_e, f'Environment {env_name} mismatch: begin={nb_b}, end={nb_e}'

i_scan = 0
while i_scan < len(lines):
    ln_s = lines[i_scan]
    if '\\begin{tabularx}' in ln_s:
        rest_tx = ln_s.split(b_ + 'begin{tabularx}', 1)[1]
        def _second_balanced_group(txt):
            i0 = txt.index('{')
            d = 0; i = i0
            while i < len(txt):
                if txt[i] == '{': d += 1
                elif txt[i] == '}':
                    d -= 1
                    if d == 0: break
                i += 1
            j0 = txt.index('{', i + 1)
            d = 0; j = j0
            while j < len(txt):
                if txt[j] == '{': d += 1
                elif txt[j] == '}':
                    d -= 1
                    if d == 0: break
                j += 1
            return txt[j0+1:j]
        colspec_clean = re.sub(r'@' + b_ + '{[^}]*' + b_ + '}', ' ', _second_balanced_group(rest_tx))
        ncols_env = sum(1 for t in colspec_clean.split() if t in ('L', 'C', 'R'))
        blk = [ln_s]
        i_scan += 1
        while i_scan < len(lines) and '\\end{tabularx}' not in lines[i_scan]:
            blk.append(lines[i_scan])
            i_scan += 1
        blk.append(lines[i_scan])
        body_txt = '\n'.join(blk).split('\\midrule', 1)[1].split('\\bottomrule')[0]
        for rline in body_txt.splitlines():
            rs = rline.strip()
            if not rs.endswith(r'\\'):
                continue
            body_cells = rs[:-2]
            n_amp = len(re.findall(r'(?<!\\)&', body_cells))
            assert n_amp == ncols_env - 1, f'tabularx expected {ncols_env-1} & but got {n_amp} in row: {rs[:200]}'
    elif '\\begin{longtable}' in ln_s:
        ncols_lt = ln_s.count('p{')
        blk = [ln_s]
        i_scan += 1
        while i_scan < len(lines) and '\\end{longtable}' not in lines[i_scan]:
            blk.append(lines[i_scan])
            i_scan += 1
        blk.append(lines[i_scan])
        body_txt = '\n'.join(blk)
        for rline in body_txt.splitlines():
            rs = rline.strip()
            if not rs.endswith(r'\\') or rs.startswith('\\') or '\\multicolumn' in rs or '\\begin{longtable}' in rs:
                continue
            body_cells = rs[:-2]
            n_amp = len(re.findall(r'(?<!\\)&', body_cells))
            assert n_amp == ncols_lt - 1, f'longtable expected {ncols_lt-1} & but got {n_amp} in row: {rs[:200]}'
    i_scan += 1

labels_def = set(re.findall(r'\\label\{([^}]+)\}', tex_clean))
refs_used = set(re.findall(r'\\ref\{([^}]+)\}', tex_clean))
missing_refs = refs_used - labels_def
assert not missing_refs, f'Undefined \\ref targets: {missing_refs}'
assert '-999999' not in tex_clean and '−999999' not in tex_clean
assert '<code>' not in tex_clean and '</code>' not in tex_clean
for bd in BAD_DOIS:
    assert bd not in tex_clean
assert '倪' not in tex_clean and '导师' not in tex_clean
_anchor_ce = float([p['close_err'] for p in GLK_0 if abs(float(p['m3']) - 1.0) < 1e-14][0])
assert abs(_anchor_ce / 1e-10 - 2.645) < 0.01, f'anchor cerr mismatch: {_anchor_ce}'
print(f'LaTeX static validator PASSED: {len(lines)} lines, {len(labels_def)} labels, {len(refs_used)} ref targets, {len(TABLE_LABELS)} tables.')
