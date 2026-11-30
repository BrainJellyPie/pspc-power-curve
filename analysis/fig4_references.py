"""Figure 4: physics-structured references and new target farms."""
import os, json, glob, sys, os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from figstyle import setup, panel, COL, lab, INK

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'analysis', 'out')
BASE21 = ['IEC-Bin', 'Poly', 'Logistic5', 'WeibullCDF', 'kNN', 'SVR', 'GPR', 'RF', 'ExtraTrees', 'XGBoost', 'LightGBM',
          'CatBoost', 'XGB-Mono', 'MLP', 'SplineGAM', 'LGBM-Quantile', 'QRF', 'TabPFN-v2', 'LSTM-hist', 'XGB+phys', 'LGBM+phys']
REFS = ['Cp-Bins', 'Cp-Spline', 'Cp-GBDT', 'SD-Spec']
SHOW = ['PSPC'] + REFS
GROUP = {'P1': 'ID', 'P3': 'ID', 'P2': 'Season', 'P5': 'Extrap', 'P4': 'Transfer'}
ARROW = '→'


def load(pats):
    rows = []
    for pat in pats:
        for fn in sorted(glob.glob(os.path.join(RES, pat))):
            for line in open(fn):
                r = json.loads(line)
                if r.get('status') == 'ok':
                    rows.append(r)
    return rows


def merge_fewshot(fs_main, fs_refg):
    """Use the Cp-scale recalibration of the Cp references (fewshot_refg) in place of their affine recalibration."""
    cpr = ['Cp-Bins', 'Cp-Spline', 'Cp-GBDT']
    if fs_refg is None or len(fs_refg) == 0:
        return fs_main
    keep = ~(fs_main['method'].isin(cpr) & (fs_main['regime'] == 'recal'))
    add = fs_refg[fs_refg['method'].isin(cpr) & (fs_refg['regime'] == 'recal')]
    return pd.concat([fs_main[keep], add], ignore_index=True)


main = pd.DataFrame([{k: r.get(k) for k in ['task', 'seed', 'method', 'nrmse', 'picp90', 'aep_bias_pct']}
                     for r in load(['main_s*.jsonl', 'newsite_s*.jsonl'])])
main['group'] = main['task'].map(lambda t: GROUP[t.split('-')[-1]])
tm = main.groupby(['task', 'method'])['nrmse'].mean().unstack()
FK = ['task', 'seed', 'days', 'regime', 'method', 'nrmse', 'picp90']
fs = pd.DataFrame([{k: r.get(k) for k in FK} for r in load(['fewshot_s[0-9].jsonl', 'fewshot_sd.jsonl'])])
fsg = pd.DataFrame([{k: r.get(k) for k in FK} for r in load(['fewshot_refg.jsonl'])])
if len(fs):
    fs = merge_fewshot(fs, fsg)

setup()
fig = plt.figure(figsize=(10.0, 7.4))
gs_top = fig.add_gridspec(1, 1, left=0.08, right=0.985, top=0.86, bottom=0.58)
gs_bot = fig.add_gridspec(1, 3, left=0.2, right=0.985, top=0.43, bottom=0.1, wspace=0.5, width_ratios=[1.55, 0.02, 1])

# (a) zero-shot transfer per direction
ax = fig.add_subplot(gs_top[0, 0])
tr = [t for t in ['K>P-P4', 'P>K-P4', 'K>A-P4', 'P>A-P4', 'A>K-P4', 'A>P-P4', 'K>S-P4', 'P>S-P4', 'A>S-P4', 'K>H-P4',
                  'P>H-P4', 'A>H-P4'] if t in tm.index]
meths = SHOW + ['best data-driven']
w = 0.8 / len(meths)
for j, m in enumerate(meths):
    vals = [tm.loc[t, BASE21].min() if m == 'best data-driven' else tm.loc[t, m] for t in tr]
    ax.bar(np.arange(len(tr)) + (j - (len(meths) - 1) / 2) * w, vals, w * 0.92, color=COL[m], label=lab(m),
           zorder=3 if m == 'PSPC' else 2)
ax.set_xticks(np.arange(len(tr)))
ax.set_xticklabels([t[:3].replace('>', ARROW) for t in tr])
ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
if len(tr) > 6:
    ax.axvline(5.5, color='#9ca3af', lw=0.8, ls='--')
    ax.text(2.5, ax.get_ylim()[1] * 0.98, 'benchmark farms', ha='center', va='top', fontsize=11, color='#6b7280')
    ax.text(8.5, ax.get_ylim()[1] * 0.98, 'new target farms', ha='center', va='top', fontsize=11, color='#6b7280')
ax.set_ylabel('nRMSE (p.u.)')
fig.legend(*ax.get_legend_handles_labels(), ncol=6, loc='upper center', bbox_to_anchor=(0.5, 0.995), fontsize=11.5)
panel(ax, 'a', 'Zero-shot transfer to unseen farms', x=-0.012, y=1.09)

# (b) relative nRMSE of each reference against PSPC per group
ax = fig.add_subplot(gs_bot[0, 0])
groups = [('ID', 'In-distribution'), ('Season', 'Season'), ('Extrap', 'Extrapolation'), ('Transfer', 'Benchmark transfers')]
labels, data = [], {m: [] for m in REFS}
for g, gl in groups:
    ts = [t for t in tm.index if GROUP[t.split('-')[-1]] == g and t[2] not in 'SH']
    labels.append(gl)
    for m in REFS:
        data[m].append(100 * (tm.loc[ts, 'PSPC'].mean() / tm.loc[ts, m].mean() - 1))
ts_new = [t for t in tm.index if t[2] in 'SH']
if ts_new:
    labels.append('New target farms')
    for m in REFS:
        data[m].append(100 * (tm.loc[ts_new, 'PSPC'].mean() / tm.loc[ts_new, m].mean() - 1))
if len(fs):
    r1 = fs[(fs['regime'] == 'recal') & (fs['days'] == 1)].groupby(['task', 'method'])['nrmse'].mean().unstack()
    labels.append('Recalibrated, 1 day')
    for m in REFS:
        data[m].append(100 * (r1['PSPC'].mean() / r1[m].mean() - 1) if m in r1 else np.nan)
y = np.arange(len(labels))
hh = 0.8 / len(REFS)
for j, m in enumerate(REFS):
    ax.barh(y + (j - (len(REFS) - 1) / 2) * hh, data[m], hh * 0.9, color=COL[m], label=lab(m))
ax.axvline(0, color=INK, lw=0.9)
ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.invert_yaxis()
ax.set_xlabel('nRMSE of PSPC relative to the reference (%)')
panel(ax, 'b', 'Error of PSPC relative to the references', x=-0.012, y=1.09)

# (c) coverage of 90% bands
ax = fig.add_subplot(gs_bot[0, 2])
cats = []
cov = {m: [] for m in SHOW}
pc = main.groupby(['group', 'method'])['picp90'].mean().unstack()
for g, gl in [('ID', 'In-dis-\ntribution'), ('Transfer', 'Zero-\nshot')]:
    cats.append(gl)
    for m in SHOW:
        cov[m].append(pc.loc[g, m])
if len(fs):
    rc = fs[(fs['regime'] == 'recal') & (fs['days'] == 1)].groupby('method')['picp90'].mean()
    cats.append('Recalibrated,\n1 day')
    for m in SHOW:
        cov[m].append(rc.get(m, np.nan))
x = np.arange(len(cats))
ww = 0.8 / len(SHOW)
for j, m in enumerate(SHOW):
    ax.bar(x + (j - (len(SHOW) - 1) / 2) * ww, cov[m], ww * 0.9, color=COL[m])
ax.axhline(0.9, color=INK, ls='--', lw=0.9)
ax.set_ylim(0.4, 1.0)
ax.set_xticks(x)
ax.set_xticklabels(cats)
ax.set_ylabel('coverage')
panel(ax, 'c', 'Coverage of 90% bands', x=-0.03, y=1.09)
os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, 'fig4_references.pdf'))
fig.savefig(os.path.join(OUT, 'fig4_references.png'), dpi=110)
print({m: [round(v, 1) for v in data[m]] for m in REFS})
print('saved')
