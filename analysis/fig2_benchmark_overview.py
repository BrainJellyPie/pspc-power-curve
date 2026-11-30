"""Figure 2: per-task nRMSE ranks among PSPC and the 21 baselines, and relative change per group."""
import os, json, glob, sys, os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import FancyBboxPatch
from figstyle import setup, panel, COL, INK

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'analysis', 'out')
BASE21 = ['IEC-Bin', 'Poly', 'Logistic5', 'WeibullCDF', 'kNN', 'SVR', 'GPR', 'RF', 'ExtraTrees', 'XGBoost', 'LightGBM',
          'CatBoost', 'XGB-Mono', 'MLP', 'SplineGAM', 'LGBM-Quantile', 'QRF', 'TabPFN-v2', 'LSTM-hist', 'XGB+phys', 'LGBM+phys']
NAME = {'IEC-Bin': 'IEC bins', 'Logistic5': 'Logistic-5', 'WeibullCDF': 'Weibull-CDF', 'ExtraTrees': 'Extra trees',
        'XGB-Mono': 'XGB-mono', 'SplineGAM': 'Spline GAM', 'LGBM-Quantile': 'LGBM-quantile', 'LSTM-hist': 'LSTM'}
ORDER = ['K-P1', 'P-P1', 'A-P1', 'K-P3', 'P-P3', 'A-P3', 'K-P2', 'P-P2', 'A-P2', 'K-P5', 'P-P5', 'A-P5',
         'K>P-P4', 'P>K-P4', 'K>A-P4', 'P>A-P4', 'A>K-P4', 'A>P-P4']
GROUPS = [('In-distribution', 0, 6, '#0e7490'), ('Season', 6, 9, '#64748b'), ('Extrapolation', 9, 12, '#d97706'),
          ('Cross-farm transfer', 12, 18, '#059669')]
rows = []
for fn in sorted(glob.glob(os.path.join(RES, 'main_s[0-9].jsonl'))):
    for line in open(fn):
        r = json.loads(line)
        if r.get('status') == 'ok' and r['method'] in ['PSPC'] + BASE21:
            rows.append((r['task'], r['seed'], r['method'], r['nrmse']))
d = pd.DataFrame(rows, columns=['task', 'seed', 'method', 'nrmse'])
tm = d.groupby(['task', 'method'])['nrmse'].mean().unstack().loc[ORDER]
rk = tm.rank(axis=1)
avg = rk.mean().sort_values()
meths = list(avg.index)
rel = tm.div(tm.min(axis=1), axis=0)

setup()
fig = plt.figure(figsize=(10.0, 6.8))
ax = fig.add_axes([0.13, 0.155, 0.545, 0.715])
bounds = [1.0, 1.0201, 1.0501, 1.1001, 1.2501, 1.5001, 2.0001, 100]
cols = ['#3b0764', '#5b21b6', '#7c3aed', '#a78bfa', '#c4b5fd', '#ddd6fe', '#f5f3ff']
cmap, norm = ListedColormap(cols), BoundaryNorm(bounds, len(cols))
M = rel.T.loc[meths].values
ax.imshow(M, cmap=cmap, norm=norm, aspect='auto')
for i, m in enumerate(meths):
    for j, t in enumerate(ORDER):
        v = int(rk.loc[t, m])
        ax.text(j, i, str(v), ha='center', va='center', fontsize=10.5, fontweight='bold' if m == 'PSPC' else 'normal',
                color='white' if M[i, j] <= 1.1001 else INK)
ax.set_yticks(range(len(meths)))
ax.set_yticklabels([NAME.get(m, m) for m in meths], fontsize=11)
for tl in ax.get_yticklabels():
    if tl.get_text() == 'PSPC':
        tl.set_color(COL['PSPC']); tl.set_fontweight('bold')
ax.set_xticks(range(len(ORDER)))
ax.set_xticklabels([t.replace('-P4', '').replace('>', '\n→').replace('-', '\n') for t in ORDER], fontsize=10.5)
ax.grid(False)
for _, a, b, c in GROUPS:
    ax.axvline(b - 0.5, color='white', lw=2.5)
for name, a, b, c in GROUPS:
    ax.text((a + b - 1) / 2, -1.3, name, ha='center', va='center', fontsize=11, color='white', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', fc=c, ec='none'))
ax.set_ylim(len(meths) - 0.5, -2.0)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
panel(ax, 'a', 'Per-task nRMSE rank among 22 methods', x=-0.2, y=1.075)
# average rank bars
axb = fig.add_axes([0.683, 0.155, 0.06, 0.715], sharey=ax)
axb.barh(range(len(meths)), avg.values, color=[COL['PSPC'] if m == 'PSPC' else '#94a3b8' for m in meths], height=0.7)
for i, v in enumerate(avg.values):
    axb.text(v + 0.4, i, f'{v:.1f}', va='center', fontsize=10.5)
axb.set_xlim(0, 25)
axb.set_xticks([1, 10, 20])
axb.tick_params(axis='y', left=False, labelleft=False)
axb.axvspan(avg['PSPC'], avg['PSPC'] + 7.78, color=COL['PSPC'], alpha=0.3, lw=0, zorder=0)
axb.axvline(avg['PSPC'] + 7.78, color=COL['PSPC'], lw=1.2, ls='--', zorder=1)
axb.text(avg['PSPC'] + 3.9, -1.3, 'CD', ha='center', va='center', fontsize=10.5, color=INK)
axb.set_xlabel('avg. rank', fontsize=10.5)
axb.grid(False)
for s in ['left', 'top', 'right']:
    axb.spines[s].set_visible(False)
# color legend
lg = fig.add_axes([0.13, 0.012, 0.85, 0.04])
labs = ['≤1.02', '≤1.05', '≤1.1', '≤1.25', '≤1.5', '≤2', '>2']
for k, (c, l) in enumerate(zip(cols, labs)):
    lg.add_patch(FancyBboxPatch((k * 0.06, 0.1), 0.054, 0.8, boxstyle='round,pad=0.0,rounding_size=0.15', fc=c, ec='none'))
    lg.text(k * 0.06 + 0.027, 0.5, l, ha='center', va='center', fontsize=10.5, color='white' if k < 3 else INK)
lg.text(0.435, 0.5, 'color shows the nRMSE relative to the best method of each task', va='center', fontsize=10.5, color=INK)
lg.set_xlim(0, 1); lg.set_ylim(0, 1); lg.axis('off')

# (b) relative change of PSPC against the best baseline of each task, per seed
axv = fig.add_axes([0.85, 0.155, 0.135, 0.715])
best = tm[BASE21].idxmin(axis=1)
pv = d.pivot_table(index=['task', 'seed'], columns='method', values='nrmse')
grp = [('In-dist.', ORDER[0:6], '#0e7490'), ('Season', ORDER[6:9], '#64748b'), ('Extrap.', ORDER[9:12], '#d97706'),
       ('Transfer', ORDER[12:18], '#059669')]
for k, (gl, ts, c) in enumerate(grp):
    v = np.concatenate([100 * (pv.loc[t, 'PSPC'] / pv.loc[t, best[t]] - 1).values for t in ts])
    parts = axv.violinplot([v], positions=[k], vert=False, widths=0.75, showextrema=False)
    for pc in parts['bodies']:
        pc.set_facecolor(c); pc.set_alpha(0.35); pc.set_edgecolor(c)
    axv.scatter(v, k + np.random.default_rng(k).uniform(-0.12, 0.12, len(v)), s=5, color=c, alpha=0.8, lw=0)
    axv.scatter([np.median(v)], [k], s=40, color='white', edgecolor=INK, zorder=4, lw=1.3)
    axv.text(0.5, k - 0.42, f'{np.median(v):+.1f}%, {int((v < 0).sum())}/{len(v)}', fontsize=10.5,
             color=c, ha='center', transform=axv.get_yaxis_transform(), fontweight='bold')
axv.axvline(0, color=INK, lw=0.8)
axv.set_yticks(range(len(grp)))
axv.set_yticklabels([g[0] for g in grp], fontsize=11.5)
axv.set_ylim(len(grp) - 0.4, -0.75)
axv.set_xlabel('Δ nRMSE to best\nbaseline (%)')
panel(axv, 'b', 'Change of PSPC', x=-0.42, y=1.075)
fig.savefig(os.path.join(OUT, 'fig2_benchmark_overview.pdf'))
fig.savefig(os.path.join(OUT, 'fig2_benchmark_overview.png'), dpi=110)
print(avg.round(2).to_dict())
