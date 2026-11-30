"""Figure 3: zero-shot transfer between the three benchmark farms (direction map, binned curves, error and bias)."""
import os, json, glob, sys, os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
from figstyle import setup, panel, COL, lab, INK

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'analysis', 'out')
BASE21 = ['IEC-Bin', 'Poly', 'Logistic5', 'WeibullCDF', 'kNN', 'SVR', 'GPR', 'RF', 'ExtraTrees', 'XGBoost', 'LightGBM',
          'CatBoost', 'XGB-Mono', 'MLP', 'SplineGAM', 'LGBM-Quantile', 'QRF', 'TabPFN-v2', 'LSTM-hist', 'XGB+phys', 'LGBM+phys']
SHOW = ['PSPC', 'TabPFN-v2', 'XGB+phys', 'LGBM+phys', 'IEC-Bin', 'Logistic5']
DIRS = ['K>P-P4', 'P>K-P4', 'K>A-P4', 'P>A-P4', 'A>K-P4', 'A>P-P4']
FARM = {'K': ('Kelmarsh', 'MM92', 92, 2050, '#0e7490'), 'P': ('Penmanshiel', 'MM82', 82, 2050, '#be185d'),
        'A': ('Altahullion', 'SWT-1.3', 62, 1330, '#a16207')}
EDGES = np.arange(0.0, 25.0001, 0.5)
CEN = 0.5 * (EDGES[1:] + EDGES[:-1])

recs = []
for fn in sorted(glob.glob(os.path.join(RES, 'main_s[0-9].jsonl'))):
    for line in open(fn):
        r = json.loads(line)
        if r.get('status') == 'ok' and (r['task'] in DIRS or r['task'] == 'K-P1'):
            recs.append(r)
d = pd.DataFrame([(r['task'], r['seed'], r['method'], r['nrmse'], r['aep_bias_pct']) for r in recs],
                 columns=['task', 'seed', 'method', 'nrmse', 'bias'])
tm = d.groupby(['task', 'method'])['nrmse'].mean().unstack()


def binned(task, method, key):
    rr = [r for r in recs if r['task'] == task and r['method'] == method]
    s = np.sum([r['bins'][key] for r in rr], axis=0)
    c = np.sum([r['bins']['cnt'] for r in rr], axis=0).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(c >= 20, s / c, np.nan)


setup()
fig = plt.figure(figsize=(10.0, 6.6))
gs = fig.add_gridspec(2, 3, left=0.01, right=0.985, top=0.86, bottom=0.08, hspace=0.55, wspace=0.4,
                      width_ratios=[1.05, 1, 1])

# (a) direction map
ax = fig.add_subplot(gs[:, 0])
ax.set_xlim(-0.03, 1.03); ax.set_ylim(0.05, 1.75); ax.axis('off'); ax.set_aspect('equal')
pos = {'K': (0.19, 1.42), 'P': (0.81, 1.42), 'A': (0.5, 0.5)}
R0 = 0.2
CTR = np.mean(list(pos.values()), axis=0)
for f, (x, y) in pos.items():
    name, model, D, Pr, c = FARM[f]
    spr = Pr * 1000 / (np.pi * D ** 2 / 4)
    ax.add_patch(Circle((x, y), R0 + 0.025, fc=c, alpha=0.12, ec='none'))
    ax.add_patch(Circle((x, y), R0, fc='white', ec=c, lw=2.2))
    ax.text(x, y + 0.065, name, ha='center', va='center', fontsize=9.5, fontweight='bold', color=c)
    ax.text(x, y - 0.005, model, ha='center', va='center', fontsize=10.5, color=INK)
    ax.text(x, y - 0.065, f'{spr:.0f} W/m$^2$', ha='center', va='center', fontsize=10.5, color='#6b7280')
best = tm[BASE21].min(axis=1)
for t in DIRS:
    a, b = t[0], t[2]
    (x0, y0), (x1, y1) = pos[a], pos[b]
    v = np.array([x1 - x0, y1 - y0]); L = np.linalg.norm(v); u = v / L; nrm = np.array([-u[1], u[0]])
    off = 0.045 * nrm
    p0 = np.array([x0, y0]) + u * (R0 + 0.035) + off
    p1 = np.array([x1, y1]) - u * (R0 + 0.035) + off
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=16, lw=2.4, color='#34d399'))
    ch = 100 * (tm.loc[t, 'PSPC'] / best[t] - 1)
    inner = np.dot(nrm, CTR - 0.5 * (p0 + p1)) > 0
    if inner and abs(y1 - y0) > 0.1:
        mid = p0 + (0.3 if y0 > y1 else 0.7) * (p1 - p0)
    else:
        mid = p0 + 0.5 * (p1 - p0) + 0.075 * nrm
    ax.text(mid[0], mid[1], f'{ch:+.1f}%'.replace('-', '−'), ha='center', va='center', fontsize=10.5,
            color='white', fontweight='bold', bbox=dict(boxstyle='round,pad=0.25', fc='#047857', ec='none'))
ax.text(0.5, 0.12, 'nRMSE change of PSPC against\nthe best of 21 baselines', ha='center', va='top',
        fontsize=10.5, color=INK)
panel(ax, 'a', 'Zero-shot transfer', x=0.04, y=0.995)

# (b) binned power curves, Kelmarsh to Altahullion
ax = fig.add_subplot(gs[0, 1])
src = binned('K-P1', 'PSPC', 'y')
ax.plot(CEN, src, ls='--', color='#6b7280', lw=1.6, label='source data')
for m in ['IEC-Bin', 'XGB+phys', 'TabPFN-v2']:
    ax.plot(CEN, binned('K>A-P4', m, 'mu'), color=COL[m], lw=1.6, label=lab(m))
mu = binned('K>A-P4', 'PSPC', 'mu')
ax.fill_between(CEN, binned('K>A-P4', 'PSPC', 'lo'), binned('K>A-P4', 'PSPC', 'hi'), color=COL['PSPC'], alpha=0.35, lw=0)
ax.plot(CEN, mu, color=COL['PSPC'], lw=2.4, label='PSPC, 90% band')
ax.plot(CEN, binned('K>A-P4', 'PSPC', 'y'), 'o', ms=4.5, mfc='white', mec=INK, mew=1.1, label='target data')
ax.set_xlim(0, 25); ax.set_ylim(-0.03, 1.08)
ax.set_xlabel('$v_n$ (m/s)'); ax.set_ylabel('$P/P_r$')
ax.legend(loc='lower right', fontsize=9.5, handlelength=1.2, borderaxespad=0.15, labelspacing=0.25, framealpha=0.95)
panel(ax, 'b', 'Kelmarsh to Altahullion', x=-0.03, y=1.1)

# (c) nRMSE per direction, bars for seed means and dots for seeds
ax = fig.add_subplot(gs[0, 2])
x = np.arange(len(DIRS)); w = 0.8 / len(SHOW)
for j, m in enumerate(SHOW):
    xs = x + (j - (len(SHOW) - 1) / 2) * w
    ax.bar(xs, [tm.loc[t, m] for t in DIRS], w * 0.9, color=COL[m], alpha=0.9)
    for k, t in enumerate(DIRS):
        v = d[(d['task'] == t) & (d['method'] == m)]['nrmse'].values
        ax.scatter(np.full(len(v), xs[k]) + np.random.default_rng(j * 10 + k).uniform(-w * 0.25, w * 0.25, len(v)), v,
                   s=5, color=INK, alpha=0.5, lw=0, zorder=3)
ax.set_xticks(x); ax.set_xticklabels([t[:3].replace('>', '→') for t in DIRS], fontsize=10.5)
ax.set_ylabel('nRMSE (p.u.)')
panel(ax, 'c', 'Error per direction', x=-0.03, y=1.1)

# (d) energy bias per direction
ax = fig.add_subplot(gs[1, 1:])
for j, m in enumerate(SHOW):
    xs = x + (j - (len(SHOW) - 1) / 2) * w
    g = d[d['method'] == m].groupby('task')['bias']
    ax.bar(xs, [g.mean()[t] for t in DIRS], w * 0.9, color=COL[m], label=lab(m), yerr=[g.std()[t] for t in DIRS],
           error_kw=dict(lw=0.9, ecolor=INK, capsize=0))
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([t[:3].replace('>', '→') for t in DIRS])
ax.set_ylabel('energy bias (%)')
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, ncol=6, loc='upper center', bbox_to_anchor=(0.66, 0.998), fontsize=10.5, columnspacing=1.0, handlelength=1.2)
ax.set_ylim(-40, 60)
panel(ax, 'd', 'Energy bias at the unseen farm', x=-0.015, y=1.1)
fig.savefig(os.path.join(OUT, 'fig3_transfer.pdf'))
fig.savefig(os.path.join(OUT, 'fig3_transfer.png'), dpi=110)
print(tm.loc[DIRS, SHOW].round(4))
print(d[d.method == 'PSPC'].groupby('task')['bias'].mean().round(2))
