import os
"""Figure 10: documented aerodynamic upgrade of Hill of Towie T13 (from upgrade_analysis.py outputs)."""
import sys, os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from figstyle import setup, panel, COL, lab, INK

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'analysis', 'out')
MODE = sys.argv[2] if len(sys.argv) > 2 else 'recalcov'
mon = pd.read_csv(os.path.join(OUT, 'upgrade_monthly.csv'))
runs = pd.read_csv(os.path.join(OUT, 'upgrade_runs.csv'))
PRE_END, POST_START = '2021-07', '2021-10'
setup()
fig = plt.figure(figsize=(10.0, 4.8))
gs = fig.add_gridspec(1, 3, left=0.085, right=0.975, top=0.86, bottom=0.33, wspace=0.62, width_ratios=[1.1, 1.1, 1])


def monthly_panel(ax, inp, letter, title):
    d = mon[(mon['method'] == 'PSPC') & (mon['regime'] == 'transfer') & (mon['mode'] == MODE) & (mon['inp'] == inp) &
            (mon['part'] == 'all')]
    # ratio of each turbine and month, normalised by the turbine's mean ratio before the upgrade, averaged over runs
    pre = d[d['ym'] < PRE_END].groupby(['source', 'seed', 'tb'])['ratio'].mean().rename('pre')
    d = d.join(pre, on=['source', 'seed', 'tb'])
    d['rel'] = 100 * (d['ratio'] / d['pre'] - 1)
    g = d.groupby(['tb', 'ym'])['rel'].mean().unstack('tb')
    # months without records around the upgrade stay empty, so that the lines break there
    full = pd.period_range(g.index.min(), g.index.max(), freq='M').strftime('%Y-%m')
    g = g.reindex(full)
    months = list(g.index)
    x = np.arange(len(months))
    ctrl = g.drop(columns='T13')
    ax.fill_between(x, ctrl.quantile(0.1, axis=1), ctrl.quantile(0.9, axis=1), color='#cbd5e1', alpha=0.7, lw=0,
                    label='other turbines, 10% to 90%')
    ax.plot(x, ctrl.median(axis=1), color='#475569', lw=1.2, label='other turbines, median')
    ax.plot(x, g['T13'], color=COL['PSPC'], lw=1.8, marker='o', ms=3, label='T13')
    up = months.index('2021-09') if '2021-09' in months else None
    if up is not None:
        ax.axvline(up, color=INK, ls='--', lw=0.8)
        ax.text(up + 0.2, 0.97, 'upgrade', transform=ax.get_xaxis_transform(), fontsize=10.5, va='top', color=INK)
    ax.axhline(0, color='#9ca3af', lw=0.7)
    ticks = [i for i, m in enumerate(months) if m.endswith(('-04', '-10'))]
    ax.set_xticks(ticks)
    ax.set_xticklabels([pd.Timestamp(months[i]).strftime('%b\n%Y' if months[i].endswith('-10') else '%b') for i in ticks], fontsize=10.5)
    if letter == 'a':
        ax.set_ylabel('change of energy ratio (%)')
    panel(ax, letter, title, x=-0.03, y=1.10)
    return ax


ax1 = fig.add_subplot(gs[0, 0])
monthly_panel(ax1, 'nbr', 'a', 'Neighbor wind')
ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
monthly_panel(ax2, 'own', 'b', 'Own anemometer')
h1, l1 = ax1.get_legend_handles_labels()

ax = fig.add_subplot(gs[0, 2])
sub = runs[(runs['part'] == 'all')]
rows = []
for (reg, mode, inp, m), t in sub.groupby(['regime', 'mode', 'inp', 'method']):
    if (reg == 'transfer' and mode == MODE) or reg == 'local':
        rows.append((m, reg, inp, 100 * t['est'].mean(), 100 * t['est'].min(), 100 * t['est'].max()))
est = pd.DataFrame(rows, columns=['method', 'regime', 'inp', 'mean', 'lo', 'hi'])
order = [m for m in ['PSPC', 'Cp-Bins', 'Cp-Spline', 'Cp-GBDT', 'SD-Spec', 'TabPFN-v2', 'XGB+phys', 'LGBM+phys', 'IEC-Bin',
                     'Logistic5'] if m in set(est['method'])]
yy = np.arange(len(order))
ax.axvspan(3.3, 5.3, color='#fde68a', alpha=0.6, lw=0, label='operator, 90% CI')
ax.axvline(4.3, color='#b45309', lw=1.0)
for inp, mk, off in [('nbr', 'o', -0.15), ('own', 's', 0.15)]:
    e = est[(est['regime'] == 'transfer') & (est['inp'] == inp)].set_index('method').reindex(order)
    ax.errorbar(e['mean'], yy + off, xerr=[e['mean'] - e['lo'], e['hi'] - e['mean']], fmt=mk, ms=4,
                color=[COL.get(m, '#64748b') for m in order][0] if False else INK, ecolor='#9ca3af', lw=0.8,
                mfc='white' if inp == 'own' else INK, label='neighbor wind' if inp == 'nbr' else 'own anemometer')
ax.axvline(0, color='#9ca3af', lw=0.7)
ax.set_yticks(yy)
ax.set_yticklabels([lab(m) for m in order], fontsize=10.5)
ax.invert_yaxis()
ax.set_xlabel('change of T13 (%)')
h2, l2 = ax.get_legend_handles_labels()
fig.legend(h1 + h2, l1 + l2, loc='lower center', bbox_to_anchor=(0.5, 0.0), fontsize=10.5, ncol=3, handlelength=1.4,
           columnspacing=1.6)
panel(ax, 'c', 'Estimate by model', x=-0.03, y=1.10)
fig.savefig(os.path.join(OUT, 'fig10_upgrade.pdf'))
fig.savefig(os.path.join(OUT, 'fig10_upgrade.png'), dpi=110)
print('saved')
