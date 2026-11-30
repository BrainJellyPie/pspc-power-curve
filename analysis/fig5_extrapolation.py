"""Figure 5: wind-range extrapolation and error per wind speed bin."""
import os, json, glob, sys, os
import numpy as np
import matplotlib.pyplot as plt
from figstyle import setup, panel, COL, lab, INK

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'analysis', 'out')
SHOW = ['PSPC', 'LSTM-hist', 'TabPFN-v2', 'GPR', 'XGB+phys', 'Logistic5', 'IEC-Bin']
COL5 = dict(COL)
EDGES = np.arange(0.0, 25.0001, 0.5)
CEN = 0.5 * (EDGES[1:] + EDGES[:-1])
EXT = ['K-P5', 'P-P5', 'A-P5']
IDT = ['K-P1', 'P-P1', 'A-P1', 'K-P3', 'P-P3', 'A-P3']

recs = []
for fn in sorted(glob.glob(os.path.join(RES, 'main_s[0-9].jsonl'))):
    for line in open(fn):
        r = json.loads(line)
        if r.get('status') == 'ok' and r['method'] in SHOW and r['task'] in EXT + IDT:
            recs.append(r)


def pooled(tasks, method, key, min_cnt=20):
    rr = [r for r in recs if r['task'] in tasks and r['method'] == method]
    s = np.sum([r['bins'][key] for r in rr], axis=0)
    c = np.sum([r['bins']['cnt'] for r in rr], axis=0).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        v = np.where(c >= min_cnt, s / c, np.nan)
    return np.sqrt(v) if key == 'sse' else v


setup()
fig = plt.figure(figsize=(10.0, 4.6))
gs = fig.add_gridspec(1, 3, left=0.075, right=0.97, top=0.72, bottom=0.14, wspace=0.4)
order = SHOW[::-1]

# (a) binned curves at Penmanshiel with training wind speeds below 9 m/s
ax = fig.add_subplot(gs[0, 0])
ax.axvspan(9, 19, color='#fde68a', alpha=0.45, lw=0)
ax.text(18.6, 0.06, 'not in training', ha='right', va='bottom', fontsize=10.5, color='#92400e')
for m in order:
    if m == 'PSPC':
        ax.fill_between(CEN, pooled(['P-P5'], m, 'lo'), pooled(['P-P5'], m, 'hi'), color=COL[m], alpha=0.35, lw=0)
    ax.plot(CEN, pooled(['P-P5'], m, 'mu'), color=COL5[m], lw=2.4 if m == 'PSPC' else 1.5)
ax.plot(CEN, pooled(['P-P5'], 'PSPC', 'y'), 'o', ms=4.5, mfc='white', mec=INK, mew=1.1)
ax.set_xlim(0, 19); ax.set_ylim(-0.03, 1.08)
ax.set_xlabel('$v_n$ (m/s)'); ax.set_ylabel('$P/P_r$')
panel(ax, 'a', 'Penmanshiel, below 9 m/s', x=-0.03, y=1.1)

# (b), (c) RMSE per bin
for k, (tasks, title, shade) in enumerate([(EXT, 'Extrapolation error', True),
                                           (IDT, 'In-distribution error', False)]):
    ax = fig.add_subplot(gs[0, k + 1])
    if shade:
        ax.axvspan(9, 19, color='#fde68a', alpha=0.45, lw=0)
    for m in order:
        ax.plot(CEN, pooled(tasks, m, 'sse'), color=COL5[m], lw=2.4 if m == 'PSPC' else 1.5)
    ax.set_yscale('log'); ax.set_xlim(0, 19)
    ax.set_xlabel('$v_n$ bin (m/s)'); ax.set_ylabel('RMSE in bin (p.u.)')
    panel(ax, 'bc'[k], title, x=-0.03, y=1.1)
h = [plt.Line2D([], [], color=COL5[m], lw=2.4 if m == 'PSPC' else 1.5) for m in SHOW]
l = [lab(m) for m in SHOW]
h.append(plt.Line2D([], [], ls='', marker='o', ms=4.5, mfc='white', mec=INK, mew=1.1)); l.append('measured')
h.append(plt.Rectangle((0, 0), 1, 1, fc=COL['PSPC'], alpha=0.35)); l.append('PSPC, 90% band')
fig.legend(h, l, ncol=5, loc='upper center', bbox_to_anchor=(0.5, 0.995), fontsize=10.5, columnspacing=1.2, handlelength=1.4)
fig.savefig(os.path.join(OUT, 'fig5_extrapolation.pdf'))
fig.savefig(os.path.join(OUT, 'fig5_extrapolation.png'), dpi=110)
print('saved')
