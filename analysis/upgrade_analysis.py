"""Analysis of the documented upgrade of Hill of Towie T13 (results of src/upgrade_study.py).

For each model run and variant, the energy ratio of turbine k in a period is R_k = sum(y) / sum(mu). The change of
turbine k is u_k = R_k(post) / R_k(pre) - 1. The upgrade estimate of T13 is (1 + u_T13) / (1 + median_k u_k) - 1 over
the 20 unchanged turbines, and the rank of u_T13 among all 21 turbines gives a placebo test.
"""
import os, json, glob, sys, os
import numpy as np, pandas as pd

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'analysis', 'out')
os.makedirs(OUT, exist_ok=True)
UP = 'T13'
PRE_M = [f'2020-{m:02d}' for m in (10, 11, 12)] + [f'2021-{m:02d}' for m in range(1, 7)]
POST_M = [f'2021-{m:02d}' for m in (10, 11, 12)] + [f'2022-{m:02d}' for m in range(1, 7)]

rows, monthly = [], []
for fn in sorted(glob.glob(RES + '/upgrade_s*.jsonl')):
    for line in open(fn):
        r = json.loads(line)
        if r.get('status') != 'ok':
            continue
        for var, acc in r['acc'].items():
            if var.count('|') != 1:
                continue
            inp, mode = var.split('|')
            for part, (i_n, i_y, i_mu) in (('all', (0, 1, 2)), ('pl', (3, 4, 5))):
                R = {}
                for tb, mm in acc.items():
                    pre = np.array([mm[m] for m in PRE_M if m in mm], dtype=float)
                    post = np.array([mm[m] for m in POST_M if m in mm], dtype=float)
                    if len(pre) == 0 or len(post) == 0:
                        continue
                    R[tb] = (pre[:, i_y].sum() / pre[:, i_mu].sum(), post[:, i_y].sum() / post[:, i_mu].sum())
                    for m, v in mm.items():
                        monthly.append(dict(regime=r['regime'], source=r['source'], seed=r['seed'], method=r['method'],
                                            inp=inp, mode=mode, part=part, tb=tb, ym=m, ratio=v[i_y] / v[i_mu] if v[i_mu] > 0 else np.nan))
                u = {tb: b / a - 1 for tb, (a, b) in R.items()}
                ctrl = np.array([v for tb, v in u.items() if tb != UP])
                est = (1 + u[UP]) / (1 + np.median(ctrl)) - 1
                # controls with fewer than a quarter of their earlier records after the upgrade are left out here
                n_pre = {tb: sum(mm[m][0] for m in PRE_M if m in mm) for tb, mm in acc.items()}
                n_post = {tb: sum(mm[m][0] for m in POST_M if m in mm) for tb, mm in acc.items()}
                ctrl_x = np.array([v for tb, v in u.items() if tb != UP and n_post[tb] >= 0.25 * n_pre[tb]])
                est_x = (1 + u[UP]) / (1 + np.median(ctrl_x)) - 1
                rank = 1 + int((ctrl > u[UP]).sum())
                pre_dev = np.array([a - 1 for a, _ in R.values()])
                rows.append(dict(regime=r['regime'], source=r['source'], seed=r['seed'], method=r['method'], inp=inp, mode=mode,
                                 part=part, est=est, est_x=est_x, n_ctrl_x=len(ctrl_x), rank=rank, n_tb=len(u), ctrl_iqr=np.subtract(*np.percentile(ctrl, [75, 25])),
                                 ctrl_sd=ctrl.std(ddof=1), z=(u[UP] - np.median(ctrl)) / ctrl.std(ddof=1),
                                 pre_absdev=np.mean(np.abs(pre_dev))))
df = pd.DataFrame(rows)
df.to_csv(OUT + '/upgrade_runs.csv', index=False)
pd.DataFrame(monthly).to_csv(OUT + '/upgrade_monthly.csv', index=False)
lines = []
P = lambda *a: lines.append(' '.join(str(x) for x in a))
P('runs', len(df) // 4 if len(df) else 0)
for part in ['all', 'pl']:
    for inp in ['own', 'nbr']:
        P(f'\n=== T13 upgrade estimate, records: {part}, wind input: {inp} ===')
        P('  mean est% [min,max] over sources x seeds | share rank 1 | mean z | ctrl sd% | mean |pre dev|%')
        sub = df[(df['part'] == part) & (df['inp'] == inp)]
        g = sub.groupby(['regime', 'mode', 'method'])
        for (reg, mode, m), t in g:
            P(f'  {reg:8s} {mode:7s} {m:10s} {100*t.est.mean():+5.2f} [{100*t.est.min():+5.2f},{100*t.est.max():+5.2f}]'
              f' | {np.mean(t["rank"] == 1):.2f} | {t.z.mean():5.2f} | {100*t.ctrl_sd.mean():4.2f} | {100*t.pre_absdev.mean():5.2f}  n={len(t)}')
open(OUT + '/upgrade_analysis.txt', 'w').write('\n'.join(lines))
print('\n'.join(lines))
