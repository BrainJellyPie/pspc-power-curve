"""Analysis of the additional studies: recalibration at a new farm (benchmark and new target farms), injected losses and
window length (det), detection delay and false alarms (delay), recalibration on faulty commissioning data (fsfault),
and recalibration timing (fstime)."""
import os, json, glob, sys, os
import numpy as np, pandas as pd

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'analysis', 'out')
os.makedirs(OUT, exist_ok=True)
NEW = {'K>S-P4', 'P>S-P4', 'A>S-P4', 'K>H-P4', 'P>H-P4', 'A>H-P4'}
lines = []
P = lambda *a: lines.append(' '.join(str(x) for x in a))


def load(pat):
    out = []
    for fn in sorted(glob.glob(RES + '/' + pat)):
        for line in open(fn):
            r = json.loads(line)
            if r.get('status') == 'ok':
                out.append(r)
    return out


def auc(s0, s1):
    s0, s1 = np.asarray(s0, float), np.asarray(s1, float)
    s0, s1 = s0[np.isfinite(s0)], s1[np.isfinite(s1)]
    if len(s0) < 2 or len(s1) < 2:
        return np.nan
    allv = np.concatenate([s0, s1])
    rk = pd.Series(allv).rank().values
    return (rk[len(s0):].sum() - len(s1) * (len(s1) + 1) / 2) / (len(s0) * len(s1))


# ------------------------------------------------------------------ few-shot
fs = load('fewshot_s[0-9].jsonl') + load('fewshot_sd.jsonl')
fs_refg = load('fewshot_refg.jsonl')
if fs_refg:
    cpr = {'Cp-Bins', 'Cp-Spline', 'Cp-GBDT'}
    fs = [r for r in fs if not (r['method'] in cpr and r['regime'] == 'recal')] + \
         [r for r in fs_refg if r['method'] in cpr and r['regime'] == 'recal']
if fs:
    f = pd.DataFrame([{k: r.get(k) for k in ['task', 'seed', 'days', 'regime', 'method', 'nrmse', 'picp90', 'is90', 'aep_bias_pct', 'n_target']}
                      for r in fs])
    f['set'] = np.where(f['task'].isin(NEW), 'new', 'orig')
    f['absbias'] = f['aep_bias_pct'].abs()
    f.to_csv(OUT + '/fewshot_records.csv', index=False)
    for met in ['nrmse', 'picp90', 'is90', 'absbias']:
        P(f'\n=== Few-shot: {met}, mean over tasks and seeds (zero = source model; recal = recalibrated; target = retrained on target days) ===')
        for st in ['orig', 'new']:
            sub = f[f['set'] == st]
            if sub.empty:
                continue
            tm = sub.groupby(['regime', 'days', 'method', 'task'])[met].mean().groupby(['regime', 'days', 'method']).mean().unstack('method')
            P(f'-- {st} target farms ({sub.task.nunique()} transfers)')
            P(tm.round(4).to_string())
    # per-transfer recal d=1 PSPC vs best other
    P('\n=== Few-shot d=1 recalibrated nRMSE per transfer: PSPC vs best other method ===')
    sub = f[(f['days'] == 1) & (f['regime'] == 'recal')]
    tm = sub.groupby(['task', 'method'])['nrmse'].mean().unstack()
    for t in tm.index:
        oth = tm.loc[t].drop('PSPC')
        P(f'  {t:8s} PSPC {tm.loc[t, "PSPC"]:.4f}  best other {oth.idxmin():10s} {oth.min():.4f}  ({100*(tm.loc[t, "PSPC"]/oth.min()-1):+.1f}%)')

# ------------------------------------------------------------------ det
det = load('det_s*.jsonl')
if det:
    P('\n=== Injected losses and window length: mean AUC over task-seed runs (pooled recall at FPR 5%) ===')
    rows = []
    pooled = {}
    for r in det:
        grp = 'ID' if r['task'][1] != '>' else 'Transfer'
        for L, w in r['windows'].items():
            for pre in ([''] if grp == 'ID' else ['', 'recal_']):
                mode = grp if grp == 'ID' else ('Transfer zero' if pre == '' else 'Transfer recal 1 d')
                s0 = np.array(w[pre + 's0'], float)
                for fl in ['uniform', 'yaw', 'erosion', 'drift']:
                    s1 = np.array([np.nan if x is None else x for x in w[pre + fl]], float)
                    rows.append(dict(mode=mode, L=float(L), fault=fl, method=r['method'], task=r['task'], seed=r['seed'],
                                     auc=w[pre + f'auc_{fl}']))
                    p = pooled.setdefault((mode, float(L), fl, r['method'], r['task']), [[], []])
                    p[0].extend(s0[np.isfinite(s0)]); p[1].extend(s1[np.isfinite(s1)])
    d = pd.DataFrame(rows)
    d.to_csv(OUT + '/det_runs.csv', index=False)
    # recall at a fixed false-alarm rate: threshold per task from the loss-free windows of all seeds, then averaged
    recall_rows = []
    for (mode, L, fl, m, task), v in pooled.items():
        s0, s1 = np.array(v[0]), np.array(v[1])
        recall_rows.append(dict(mode=mode, L=L, fault=fl, method=m, task=task, auc_pooled=auc(s0, s1),
                                **{f'rec{int(100 * f)}': float(np.mean(s1 > np.quantile(s0, 1 - f))) for f in (0.01, 0.05, 0.10)}))
    rr = pd.DataFrame(recall_rows)
    rr.to_csv(OUT + '/det_recall_task.csv', index=False)
    rr = rr.groupby(['mode', 'L', 'fault', 'method'])[['auc_pooled', 'rec1', 'rec5', 'rec10']].mean().reset_index()
    rr.to_csv(OUT + '/det_recall.csv', index=False)
    rec = {(r['mode'], r['L'], r['fault'], r['method']): r['rec5'] for _, r in rr.iterrows()}
    for mode in ['ID', 'Transfer zero', 'Transfer recal 1 d']:
        for fl in ['uniform', 'yaw', 'erosion', 'drift']:
            sub = d[(d['mode'] == mode) & (d['fault'] == fl)]
            if sub.empty:
                continue
            tm = sub.groupby(['L', 'method'])['auc'].mean().unstack('L')
            tm = tm.sort_values(tm.columns[-1], ascending=False)
            P(f'-- {mode}, fault {fl}: AUC by window length (days); recall at FPR 5% for 1 and 7 days')
            for m, row in tm.iterrows():
                P(f'   {m:10s} ' + ' '.join(f'{L:g}d={row[L]:.3f}' for L in tm.columns) +
                  f'   rec5%: 1d={rec.get((mode, 1.0, fl, m), np.nan):.3f} 7d={rec.get((mode, 7.0, fl, m), np.nan):.3f}')

# ------------------------------------------------------------------ delay
dl = load('delay_s*.jsonl')
FLT = ['uniform', 'yaw', 'erosion', 'drift']


def _arr(x):
    return np.array([np.nan if v is None else v for v in x], float)


def _events(x, thr):
    e = (np.nan_to_num(x, nan=-np.inf) > thr).astype(int)
    return int(e[0] + ((e[1:] == 1) & (e[:-1] == 0)).sum()) if len(e) else 0


def _first_hit(s, s_clean, thr):
    """First monitoring day on which the series with the loss exceeds the threshold while the fault-free series
    of the same turbine does not."""
    hit = np.where((s > thr) & ~(s_clean > thr))[0]
    return int(hit[0]) if len(hit) else None


if dl:
    P('\n=== Detection delay and false alarms (30-day reference, 60-day monitoring, 3-day rolling daily score) ===')
    REF, MON = 30, 60
    rows, acc = [], {}
    for r in dl:
        grp = 'ID (P3)' if r['task'][1] != '>' else 'Transfer'
        thr = r['thr_base']
        a = acc.setdefault((grp, r['method']), {'clean': [], **{fl: [] for fl in FLT}})
        row = dict(group=grp, task=r['task'], seed=r['seed'], method=r['method'],
                   fa=r['false_alarms_per_turbine_month'], fa_base=r['false_alarms_per_turbine_month_base'])
        ev, anyh, det = [], [], {fl: [] for fl in FLT}
        for tb, sc in r['series_clean'].items():
            sc = _arr(sc)
            base = np.nanmedian(sc[:REF]) if np.isfinite(sc[:REF]).sum() >= 3 else np.nan
            c = sc[REF:] - base
            a['clean'].append(c)
            ev.append(_events(c, thr)); anyh.append(bool(np.nansum(c > thr) > 0))
            for fl in FLT:
                s = _arr(r[f'series_{fl}'][tb])[REF:] - base
                a[fl].append((s, c))
                det[fl].append(_first_hit(s, c, thr))
        row['fa_events'] = float(np.sum(ev)) / (len(ev) * MON / 30.0)
        row['healthy_alarmed'] = float(np.mean(anyh))
        for fl in FLT:
            hits = [x for x in det[fl] if x is not None]
            row[f'base_det_{fl}'] = len(hits) / len(det[fl])
            row[f'base_med_{fl}'] = float(np.median(hits)) if hits else np.nan
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(OUT + '/delay_runs.csv', index=False)
    for grp in ['ID (P3)', 'Transfer']:
        sub = d[d['group'] == grp]
        g = sub.groupby('method').mean(numeric_only=True)
        P(f'-- {grp}, per-turbine baseline: alarm days and alarm events per turbine-month, share of healthy turbines with an '
          'alarm within 60 days; share detected within 60 days / median delay (days), counting only days on which the '
          'fault-free series stays below the threshold')
        for m, row in g.sort_values('base_det_uniform', ascending=False).iterrows():
            P(f'   {m:10s} FAdays={row["fa_base"]:.2f} FAevents={row["fa_events"]:.2f} healthy={row["healthy_alarmed"]:.2f} ' +
              ' '.join(f'{fl}={row[f"base_det_{fl}"]:.2f}/{row[f"base_med_{fl}"]:.1f}' for fl in FLT))
    # matched turbine-level false-positive rate: threshold per method and group so that 10% of the healthy turbines
    # raise at least one alarm within the 60 days
    P('-- matched false-positive rate (10% of healthy turbines alarmed within 60 days, baselined): share detected within '
      '60 days / median delay (days)')
    matched_rows = []
    for grp in ['ID (P3)', 'Transfer']:
        res = []
        for (g, m), a in acc.items():
            if g != grp:
                continue
            mx = np.array([np.nanmax(c) if np.isfinite(c).any() else -np.inf for c in a['clean']])
            thr = float(np.quantile(mx, 0.9))
            out = {}
            for fl in FLT:
                dd = [_first_hit(s, c, thr) for s, c in a[fl]]
                hits = [x for x in dd if x is not None]
                out[fl] = (len(hits) / len(dd), float(np.median(hits)) if hits else np.nan)
            res.append((m, out))
        res.sort(key=lambda x: -x[1]['uniform'][0])
        matched_rows.extend(dict(group=grp, method=m, fault=fl, detected=v[0], median_delay=v[1]) for m, out in res
                            for fl, v in out.items())
        P(f'   {grp}')
        for m, out in res:
            P(f'   {m:10s} ' + ' '.join(f'{fl}={out[fl][0]:.2f}/{out[fl][1]:.1f}' for fl in FLT))
    pd.DataFrame(matched_rows).to_csv(OUT + '/delay_matched.csv', index=False)

# ------------------------------------------------------------------ fsfault
ff = load('fsfault_s*.jsonl')
if ff:
    P('\n=== Recalibration on commissioning data that already contain a fault (1 day) ===')
    rows = []
    for r in ff:
        c = r['cases']
        for fl in ['uniform', 'erosion']:
            n, o, a = c[f'{fl}|none'], c[f'{fl}|one'], c[f'{fl}|all']
            rows.append(dict(task=r['task'], seed=r['seed'], method=r['method'], fault=fl,
                             auc_none=n.get('auc_bad_vs_good', np.nan), auc_one=o.get('auc_bad_vs_good', np.nan),
                             vis_one=o['score_bad'] - n['score_bad'],
                             vis_all=a['score_all'] - n['score_all'],
                             vis_zero_all=a['zero_score_all'] - n['zero_score_all'],
                             gamma_none=n.get('gamma', np.nan), gamma_all=a.get('gamma', np.nan)))
    d = pd.DataFrame(rows)
    d.to_csv(OUT + '/fsfault_runs.csv', index=False)
    g = d.groupby(['fault', 'method']).mean(numeric_only=True)
    P('   fault     method      AUC(faulty vs healthy turbines) none->one | score shift: one faulty turbine | fleet-wide (recal) | fleet-wide (zero-shot) | gamma none->all')
    for (fl, m), row in g.iterrows():
        P(f'   {fl:9s} {m:10s} {row.auc_none:.3f} -> {row.auc_one:.3f} | {row.vis_one:+.4f} | {row.vis_all:+.4f} | {row.vis_zero_all:+.4f} | '
          f'{row.gamma_none:.3f} -> {row.gamma_all:.3f}')

# ------------------------------------------------------------------ fstime
ft = load('fstime_s*.jsonl')
if ft:
    P('\n=== Recalibration timing: nRMSE by recalibration days, start month, and test period (near: days 14-74; far: 60 days half a year after the start date) ===')
    rows = []
    for r in ft:
        for k, v in r['results'].items():
            if 'nrmse' not in v:
                continue
            d_, tn = k.split('|')
            rows.append(dict(task=r['task'], seed=r['seed'], month=r['start_month'], method=r['method'], days=d_, test=tn,
                             days_used=v.get('days', 0.0), nrmse=v['nrmse'], picp90=v['picp90'], is90=v.get('is90', np.nan),
                             bias=v.get('aep_bias_pct', np.nan), gamma=v.get('gamma', np.nan)))
    d = pd.DataFrame(rows)
    d.to_csv(OUT + '/fstime_runs.csv', index=False)
    for tn in ['near', 'far']:
        tm = d[d['test'] == tn].groupby(['days', 'method'])['nrmse'].mean().unstack()
        P(f'-- test {tn}: nRMSE by recalibration days')
        P(tm.round(4).to_string())
        tc = d[d['test'] == tn].groupby(['days', 'method'])['picp90'].mean().unstack()
        P(f'-- test {tn}: PICP90 by recalibration days')
        P(tc.round(3).to_string())
    P('-- one day of recalibration, near test: nRMSE by start month')
    P(d[(d['days'] == '1') & (d['test'] == 'near')].groupby(['month', 'method'])['nrmse'].mean().unstack().round(4).to_string())
    P('-- coverage rule: days needed (mean, min, max) by target farm and start month')
    c = d[(d['days'] == 'cov') & (d['method'] == 'PSPC') & (d['test'] == 'near')]
    P(c.groupby(['task', 'month'])['days_used'].mean().unstack().round(2).to_string())
    P('-- one day of recalibration: energy bias (%) by start month and test period')
    P(d[d['days'] == '1'].groupby(['test', 'month', 'method'])['bias'].mean().unstack().round(2).to_string())
    P('-- one day of recalibration, far test: nRMSE by start month')
    P(d[(d['days'] == '1') & (d['test'] == 'far')].groupby(['month', 'method'])['nrmse'].mean().unstack().round(4).to_string())
    P('-- PSPC gamma after one day, by start month and target farm')
    g = d[(d['days'] == '1') & (d['method'] == 'PSPC') & (d['test'] == 'near')]
    P(g.groupby(['task', 'month'])['gamma'].mean().unstack().round(3).to_string())

open(OUT + '/studies_analysis.txt', 'w').write('\n'.join(lines))
print('\n'.join(lines))
