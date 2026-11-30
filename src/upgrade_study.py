"""Documented performance change at Hill of Towie: the aerodynamic upgrade of turbine T13 (installed 23 to 29
September 2021), while the other 20 turbines kept the original configuration until July 2022.

For every model the observed and expected energy is accumulated per turbine and month, over all valid records and
over the partial-load records. The analysis (analysis/upgrade_analysis.py) compares the change of T13 between the
pre-upgrade period (October 2020 to June 2021) and the post-upgrade period (October 2021 to June 2022) with the
changes of the 20 unchanged turbines.

Regimes
  transfer : source model of the benchmark (Kelmarsh, Penmanshiel or Altahullion), recalibrated on the first d days
             of October 2020 (all turbines), d in {1, 7}
  local    : model trained on 4,000 records of the pre-upgrade period of the farm itself (all turbines)
Inputs
  own      : the turbine's nacelle anemometer
  nbr      : mean wind speed of the three nearest other turbines, scaled to the turbine over the pre-upgrade period

  python3 src/upgrade_study.py --out results/upgrade.jsonl [--shard 0/2]
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ['TABPFN_DISABLE_TELEMETRY'] = '1'
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import copy
import time
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)
import common as C
from common import make_task, load_farm, PL_LO, PL_HI, N_TRAIN, CAL_FRAC, RECAL_CAP, RHO0
import run_all_pspc_experiments as R

UPGRADED = 'T13'
PRE = (pd.Timestamp('2020-10-01'), pd.Timestamp('2021-07-01'))
POST = (pd.Timestamp('2021-10-01'), pd.Timestamp('2022-07-01'))
SEEDS = list(range(20, 25))
SOURCES = ['K', 'P', 'A']
DAYS = [1, 7]
# TabPFN-v2 is left out: its inference on about 1.8 million records per model is too slow on CPU
METHODS = ['PSPC', 'Cp-Bins', 'Cp-Spline', 'Cp-GBDT', 'SD-Spec', 'XGB+phys', 'LGBM+phys', 'IEC-Bin', 'Logistic5']
LOCAL_METHODS = ['PSPC', 'Cp-Spline', 'XGB+phys', 'LGBM+phys', 'IEC-Bin']
N_NBR = 3


def _haversine(lat1, lon1, lat2, lon2):
    p = np.pi / 180.0
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


KEEP = ['time', 'turbine', 'farm', 'y', 'ws', 'ws_n', 'ws_std', 'ti', 'temp', 'rho', 'pressure', 'wdir', 'sin_dir', 'cos_dir',
        'yaw_err', 'area', 'rated_kw', 'rotor_d', 'hub_h', 'xpow', 'sig_v', 'month', 'week', 'day', 'half'] + \
       [f'ws_lag{i}' for i in range(1, 6)]
CHUNK = 100000


def load_target():
    d = load_farm('U')
    C._CACHE.pop('U', None)
    d = d[((d['time'] >= PRE[0]) & (d['time'] < PRE[1])) | ((d['time'] >= POST[0]) & (d['time'] < POST[1]))]
    d = d[[c for c in KEEP if c in d.columns]].copy()
    d['period'] = pd.Categorical(np.where(d['time'] < PRE[1], 'pre', 'post'))
    d['ym'] = pd.Categorical(d['time'].dt.strftime('%Y-%m'))
    d['turbine'] = d['turbine'].astype(str)
    d['farm'] = d['farm'].astype(str)
    return d.reset_index(drop=True)


def _chunked(fn, d):
    return np.concatenate([fn(d.iloc[i:i + CHUNK]) for i in range(0, len(d), CHUNK)])


def neighbour_inputs(d):
    """Copy of d whose wind-speed inputs come from the three nearest other turbines (same time stamp),
    scaled per turbine so that their pre-upgrade mean in 4 to 12 m/s matches the turbine's own anemometer."""
    meta = pd.read_csv(os.path.join(C.ROOT, 'data', 'hilloftowie', 'Hill_of_Towie_turbine_metadata.csv'),
                       encoding='utf-8-sig').set_index('Turbine Name')
    tbs = sorted(d['turbine'].unique())
    ws = d.pivot_table(index='time', columns='turbine', values='ws_n', aggfunc='first')
    out = d.copy()
    for tb in tbs:
        others = [o for o in tbs if o != tb]
        dist = np.array([_haversine(meta.loc[tb, 'Latitude'], meta.loc[tb, 'Longitude'],
                                    meta.loc[o, 'Latitude'], meta.loc[o, 'Longitude']) for o in others])
        nb = [others[i] for i in np.argsort(dist)[:N_NBR]]
        ref = ws[nb].mean(axis=1, skipna=False)
        own = ws[tb]
        pre = (ws.index < PRE[1]) & own.between(4, 12) & ref.notna()
        k = float(own[pre].mean() / ref[pre].mean())
        sel = (out['turbine'] == tb).values
        r = ref.reindex(out.loc[sel, 'time']).values * k
        scale = r / np.maximum(out.loc[sel, 'ws_n'].values, 1e-6)
        out.loc[sel, 'ws_n'] = r
        out.loc[sel, 'ws'] = out.loc[sel, 'ws'].values * scale
        for lag in range(1, 6):
            c = f'ws_lag{lag}'
            if c in out:
                out.loc[sel, c] = out.loc[sel, c].values * scale
    out = out[np.isfinite(out['ws_n'].values)].copy()
    out['xpow'] = 0.5 * out['rho'] * out['area'] * out['ws'] ** 3 / (out['rated_kw'] * 1000.0)
    out['sig_v'] = out['ti'] * out['ws_n']
    return out


def _predict(model, m, df, coef=None):
    mu = _chunked((lambda x: model.predict(x)[0]) if m.startswith('PSPC') else (lambda x: model(x)[0]), df)
    if coef is not None:
        mu = coef[0] + coef[1] * mu
    return np.clip(mu, C.CLIP_LO, C.CLIP_HI)


def accumulate(df, mu):
    """Observed and expected energy per turbine and month, all records and partial-load records."""
    pl = ((df['ws_n'] >= PL_LO) & (df['ws_n'] <= PL_HI)).values
    t = pd.DataFrame({'tb': df['turbine'].values, 'ym': df['ym'].values, 'y': df['y'].values, 'mu': mu, 'pl': pl})
    out = {}
    for (tb, ym), g in t.groupby(['tb', 'ym']):
        gp = g[g['pl']]
        out.setdefault(tb, {})[ym] = [int(len(g)), round(float(g['y'].sum()), 4), round(float(g['mu'].sum()), 4),
                                      int(len(gp)), round(float(gp['y'].sum()), 4), round(float(gp['mu'].sum()), 4)]
    return out


def coverage_days(d, n_min=30):
    """Shortest commissioning period (steps of 6 h) with n_min records in each of 4-6, 6-8 and 8-10 m/s."""
    for h6 in range(1, 121):
        a = d[(d['time'] >= PRE[0]) & (d['time'] < PRE[0] + pd.Timedelta(hours=6 * h6))]
        if (np.histogram(a['ws_n'].values, bins=[4, 6, 8, 10])[0] >= n_min).all():
            return h6 / 4.0
    return 30.0


def recal_split(d, days, seed):
    a = d[(d['time'] >= PRE[0]) & (d['time'] < PRE[0] + pd.Timedelta(hours=24 * days))]
    rng = np.random.default_rng(9000 + 31 * seed + int(4 * days))
    if len(a) > N_TRAIN:
        a = a.iloc[np.sort(rng.choice(len(a), size=N_TRAIN, replace=False))]
    perm = rng.permutation(len(a))
    h = len(a) // 2
    return a.iloc[np.sort(perm[:h][:RECAL_CAP])], a.iloc[np.sort(perm[h:][:RECAL_CAP])]


def local_split(d, seed):
    pool = d[d['period'] == 'pre']
    rng = np.random.default_rng(1000 + seed)
    idx = np.sort(rng.choice(len(pool), size=N_TRAIN, replace=False))
    tr = pool.iloc[idx]
    perm = rng.permutation(len(tr))
    n_cal = int(round(CAL_FRAC * len(tr)))
    return tr.iloc[np.sort(perm[n_cal:])].copy(), tr.iloc[np.sort(perm[:n_cal])].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', default=None)
    ap.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    ap.add_argument('--methods', nargs='+', default=None)
    ap.add_argument('--sources', nargs='*', default=SOURCES)
    ap.add_argument('--no_local', action='store_true')
    a = ap.parse_args()
    done = R._done(a.out)
    d_own = load_target()
    d_nbr = neighbour_inputs(d_own)
    d_own = d_own.loc[d_nbr.index]          # identical records for both inputs
    inputs = {'own': d_own, 'nbr': d_nbr}
    print('records', {k: len(v) for k, v in inputs.items()}, flush=True)
    jobs = [('transfer', s, seed) for s in a.sources for seed in a.seeds] + \
        ([] if a.no_local else [('local', 'U', seed) for seed in a.seeds])
    jobs = R._shard(jobs, a.shard)
    for regime, src, seed in jobs:
        if regime == 'transfer':
            fit, cal, _ = make_task(f'{src}>S-P4', seed)   # source split depends only on source and seed
            methods = a.methods or METHODS
        else:
            fit, cal = local_split(d_own, seed)
            methods = [m for m in (a.methods or LOCAL_METHODS) if m in LOCAL_METHODS]
        probe = d_own.iloc[:200]
        for m in methods:
            key = f'upgrade|{regime}|{src}|{seed}|{m}'
            if key in done:
                continue
            t0 = time.time()
            try:
                _, _, _, _, _, model = R.fit_predict(m, fit, cal, probe, seed, want_levels=False)
                res = {}
                for inp, d in inputs.items():
                    base = _chunked((lambda x: model.predict(x)[0]) if m.startswith('PSPC') else (lambda x: model(x)[0]), d)
                    if regime == 'local':
                        res[f'{inp}|local'] = accumulate(d, np.clip(base, C.CLIP_LO, C.CLIP_HI))
                        continue
                    res[f'{inp}|zero'] = accumulate(d, np.clip(base, C.CLIP_LO, C.CLIP_HI))
                    for lab, days in [(f'recal{x}', x) for x in DAYS] + [('recalcov', coverage_days(d))]:
                        r_fit, r_cal = recal_split(d, days, seed)
                        if m.startswith('PSPC'):
                            mdl = copy.deepcopy(model).adapt(r_fit, r_cal)
                            mu = _predict(mdl, m, d)
                        elif hasattr(model, 'gamma_fn'):
                            _, _, _, info = R._recal_baseline(model, m, r_fit, r_cal, r_cal.iloc[:5], None)
                            mu = np.clip(_chunked(lambda x: model.gamma_fn(x, info['gamma']), d), C.CLIP_LO, C.CLIP_HI)
                        else:
                            mu_f = model(r_fit)[0]
                            A = np.column_stack([np.ones_like(mu_f), mu_f])
                            coef, *_ = np.linalg.lstsq(A, r_fit['y'].values, rcond=None)
                            mu = np.clip(coef[0] + coef[1] * base, C.CLIP_LO, C.CLIP_HI)
                        res[f'{inp}|{lab}'] = accumulate(d, mu)
                        res[f'{inp}|{lab}|days'] = days
                st = 'ok'
            except Exception as e:
                res, st = {}, f'fail: {type(e).__name__}: {e}'
            R._write(a.out, dict(key=key, study='upgrade', regime=regime, source=src, seed=seed, method=m, status=st,
                                 time_s=time.time() - t0, acc=res))
            print(f'UPG {regime:8s} {src} s{seed} {m:10s} {time.time() - t0:.1f}s {st if st != "ok" else ""}', flush=True)


if __name__ == '__main__':
    main()
