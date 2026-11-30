"""Monitoring and recalibration studies: injected losses and window length (det), detection delay and false alarms (delay),
recalibration on faulty commissioning data (fsfault), recalibration timing (fstime) and the weight of the
recalibration prior (prior).

  python3 src/monitoring_studies.py det     --out results/det_s0.jsonl     [--shard 0/2]
  python3 src/monitoring_studies.py delay   --out results/delay_s0.jsonl   [--shard 0/2]
  python3 src/monitoring_studies.py fsfault --out results/fsfault_s0.jsonl [--shard 0/2]
  python3 src/monitoring_studies.py fstime  --out results/fstime_s0.jsonl  [--shard 0/2]
  python3 src/monitoring_studies.py prior   --out results/prior_s0.jsonl   [--shard 0/2]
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
import json
import time
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)
import common as C
from common import (make_task, task_pools, load_farm, make_fewshot, fewshot_split, evaluate, auc_score, conf_q,
                    PL_LO, PL_HI, ALPHA, RHO0)
import run_all_pspc_experiments as R

DET_SEEDS = list(range(20, 25))
DELAY_SEEDS = list(range(20, 23))
FS_SEEDS = list(range(20, 23))
DET_TASKS = ['K-P1', 'P-P1', 'A-P1', 'K>P-P4', 'P>K-P4', 'K>A-P4', 'P>A-P4', 'A>K-P4', 'A>P-P4']
DELAY_TASKS = ['K-P3', 'P-P3', 'A-P3', 'K>P-P4', 'P>K-P4', 'K>A-P4', 'P>A-P4', 'A>K-P4', 'A>P-P4']
FS_TASKS = ['K>P-P4', 'P>K-P4', 'K>A-P4', 'P>A-P4', 'A>K-P4', 'A>P-P4']
TIME_TASKS = ['K>P-P4', 'P>K-P4', 'A>K-P4', 'A>P-P4']
# TabPFN-v2 is left out of the two studies on long windows, which score tens of thousands of records per repetition
DET_METHODS = ['PSPC', 'Cp-Bins', 'Cp-Spline', 'Cp-GBDT', 'GPR', 'CatBoost', 'XGB+phys', 'LGBM+phys', 'IEC-Bin', 'Logistic5']
DELAY_METHODS = ['PSPC', 'Cp-Bins', 'Cp-Spline', 'Cp-GBDT', 'GPR', 'XGB+phys', 'LGBM+phys', 'IEC-Bin', 'Logistic5']
FS_METHODS = ['PSPC', 'Cp-Spline', 'TabPFN-v2', 'XGB+phys', 'LGBM+phys', 'IEC-Bin', 'Logistic5']
WIN_DAYS = [0.5, 1, 3, 7]
N_WIN_DET = 30

# ------------------------------------------------------------------ fault models
YAW_DEG = 10.0      # yaw misalignment, power factor cos^2 below rated
EROSION = 0.05      # leading-edge erosion: power loss rising linearly from 0 at 4 m/s to 5% at 9 m/s and above, below rated
DRIFT = 0.03        # anemometer over-reading by 3%
UNIFORM = 0.04      # uniform partial-load loss (main-text protocol)
FAULTS = ['uniform', 'yaw', 'erosion', 'drift']


def apply_fault(df, kind, sev=1.0):
    """Return a copy of df with the fault applied at relative severity sev in [0, 1] (scalar or per-record array).
    Power faults change y; the anemometer drift changes the measured wind-speed inputs."""
    d = df.copy()
    y = d['y'].values.copy()
    vn = d['ws_n'].values
    sev = np.broadcast_to(np.asarray(sev, dtype=float), y.shape)
    below = y < 0.95
    if kind == 'uniform':
        m = (vn >= PL_LO) & (vn <= PL_HI)
        y = np.where(m, y * (1.0 - UNIFORM * sev), y)
    elif kind == 'yaw':
        f = np.cos(np.deg2rad(YAW_DEG * sev)) ** 2
        y = np.where(below, y * f, y)
    elif kind == 'erosion':
        r = np.clip((vn - 4.0) / 5.0, 0.0, 1.0)
        y = np.where(below, y * (1.0 - EROSION * sev * r), y)
    elif kind == 'drift':
        k = 1.0 + DRIFT * sev
        for c in ['ws', 'ws_n'] + [f'ws_lag{i}' for i in range(1, 6)]:
            if c in d:
                d[c] = d[c].values * k
        if 'xpow' in d:
            d['xpow'] = d['xpow'].values * k ** 3
        if 'sig_v' in d:
            d['sig_v'] = d['ti'].values * d['ws_n'].values
    else:
        raise ValueError(kind)
    d['y'] = y
    return d


def window_scores(df, mu):
    """m_W per window: mean (mu - y) over partial-load records (>= 6 records), keyed by window id."""
    vn = df['ws_n'].values
    pl = (vn >= PL_LO) & (vn <= PL_HI)
    t = pd.DataFrame({'win': df['win'].values[pl], 'r': (mu - df['y'].values)[pl]})
    g = t.groupby('win')['r']
    cnt, mean = g.size(), g.mean()
    return mean[cnt >= 6]


def long_windows(pool, rng, L, n_win):
    """Windows of L days of one turbine. L = 0.5 uses half-day windows; L >= 1 uses consecutive day blocks.
    A window needs at least 30% of its ten-minute slots and 6 partial-load records."""
    p = pool
    if L == 0.5:
        key = p['turbine'].astype(str) + '|' + p['day'].astype(str) + '|' + p['half'].astype(str)
    else:
        d0 = p['day'].min()
        blk = ((p['day'] - d0).dt.days // int(L)).astype(int)
        key = p['turbine'].astype(str) + '|b' + blk.astype(str)
    pl = ((p['ws_n'] >= PL_LO) & (p['ws_n'] <= PL_HI)).astype(int)
    st = pd.DataFrame({'k': key.values, 'pl': pl.values}).groupby('k').agg(n=('pl', 'size'), npl=('pl', 'sum'))
    good = st[(st['n'] >= 0.3 * 144 * L) & (st['npl'] >= 6)].index.values
    good = np.sort(good)
    pick = rng.choice(good, size=min(n_win, len(good)), replace=False)
    sel = key.isin(set(pick)).values
    out = p[sel].copy()
    out['win'] = key.values[sel]
    return out


def _predict_mu(model, m, df):
    if m.startswith('PSPC'):
        return np.clip(model.predict(df)[0], C.CLIP_LO, C.CLIP_HI)
    return np.clip(model(df)[0], C.CLIP_LO, C.CLIP_HI)


def _fit(m, fit, cal, te, seed):
    _, _, _, _, _, model = R.fit_predict(m, fit, cal, te, seed, want_levels=False)
    return model


def _done(out):
    return R._done(out)


def _write(out, rec):
    R._write(out, rec)


def _recal_predictor(m, model, r_fit, r_cal):
    """Mean predictor of the source model after recalibration on target records (PSPC: gamma, kappa; others: affine)."""
    if m.startswith('PSPC'):
        mdl = copy.deepcopy(model).adapt(r_fit, r_cal)
        return lambda df: np.clip(mdl.predict(df)[0], C.CLIP_LO, C.CLIP_HI)
    if hasattr(model, 'gamma_fn'):
        _, _, _, info = R._recal_baseline(model, m, r_fit, r_cal, r_cal.iloc[:5], None)
        g = info['gamma']
        return lambda df: np.clip(model.gamma_fn(df, g), C.CLIP_LO, C.CLIP_HI)
    mu_f = model(r_fit)[0]
    A = np.column_stack([np.ones_like(mu_f), mu_f])
    coef, *_ = np.linalg.lstsq(A, r_fit['y'].values, rcond=None)
    return lambda df: np.clip(coef[0] + coef[1] * model(df)[0], C.CLIP_LO, C.CLIP_HI)


# ------------------------------------------------------------------ det: injected losses x window length
def run_det(a):
    done = _done(a.out)
    jobs = R._shard([(t, s) for s in DET_SEEDS for t in DET_TASKS], a.shard)
    for task, seed in jobs:
        fit, cal, te0 = make_task(task, seed)
        _, te_pool = task_pools(task, seed)
        transfer = task[1] == '>'
        if transfer:
            # unseen farm: windows only after the commissioning period, which supplies one day for recalibration
            _, _, _, tgt, t_start = make_fewshot(task, seed)
            te_pool = tgt[tgt['time'] >= t_start + pd.Timedelta(days=C.FS_HOLD)]
            _, r_fit, r_cal, _, _ = fewshot_split(tgt, t_start, 1, seed)
        elif C.HARMONIZE_YAW and task[0] == 'A':
            te_pool = te_pool.assign(yaw_err=0.0)
        wins = {L: long_windows(te_pool, np.random.default_rng(8000 + 97 * seed + int(L * 10)), L, N_WIN_DET) for L in WIN_DAYS}
        for m in DET_METHODS:
            key = f'det|{task}|{seed}|{m}'
            if key in done:
                continue
            t0 = time.time()
            try:
                model = _fit(m, fit, cal, te0, seed)
                predictors = {'': lambda df: _predict_mu(model, m, df)}
                if transfer:
                    predictors['recal_'] = _recal_predictor(m, model, r_fit, r_cal)
                out = {}
                for L, w in wins.items():
                    rec = {}
                    for pre, fn in predictors.items():
                        mu = fn(w)
                        s0 = window_scores(w, mu)
                        rec[pre + 'n_win'] = int(len(s0))
                        rec[pre + 's0'] = [round(float(x), 6) for x in s0.values]
                        for f in FAULTS:
                            wf = apply_fault(w, f)
                            mu_f = fn(wf) if f == 'drift' else mu
                            s1 = window_scores(wf, mu_f).reindex(s0.index)
                            rec[pre + f] = [round(float(x), 6) for x in s1.values]
                            rec[pre + f'auc_{f}'] = float(auc_score(s0.values, s1.values)) if len(s0) >= 5 else float('nan')
                    out[str(L)] = rec
                st = 'ok'
            except Exception as e:
                out, st = {}, f'fail: {type(e).__name__}: {e}'
            _write(a.out, dict(key=key, study='det', task=task, seed=seed, method=m, status=st, time_s=time.time() - t0, windows=out))
            print(f'DET {task:8s} s{seed} {m:10s} ' + ' '.join(f"L{L}:{out[str(L)].get('auc_uniform', float('nan')):.2f}" for L in WIN_DAYS if str(L) in out) + f' {st if st != "ok" else ""}', flush=True)


# ------------------------------------------------------------------ delay: onset, detection delay, false alarms
REF_DAYS, MON_DAYS, RAMP_DAYS, ROLL = 30, 60, 30, 3


def _segment(pool, seed, n_days=REF_DAYS + MON_DAYS):
    days = np.sort(pool['day'].unique())
    d0, d1 = days[0], days[-1]
    span = (pd.Timestamp(d1) - pd.Timestamp(d0)).days
    rng = np.random.default_rng(6000 + seed)
    start = pd.Timestamp(d0) + pd.Timedelta(days=int(rng.integers(0, max(1, span - n_days))))
    seg = pool[(pool['day'] >= start) & (pool['day'] < start + pd.Timedelta(days=n_days))].copy()
    seg['dayi'] = (seg['day'] - start).dt.days.astype(int)
    seg['win'] = seg['turbine'].astype(str) + '|' + seg['dayi'].astype(str)
    return seg


def _daily(seg, mu):
    vn = seg['ws_n'].values
    pl = (vn >= PL_LO) & (vn <= PL_HI)
    t = pd.DataFrame({'tb': seg['turbine'].values[pl], 'd': seg['dayi'].values[pl], 'r': (mu - seg['y'].values)[pl]})
    g = t.groupby(['tb', 'd'])['r'].agg(['mean', 'size'])
    g = g[g['size'] >= 6]['mean']
    out = {}
    for tb in sorted(set(seg['turbine'])):
        s = pd.Series(np.nan, index=np.arange(REF_DAYS + MON_DAYS))
        if tb in g.index.get_level_values(0):
            gg = g.loc[tb]
            s.loc[gg.index.values] = gg.values
        out[tb] = s.rolling(ROLL, min_periods=2).mean()
    return out


def run_delay(a):
    done = _done(a.out)
    jobs = R._shard([(t, s) for s in DELAY_SEEDS for t in DELAY_TASKS], a.shard)
    for task, seed in jobs:
        fit, cal, te0 = make_task(task, seed)
        _, te_pool = task_pools(task, seed)
        if C.HARMONIZE_YAW and task[1] == '>' and task[0] == 'A':
            te_pool = te_pool.assign(yaw_err=0.0)
        seg = _segment(te_pool, seed)
        dayi = seg['dayi'].values
        ramp = np.clip((dayi - REF_DAYS + 1) / RAMP_DAYS, 0.0, 1.0)
        sev = {'uniform': (dayi >= REF_DAYS).astype(float), 'yaw': (dayi >= REF_DAYS).astype(float),
               'erosion': ramp, 'drift': ramp}
        for m in DELAY_METHODS:
            key = f'delay|{task}|{seed}|{m}'
            if key in done:
                continue
            t0 = time.time()
            try:
                model = _fit(m, fit, cal, te0, seed)
                mu = _predict_mu(model, m, seg)
                clean = _daily(seg, mu)
                ref = np.concatenate([v.values[:REF_DAYS] for v in clean.values()])
                ref = ref[np.isfinite(ref)]
                thr = float(np.quantile(ref, 0.99)) if len(ref) >= 10 else float('nan')
                n_tb = len(clean)
                fa = int(sum(np.nansum(v.values[REF_DAYS:] > thr) for v in clean.values()))
                res = {'thr': thr, 'n_turbines': n_tb, 'false_alarm_days': fa,
                       'false_alarms_per_turbine_month': fa / (n_tb * MON_DAYS / 30.0),
                       'series_clean': {tb: [None if not np.isfinite(x) else round(float(x), 5) for x in v.values]
                                        for tb, v in clean.items()}}
                # per-turbine baselining: subtract each turbine's median reference score
                base = {tb: (float(np.nanmedian(v.values[:REF_DAYS])) if np.isfinite(v.values[:REF_DAYS]).sum() >= 3 else np.nan)
                        for tb, v in clean.items()}
                refc = np.concatenate([v.values[:REF_DAYS] - base[tb] for tb, v in clean.items()])
                refc = refc[np.isfinite(refc)]
                thr_c = float(np.quantile(refc, 0.99)) if len(refc) >= 10 else float('nan')
                fa_c = int(sum(np.nansum((v.values[REF_DAYS:] - base[tb]) > thr_c) for tb, v in clean.items()))
                res.update({'thr_base': thr_c, 'false_alarm_days_base': fa_c,
                            'false_alarms_per_turbine_month_base': fa_c / (n_tb * MON_DAYS / 30.0)})
                for f in FAULTS:
                    sf = apply_fault(seg, f, sev[f])
                    mu_f = _predict_mu(model, m, sf) if f == 'drift' else mu
                    dl = _daily(sf, mu_f)
                    delays, delays_c = [], []
                    for tb, v in dl.items():
                        hit = np.where(v.values[REF_DAYS:] > thr)[0]
                        delays.append(int(hit[0]) if len(hit) else None)
                        hit = np.where((v.values[REF_DAYS:] - base[tb]) > thr_c)[0]
                        delays_c.append(int(hit[0]) if len(hit) else None)
                    res[f'delay_{f}'] = delays
                    res[f'delay_base_{f}'] = delays_c
                    res[f'series_{f}'] = {tb: [None if not np.isfinite(x) else round(float(x), 5) for x in v.values]
                                          for tb, v in dl.items()}
                st = 'ok'
            except Exception as e:
                res, st = {}, f'fail: {type(e).__name__}: {e}'
            _write(a.out, dict(key=key, study='delay', task=task, seed=seed, method=m, status=st, time_s=time.time() - t0, **res))
            print(f'DELAY {task:8s} s{seed} {m:10s} fa/tm={res.get("false_alarms_per_turbine_month", float("nan")):.2f} '
                  f'uni={res.get("delay_uniform")} {st if st != "ok" else ""}', flush=True)


# ------------------------------------------------------------------ fsfault: recalibration on faulty commissioning data
def _recal(m, model, r_fit, r_cal, te):
    if m.startswith('PSPC'):
        mdl = copy.deepcopy(model).adapt(r_fit, r_cal)
        mu = np.clip(mdl.predict(te)[0], C.CLIP_LO, C.CLIP_HI)
        return mu, {'gamma': float(np.exp(mdl.curve.log_gamma.item())), 'kappa': float(mdl.curve.kappa().item())}
    mu_s = model(te)[0]
    mu, _, _, info = R._recal_baseline(model, m, r_fit, r_cal, te, mu_s)
    return np.clip(mu, C.CLIP_LO, C.CLIP_HI), info


def run_fsfault(a):
    done = _done(a.out)
    jobs = R._shard([(t, s) for s in FS_SEEDS for t in FS_TASKS], a.shard)
    for task, seed in jobs:
        fit, cal, te, tgt, t0 = make_fewshot(task, seed)
        adapt_all, r_fit, r_cal, _, _ = fewshot_split(tgt, t0, 1, seed)
        tb_counts = te['turbine'].value_counts()
        bad_tb = tb_counts.index[0]          # the turbine with the most test records carries the fault in case 'one'
        for m in FS_METHODS:
            key = f'fsfault|{task}|{seed}|{m}'
            if key in done:
                continue
            t1 = time.time()
            try:
                model = _fit(m, fit, cal, te, seed)
                out = {}
                mu0 = _predict_mu(model, m, te)
                for fault in ['uniform', 'erosion']:
                    for case in ['none', 'one', 'all']:
                        def inj(df):
                            if case == 'none':
                                return df
                            if case == 'all':
                                return apply_fault(df, fault)
                            sev = (df['turbine'].values == bad_tb).astype(float)
                            return apply_fault(df, fault, sev)
                        rf, rc, tf = inj(r_fit), inj(r_cal), inj(te)
                        mu, info = _recal(m, model, rf, rc, tf)
                        sc = window_scores(tf, mu)
                        sc_zero = window_scores(tf, mu0)
                        is_bad = np.array([k.split('|')[0] == str(bad_tb) for k in sc.index])
                        rec = dict(info)
                        rec['score_bad'] = float(sc[is_bad].mean()) if is_bad.any() else float('nan')
                        rec['score_good'] = float(sc[~is_bad].mean()) if (~is_bad).any() else float('nan')
                        rec['score_all'] = float(sc.mean())
                        rec['zero_score_all'] = float(sc_zero.mean())
                        if is_bad.sum() >= 2 and (~is_bad).sum() >= 2:
                            rec['auc_bad_vs_good'] = float(auc_score(sc[~is_bad].values, sc[is_bad].values))
                        out[f'{fault}|{case}'] = rec
                st = 'ok'
            except Exception as e:
                out, st = {}, f'fail: {type(e).__name__}: {e}'
            _write(a.out, dict(key=key, study='fsfault', task=task, seed=seed, method=m, status=st, bad_turbine=str(bad_tb),
                               n_target=int(len(adapt_all)), time_s=time.time() - t1, cases=out))
            print(f'FSF {task:8s} s{seed} {m:10s} {st if st != "ok" else ""}', flush=True)


# ------------------------------------------------------------------ fstime: recalibration amount, start month, season
TIME_STARTS = [1, 4, 7, 10]
TIME_DAYS = [0.25, 0.5, 1, 7]
COV_MIN = 30
TIME_METHODS = ['PSPC', 'Cp-Spline', 'TabPFN-v2', 'XGB+phys', 'IEC-Bin']


def run_fstime(a):
    done = _done(a.out)
    jobs = R._shard([(t, s, mo) for s in FS_SEEDS for t in TIME_TASKS for mo in TIME_STARTS], a.shard)
    fitted = {}
    for task, seed, mo in jobs:
        fit, cal, _ = make_task(task, seed)
        tgt = load_farm(task[2]).sort_values('time').reset_index(drop=True)
        if C.HARMONIZE_YAW and task[0] == 'A':
            tgt = tgt.assign(yaw_err=0.0)
        in_mo = tgt[tgt['time'].dt.month == mo]
        if len(in_mo) == 0:
            continue
        t0 = in_mo['time'].min().to_period('M').to_timestamp()
        rng = np.random.default_rng(3300 + seed + mo)
        near = tgt[(tgt['time'] >= t0 + pd.Timedelta(days=14)) & (tgt['time'] < t0 + pd.Timedelta(days=74))]
        # second test period: the 60 days that start half a year after the start date, taken from the calendar year
        # of the record (records cover one year, so the period wraps around the end of the record)
        off = ((tgt['time'] - t0).dt.total_seconds() / 86400.0) % 365.0
        far = tgt[(off >= 182) & (off < 242)]
        tests = {k: C._windows(v, rng, C.N_WIN) for k, v in (('near', near), ('far', far)) if len(v) > 0}
        if 'near' not in tests:
            continue
        # coverage rule: the shortest commissioning period (in steps of 6 h, at most 30 days) with at least
        # COV_MIN records in each of the wind-speed ranges 4-6, 6-8 and 8-10 m/s
        d_cov = None
        for h6 in range(1, 121):
            a_ = tgt[(tgt['time'] >= t0) & (tgt['time'] < t0 + pd.Timedelta(hours=6 * h6))]
            cnt = np.histogram(a_['ws_n'].values, bins=[4, 6, 8, 10])[0]
            if (cnt >= COV_MIN).all():
                d_cov = h6 / 4.0
                break
        plan = [('0', 0)] + [(f'{d:g}', d) for d in TIME_DAYS] + ([('cov', d_cov)] if d_cov is not None else [])
        for m in TIME_METHODS:
            key = f'fstime|{task}|{seed}|{mo}|{m}'
            if key in done:
                continue
            t1 = time.time()
            try:
                mk = (task, seed, m)
                if mk not in fitted:
                    fitted = {k: v for k, v in fitted.items() if k[:2] == (task, seed)}
                    fitted[mk] = _fit(m, fit, cal, tests['near'], seed)
                model = fitted[mk]
                out = {}
                for lab, d in plan:
                    for tn, tt in tests.items():
                        if d == 0:
                            mu, lo, hi = (model.predict(tt) if m.startswith('PSPC') else model(tt))
                            info = {}
                        else:
                            a_ = tgt[(tgt['time'] >= t0) & (tgt['time'] < t0 + pd.Timedelta(hours=24 * d))]
                            r2 = np.random.default_rng(9100 + 31 * seed + int(4 * d) + mo)
                            perm = r2.permutation(len(a_)); h = len(a_) // 2
                            r_fit, r_cal = a_.iloc[np.sort(perm[:h][:C.RECAL_CAP])], a_.iloc[np.sort(perm[h:][:C.RECAL_CAP])]
                            if len(r_fit) < 20 or len(r_cal) < 20:
                                out[f'{lab}|{tn}'] = {'n_target': int(len(a_)), 'status': 'too few records'}
                                continue
                            if m.startswith('PSPC'):
                                mdl = copy.deepcopy(model).adapt(r_fit, r_cal)
                                mu, lo, hi = mdl.predict(tt)
                                info = {'gamma': float(np.exp(mdl.curve.log_gamma.item())), 'kappa': float(mdl.curve.kappa().item())}
                            else:
                                mu, lo, hi, info = R._recal_baseline(model, m, r_fit, r_cal, tt, model(tt)[0])
                            info['n_target'] = int(len(a_))
                            info['days'] = float(d)
                        res = evaluate(tt, *R._clip(mu, lo, hi), extended=False)
                        out[f'{lab}|{tn}'] = {k: res[k] for k in ('nrmse', 'picp90', 'width90', 'is90', 'aep_bias_pct')} | info
                st = 'ok'
            except Exception as e:
                out, st = {}, f'fail: {type(e).__name__}: {e}'
            _write(a.out, dict(key=key, study='fstime', task=task, seed=seed, start_month=mo, method=m, status=st,
                               time_s=time.time() - t1, results=out))
            print(f'FST {task:8s} s{seed} m{mo:02d} {m:10s} {st if st != "ok" else ""}', flush=True)


# ------------------------------------------------------------------ prior: weight of the recalibration prior
PRIOR_TASKS = FS_TASKS + ['K>S-P4', 'P>S-P4', 'A>S-P4', 'K>H-P4', 'P>H-P4', 'A>H-P4']
PRIOR_LAMBDAS = [0.0, 0.3, 1.0, 3.0]
PRIOR_DAYS = [0.25, 1, 7]
VAL_FROM, VAL_TO = 7, 14   # validation windows from days 7 to 14, between the recalibration records and the test windows


def _split_days(tgt, t0, d, seed):
    if float(d).is_integer():
        _, r_fit, r_cal, _, _ = fewshot_split(tgt, t0, int(d), seed)
        return r_fit, r_cal
    a_ = tgt[tgt['time'] < t0 + pd.Timedelta(hours=24 * d)]
    rng = np.random.default_rng(9000 + 31 * seed + 1000 + int(4 * d))
    perm = rng.permutation(len(a_)); h = len(a_) // 2
    return a_.iloc[np.sort(perm[:h][:C.RECAL_CAP])], a_.iloc[np.sort(perm[h:][:C.RECAL_CAP])]


def run_prior(a):
    """PSPC recalibrated with each prior weight on the transfers of the commissioning study. The test windows are those
    of the commissioning study (after day 14); the validation windows come from days 7 to 14."""
    done = _done(a.out)
    jobs = R._shard([(t, s) for t in PRIOR_TASKS for s in FS_SEEDS], a.shard)
    for task, seed in jobs:
        key = f'prior|{task}|{seed}'
        if key in done:
            continue
        t1 = time.time()
        try:
            fit, cal, te, tgt, t0 = make_fewshot(task, seed)
            pool = tgt[(tgt['time'] >= t0 + pd.Timedelta(days=VAL_FROM)) & (tgt['time'] < t0 + pd.Timedelta(days=VAL_TO))]
            val = C._windows(pool, np.random.default_rng(3500 + seed), C.N_WIN)
            model = _fit('PSPC', fit, cal, te, seed)
            out = {}
            for tn, tt in (('test', te), ('val', val)):
                mu, lo, hi = model.predict(tt)
                res = evaluate(tt, *R._clip(mu, lo, hi), extended=False)
                out[f'0|-|{tn}'] = {k: res[k] for k in ('nrmse', 'picp90', 'width90', 'is90', 'aep_bias_pct')}
            for d in PRIOR_DAYS:
                r_fit, r_cal = _split_days(tgt, t0, d, seed)
                if len(r_fit) < 20 or len(r_cal) < 20:
                    continue
                for lam in PRIOR_LAMBDAS:
                    mdl = copy.deepcopy(model)
                    mdl.cfg = dict(mdl.cfg, recal_prior=lam)
                    mdl.adapt(r_fit, r_cal)
                    g, k = float(np.exp(mdl.curve.log_gamma.item())), float(mdl.curve.kappa().item())
                    for tn, tt in (('test', te), ('val', val)):
                        mu, lo, hi = mdl.predict(tt)
                        res = evaluate(tt, *R._clip(mu, lo, hi), extended=False)
                        out[f'{d:g}|{lam:g}|{tn}'] = {k_: res[k_] for k_ in ('nrmse', 'picp90', 'width90', 'is90', 'aep_bias_pct')} | {'gamma': g, 'kappa': k}
            st = 'ok'
        except Exception as e:
            out, st = {}, f'fail: {type(e).__name__}: {e}'
        _write(a.out, dict(key=key, study='prior', task=task, seed=seed, method='PSPC', status=st, time_s=time.time() - t1,
                           results=out))
        print(f'PRIOR {task:8s} s{seed} {st if st != "ok" else ""}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('study', choices=['det', 'delay', 'fsfault', 'fstime', 'prior'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', default=None)
    ap.add_argument('--seeds', type=int, nargs='+', default=None)
    ap.add_argument('--tasks', nargs='+', default=None)
    ap.add_argument('--methods', nargs='+', default=None)
    a = ap.parse_args()
    global DET_SEEDS, DELAY_SEEDS, FS_SEEDS, DET_TASKS, DELAY_TASKS, FS_TASKS, TIME_TASKS, DET_METHODS, DELAY_METHODS, FS_METHODS, TIME_METHODS
    if a.seeds:
        DET_SEEDS = DELAY_SEEDS = FS_SEEDS = a.seeds
    if a.tasks:
        DET_TASKS = DELAY_TASKS = FS_TASKS = TIME_TASKS = a.tasks
    if a.methods:
        DET_METHODS = DELAY_METHODS = FS_METHODS = TIME_METHODS = a.methods
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    t0 = time.time()
    {'det': run_det, 'delay': run_delay, 'fsfault': run_fsfault, 'fstime': run_fstime, 'prior': run_prior}[a.study](a)
    print('TOTAL wall-clock %.1f s' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
