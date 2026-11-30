"""Shared data handling, protocol definitions, metrics and conformal helpers."""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, 'data', 'proc')
RHO0 = 1.225

# ---------------- protocol constants ----------------
N_TRAIN = 4000          # training records per run (80% fit / 20% calibration)
CAL_FRAC = 0.2
N_WIN = 40              # number of half-day test windows per run
MIN_WIN_RECORDS = 36    # a half-day window (72 slots) needs >= 36 valid records
ALPHA = 0.1             # 90% prediction intervals
PL_LO, PL_HI = 4.0, 9.0  # partial-load range in v_n [m/s] used for underperformance injection/scoring
DELTAS = (0.02, 0.04, 0.08)
P5_VMAX = 9.0           # P5: train only on raw wind speed < 9 m/s
WARM = (5, 6, 7, 8, 9)
COLD = (11, 12, 1, 2, 3)
CLIP_LO, CLIP_HI = -0.02, 1.02   # all predictions clipped to this p.u. range (rated cap known to all)

RAW_FEATS = ['ws', 'sin_dir', 'cos_dir', 'temp', 'ti', 'yaw_err']
PHYS_EXTRA = ['ws_n', 'xpow', 'sig_v']
LAGS = ['ws_lag5', 'ws_lag4', 'ws_lag3', 'ws_lag2', 'ws_lag1', 'ws']

TASKS = ['K-P1', 'P-P1', 'K-P2', 'P-P2', 'K-P3', 'P-P3', 'K>P-P4', 'P>K-P4', 'K-P5', 'P-P5']
# Altahullion tasks
TASKS_A = ['A-P1', 'A-P2', 'A-P3', 'A-P5', 'K>A-P4', 'P>A-P4', 'A>K-P4', 'A>P-P4']
# additional sites used only as unseen target farms: SMARTEOLE (S, Senvion MM82 as at Penmanshiel) and
# Hill of Towie (H, Siemens SWT-2.3-VS-82, same rotor diameter as MM82 and another rated power)
TASKS_NEW = ['K>S-P4', 'P>S-P4', 'A>S-P4', 'K>H-P4', 'P>H-P4', 'A>H-P4']
A_WARM = (9, 10)
A_COLD = (12, 1, 2)

_CACHE = {}
# Altahullion records no yaw-misalignment signal (constant 0). For transfers from Altahullion the target
# yaw signal is set to the same constant, so that no method receives an input that was constant in training.
HARMONIZE_YAW = True


def load_farm(code):
    if code in _CACHE:
        return _CACHE[code]
    fn = {'K': 'kelmarsh.pkl', 'P': 'penmanshiel.pkl', 'A': 'altahullion.pkl', 'S': 'smarteole.pkl',
          'H': 'hilloftowie.pkl', 'U': 'hilloftowie_aero.pkl'}[code]
    d = pd.read_pickle(os.path.join(PROC, fn))
    d = d[d['valid']].copy().reset_index(drop=True)
    d['y'] = d['p_norm'].astype(float)
    d['sin_dir'] = np.sin(np.deg2rad(d['wdir']))
    d['cos_dir'] = np.cos(np.deg2rad(d['wdir']))
    d['yaw_err'] = ((d['yaw_err'] + 180.0) % 360.0) - 180.0
    d['area'] = np.pi * d['rotor_d'] ** 2 / 4.0
    d['xpow'] = 0.5 * d['rho'] * d['area'] * d['ws'] ** 3 / (d['rated_kw'] * 1000.0)
    d['sig_v'] = d['ti'] * d['ws_n']
    d['month'] = d['time'].dt.month
    d['week'] = d['time'].dt.isocalendar().week.astype(int)
    d['day'] = d['time'].dt.floor('D')
    d['half'] = (d['time'].dt.hour >= 12).astype(int)
    _CACHE[code] = d
    return d


def _subsample(df, n, rng):
    if len(df) <= n:
        return df.copy()
    idx = rng.choice(len(df), size=n, replace=False)
    return df.iloc[np.sort(idx)].copy()


def _windows(df, rng, n_win=N_WIN):
    key = df['turbine'].astype(str) + '|' + df['day'].astype(str) + '|' + df['half'].astype(str)
    cnt = key.value_counts()
    good = cnt[cnt >= MIN_WIN_RECORDS].index.values
    good = np.sort(good)
    pick = rng.choice(good, size=min(n_win, len(good)), replace=False)
    sel = key.isin(set(pick))
    out = df[sel].copy()
    out['win'] = key[sel].values
    return out


def make_task(task, seed, n_train=N_TRAIN, n_win=N_WIN):
    """Return (train_fit, cal, test) DataFrames for a task and seed (defaults = benchmark protocol)."""
    rng = np.random.default_rng(1000 + seed)
    tr_pool, te_pool = task_pools(task, seed)
    tr = _subsample(tr_pool, n_train, rng)
    perm = rng.permutation(len(tr))
    n_cal = int(round(CAL_FRAC * len(tr)))
    cal = tr.iloc[np.sort(perm[:n_cal])].copy()
    fit = tr.iloc[np.sort(perm[n_cal:])].copy()
    te = _windows(te_pool, rng, n_win)
    if HARMONIZE_YAW and task[1] == '>' and task[0] == 'A':
        te = te.assign(yaw_err=0.0)
    return fit, cal, te


def task_pools(task, seed):
    """Deterministic train/test pools of a task (uses only its own seeded generators)."""
    if task[1] == '>':
        src, tgt = task[0], task[2]
        tr_pool = load_farm(src)
        te_pool = load_farm(tgt)
    else:
        f = task[0]
        d = load_farm(f)
        proto = task.split('-')[1]
        if proto in ('P1', 'P5'):
            # Kelmarsh and Penmanshiel use the week universe 1..53; Altahullion samples 30% of the weeks
            # present in its 6-month record
            weeks = np.arange(1, 54) if f in ('K', 'P') else np.sort(d['week'].unique())
            wrng = np.random.default_rng(5000 + seed)
            test_weeks = set(wrng.choice(weeks, size=int(round(0.3 * len(weeks))), replace=False).tolist())
            is_te = d['week'].isin(test_weeks)
            tr_pool, te_pool = d[~is_te], d[is_te]
            if proto == 'P5':
                tr_pool = tr_pool[tr_pool['ws'] < P5_VMAX]
        elif proto == 'P2':
            warm, cold = (WARM, COLD) if f in ('K', 'P') else (A_WARM, A_COLD)
            tr_pool = d[d['month'].isin(warm)]
            te_pool = d[d['month'].isin(cold)]
        elif proto == 'P3':
            tbs = np.sort(d['turbine'].unique())
            trng = np.random.default_rng(7000 + seed)
            n_tr = len(tbs) // 2 if len(tbs) % 2 == 0 else len(tbs) // 2 + 1
            tr_tb = set(trng.choice(tbs, size=n_tr, replace=False).tolist())
            tr_pool = d[d['turbine'].isin(tr_tb)]
            te_pool = d[~d['turbine'].isin(tr_tb)]
        else:
            raise ValueError(task)
    return tr_pool, te_pool


def make_lc_task(task, seed, n):
    """Data efficiency: fixed test set (= main-protocol test set of this task/seed) and a training subsample of size n."""
    _, _, te = make_task(task, seed)
    tr_pool, _ = task_pools(task, seed)
    rng = np.random.default_rng(4000 + seed)
    tr = _subsample(tr_pool, n, rng)
    perm = rng.permutation(len(tr))
    n_cal = int(round(CAL_FRAC * len(tr)))
    return tr.iloc[np.sort(perm[n_cal:])].copy(), tr.iloc[np.sort(perm[:n_cal])].copy(), te


# ---------------- conformal helpers ----------------
def conf_q(scores, alpha=ALPHA):
    s = np.sort(np.asarray(scores))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha))) - 1
    k = min(max(k, 0), n - 1)
    return s[k]


# ---------------- metrics ----------------
def auc_score(s0, s1):
    """P(score_injected > score_clean) with ties counted 1/2 (Mann-Whitney)."""
    s0 = np.asarray(s0); s1 = np.asarray(s1)
    allv = np.concatenate([s0, s1])
    ranks = pd.Series(allv).rank().values
    r1 = ranks[len(s0):].sum()
    n0, n1 = len(s0), len(s1)
    return (r1 - n1 * (n1 + 1) / 2) / (n0 * n1)


LEVELS = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
BIN_EDGES = np.arange(0.0, 25.0001, 0.5)


def _strata(te, y, mu, err, cov_r):
    """Errors and coverage per operating region, turbulence class and time of day."""
    vn = te['ws_n'].values
    hr = te['time'].dt.hour.values if 'time' in te else np.zeros(len(y), int)
    tiv = te['ti'].values if 'ti' in te else np.full(len(y), np.nan)
    masks = {
        'reg_cutin': vn < 4.0, 'reg_partial': (vn >= 4.0) & (vn < 9.0), 'reg_transition': (vn >= 9.0) & (vn < 12.0),
        'reg_full': vn >= 12.0,
        'ti_low': tiv < 0.08, 'ti_mid': (tiv >= 0.08) & (tiv < 0.14), 'ti_high': tiv >= 0.14,
        'tod_day': (hr >= 9) & (hr < 17), 'tod_night': (hr >= 21) | (hr < 5),
    }
    return {k: {'n': int(m.sum()), 'sse': round(float((err[m] ** 2).sum()), 7), 'sy': round(float(y[m].sum()), 5),
                'smu': round(float(mu[m].sum()), 5), 'cov': int(cov_r[m].sum())} for k, m in masks.items()}


def evaluate(te, mu, lo, hi, predict_fn=None, level_bands=None, extended=True, strata=False):
    """te: test frame with y, ws, ws_n, win. mu/lo/hi in p.u. predict_fn not needed (power is not an input)."""
    y = te['y'].values
    err = mu - y
    res = {
        'nrmse': float(np.sqrt(np.mean(err ** 2))),
        'nmae': float(np.mean(np.abs(err))),
        'aep_bias_pct': float(100.0 * (mu.sum() - y.sum()) / max(y.sum(), 1e-9)),
    }
    hi_mask = te['ws'].values >= P5_VMAX
    res['nrmse_hi'] = float(np.sqrt(np.mean(err[hi_mask] ** 2))) if hi_mask.sum() > 10 else float('nan')
    res['nrmse_lo'] = float(np.sqrt(np.mean(err[~hi_mask] ** 2)))
    if lo is not None:
        w = hi - lo
        cov = (y >= lo) & (y <= hi)
        isc = w + (2.0 / ALPHA) * (lo - y) * (y < lo) + (2.0 / ALPHA) * (y - hi) * (y > hi)
        res.update({'picp90': float(cov.mean()), 'width90': float(w.mean()), 'is90': float(isc.mean())})
    # underperformance detection: paired clean / injected windows; score = mean (mu - y) over partial-load records
    pl = (te['ws_n'].values >= PL_LO) & (te['ws_n'].values <= PL_HI)
    wins = te['win'].values
    dfw = pd.DataFrame({'win': wins, 'pl': pl, 'r': mu - y, 'y': y})
    dfw = dfw[dfw['pl']]
    g = dfw.groupby('win')
    cnt = g.size()
    ok = cnt[cnt >= 6].index
    dfw = dfw[dfw['win'].isin(ok)]
    g = dfw.groupby('win')
    s0 = g['r'].mean().values
    sy = g['y'].mean().values
    res['n_det_windows'] = int(len(s0))
    if extended:
        # per-window detection scores and per-bin errors for the figures
        res['det_s0'] = [round(float(x), 6) for x in s0]
        res['det_sy'] = [round(float(x), 6) for x in sy]
        vn = te['ws_n'].values
        bi = np.clip(np.digitize(vn, BIN_EDGES) - 1, 0, len(BIN_EDGES) - 2)
        nb = len(BIN_EDGES) - 1
        cnt = np.bincount(bi, minlength=nb).astype(float)
        def bs(x):
            return [round(float(v), 6) for v in np.bincount(bi, weights=x, minlength=nb)]
        res['bins'] = {'cnt': [int(c) for c in cnt], 'mu': bs(mu), 'y': bs(y), 'sse': bs(err ** 2)}
        if lo is not None:
            res['bins'].update({'lo': bs(lo), 'hi': bs(hi), 'cov': bs(((y >= lo) & (y <= hi)).astype(float))})
        # per-window statistics (cluster bootstrap over turbines and weeks)
        cov_r = ((y >= lo) & (y <= hi)).astype(float) if lo is not None else np.zeros_like(y)
        dfe = pd.DataFrame({'win': te['win'].values, 'se': err ** 2, 'y': y, 'mu': mu, 'cov': cov_r})
        gw = dfe.groupby('win', sort=True)
        res['wins'] = {'id': [str(k) for k in gw.size().index], 'n': [int(v) for v in gw.size().values],
                       'sse': [round(float(v), 7) for v in gw['se'].sum().values],
                       'sy': [round(float(v), 5) for v in gw['y'].sum().values],
                       'smu': [round(float(v), 5) for v in gw['mu'].sum().values],
                       'cov': [int(v) for v in gw['cov'].sum().values]}
        res['strata'] = _strata(te, y, mu, err, cov_r)
        if level_bands is not None:
            res['cov_levels'] = {f'{1 - a:.2f}': float(((y >= l) & (y <= h)).mean()) for a, (l, h) in level_bands.items()}
            res['wid_levels'] = {f'{1 - a:.2f}': float(np.mean(h - l)) for a, (l, h) in level_bands.items()}
    if strata and not extended:
        cov_r = ((y >= lo) & (y <= hi)).astype(float) if lo is not None else np.zeros_like(y)
        res['strata'] = _strata(te, y, mu, err, cov_r)
    for dlt in DELTAS:
        s1 = s0 + dlt * sy  # mu - y(1-d) = (mu - y) + d*y
        tag = int(round(dlt * 100))
        if len(s0) >= 5:
            res[f'auc_{tag}'] = float(auc_score(s0, s1))
            thr = np.quantile(s0, 0.95)
            res[f'tpr5_{tag}'] = float(np.mean(s1 > thr))
        else:
            res[f'auc_{tag}'] = float('nan')
            res[f'tpr5_{tag}'] = float('nan')
    return res


# ---------------- few-shot commissioning of a new farm ----------------
FS_DAYS = (0, 1, 2, 4, 7, 14)
FS_HOLD = 14  # test windows only from target records later than day 14
RECAL_CAP = 1000  # at most 1000 records in each recalibration half


def make_fewshot(task, seed, n_win=N_WIN):
    """Source fit/cal exactly as make_task (P4), plus the sorted target pool, the target start time and a test
    set of half-day windows drawn only from target records later than FS_HOLD days (identical for every d)."""
    assert task[1] == '>'
    fit, cal, _ = make_task(task, seed)
    tgt = load_farm(task[2]).sort_values('time').reset_index(drop=True)
    # commissioning starts on the first complete day of the record (at least half the median daily count)
    daily = tgt.groupby(tgt['time'].dt.floor('D')).size()
    t0 = daily[daily >= 0.5 * daily.median()].index[0]
    late = tgt[tgt['time'] >= t0 + pd.Timedelta(days=FS_HOLD)]
    te = _windows(late, np.random.default_rng(3000 + seed), n_win)
    if HARMONIZE_YAW and task[0] == 'A':
        te = te.assign(yaw_err=0.0); tgt = tgt.assign(yaw_err=0.0)
    return fit, cal, te, tgt, t0


def fewshot_split(tgt, t0, d, seed, cap=N_TRAIN):
    """Target records of the first d days; returns (half_fit, half_cal) for recalibration and (fit80, cal20)
    for target-only retraining. Same random split for every method."""
    a = tgt[tgt['time'] < t0 + pd.Timedelta(days=d)]
    rng = np.random.default_rng(9000 + 31 * seed + d)
    if len(a) > cap:
        a = a.iloc[np.sort(rng.choice(len(a), size=cap, replace=False))]
    perm = rng.permutation(len(a))
    h = len(a) // 2
    r_fit, r_cal = a.iloc[np.sort(perm[:h][:RECAL_CAP])], a.iloc[np.sort(perm[h:][:RECAL_CAP])]
    n_cal = int(round(CAL_FRAC * len(a)))
    t_cal, t_fit = a.iloc[np.sort(perm[:n_cal])], a.iloc[np.sort(perm[n_cal:])]
    return a, r_fit, r_cal, t_fit, t_cal
