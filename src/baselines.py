"""Baselines. Each fitter takes (fit_df, cal_df, seed) and returns predict(df) -> (mu, lo, hi) in p.u.
Point models get split-conformal (absolute residual) 90% intervals from the shared calibration set;
quantile models use CQR; GPR uses normalised conformal; IEC binning uses Mondrian (per-bin) conformal."""
import os
import time
import warnings
import numpy as np
import torch
from scipy.optimize import curve_fit
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
from quantile_forest import RandomForestQuantileRegressor
from common import RAW_FEATS, PHYS_EXTRA, LAGS, conf_q, ALPHA

warnings.filterwarnings('ignore')
TABPFN_CKPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'tabpfn_ckpt',
                           'tabpfn-v2-regressor.ckpt')


def _abs_conf(pred_fn, cal_df):
    r = np.sort(np.abs(cal_df['y'].values - pred_fn(cal_df)))
    q = conf_q(r)

    def predict(df):
        m = pred_fn(df)
        predict._last = (df, m)
        return m, m - q, m + q

    def levels(df, alphas):
        m = predict._last[1] if predict._last[0] is df else pred_fn(df)
        return [(m - conf_q(r, a), m + conf_q(r, a)) for a in alphas]
    predict._last = (None, None)
    predict.levels = levels
    predict.mean_fn = pred_fn
    return predict


def _X(df, feats):
    return df[list(feats)].values.astype(float)


# ---------------- univariate curve fitters on density-normalised wind (IEC practice) ----------------
def fit_iec_bin(fit, cal, seed):
    v = fit['ws_n'].values; y = fit['y'].values
    edges = np.arange(0.0, 30.01, 0.5)
    idx = np.digitize(v, edges) - 1
    centers, means = [], []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() >= 3:
            centers.append(v[m].mean()); means.append(y[m].mean())
    centers, means = np.array(centers), np.array(means)

    def pf(df):
        return np.interp(df['ws_n'].values, centers, means)
    # Mondrian conformal per 1 m/s bin (fallback global)
    r = np.abs(cal['y'].values - pf(cal))
    cb_ = np.floor(cal['ws_n'].values).astype(int)
    qg = conf_q(r)
    qb = {b: conf_q(r[cb_ == b]) for b in np.unique(cb_) if (cb_ == b).sum() >= 20}

    def predict(df):
        m = pf(df)
        q = np.array([qb.get(b, qg) for b in np.floor(df['ws_n'].values).astype(int)])
        return m, m - q, m + q

    def levels(df, alphas):
        m = pf(df); bb = np.floor(df['ws_n'].values).astype(int)
        out = []
        for a in alphas:
            qg_a = conf_q(r, a)
            qb_a = {b: conf_q(r[cb_ == b], a) for b in qb}
            q = np.array([qb_a.get(b, qg_a) for b in bb])
            out.append((m - q, m + q))
        return out
    predict.levels = levels
    predict.mean_fn = pf
    return predict


def fit_poly(fit, cal, seed):
    v = fit['ws_n'].values; y = fit['y'].values
    best = None
    # choose degree on a 20% hold-out of the fit set
    rng = np.random.default_rng(seed); perm = rng.permutation(len(v)); k = len(v) // 5
    va, tr = perm[:k], perm[k:]
    for d in (3, 4, 5):
        c = np.polyfit(v[tr], y[tr], d)
        e = np.mean((np.clip(np.polyval(c, v[va]), -0.02, 1.02) - y[va]) ** 2)
        if best is None or e < best[0]:
            best = (e, d)
    c = np.polyfit(v, y, best[1])
    return _abs_conf(lambda df: np.polyval(c, df['ws_n'].values), cal)


def _logistic5(v, a, d, cc, b, g):
    return d + (a - d) / (1.0 + (np.maximum(v, 1e-3) / cc) ** b) ** g


def fit_logistic(fit, cal, seed):
    v = fit['ws_n'].values; y = fit['y'].values
    try:
        p, _ = curve_fit(_logistic5, v, y, p0=[1.0, 0.0, 9.0, -6.0, 1.0],
                         bounds=([0.3, -0.1, 2.0, -30.0, 0.05], [1.3, 0.2, 25.0, -0.5, 20.0]), maxfev=20000)
    except Exception:
        p = [1.0, 0.0, 9.0, -6.0, 1.0]
    return _abs_conf(lambda df: _logistic5(df['ws_n'].values, *p), cal)


def _weib(v, a, c0, lam, k):
    return a * (1.0 - np.exp(-(np.maximum(v - c0, 0.0) / lam) ** k))


def fit_weibull(fit, cal, seed):
    v = fit['ws_n'].values; y = fit['y'].values
    try:
        p, _ = curve_fit(_weib, v, y, p0=[1.0, 2.5, 8.0, 3.0],
                         bounds=([0.3, 0.0, 1.0, 1.0], [1.3, 5.0, 30.0, 12.0]), maxfev=20000)
    except Exception:
        p = [1.0, 2.5, 8.0, 3.0]
    return _abs_conf(lambda df: _weib(df['ws_n'].values, *p), cal)


# ---------------- multivariate ML on raw SCADA features ----------------
def _sk(model_fn, feats=RAW_FEATS, scale=True, nmax=None):
    def fitter(fit, cal, seed):
        f = fit
        if nmax is not None and len(f) > nmax:
            f = f.sample(nmax, random_state=seed)
        X = _X(f, feats)
        sc = StandardScaler().fit(X) if scale else None
        m = model_fn(seed)
        m.fit(sc.transform(X) if scale else X, f['y'].values)

        def pf(df):
            Z = _X(df, feats)
            return m.predict(sc.transform(Z) if scale else Z)
        return _abs_conf(pf, cal)
    return fitter


def fit_knn(fit, cal, seed):
    X = _X(fit, RAW_FEATS); sc = StandardScaler().fit(X); Xs = sc.transform(X); y = fit['y'].values
    rng = np.random.default_rng(seed); perm = rng.permutation(len(y)); k = len(y) // 5
    best = None
    for kk in (10, 25, 50):
        m = KNeighborsRegressor(kk, weights='distance').fit(Xs[perm[k:]], y[perm[k:]])
        e = np.mean((m.predict(Xs[perm[:k]]) - y[perm[:k]]) ** 2)
        if best is None or e < best[0]:
            best = (e, kk)
    m = KNeighborsRegressor(best[1], weights='distance').fit(Xs, y)
    return _abs_conf(lambda df: m.predict(sc.transform(_X(df, RAW_FEATS))), cal)


def fit_gpr(fit, cal, seed):
    f = fit.sample(min(800, len(fit)), random_state=seed)
    X = _X(f, RAW_FEATS); sc = StandardScaler().fit(X)
    k = ConstantKernel(0.1) * RBF(length_scale=np.ones(X.shape[1]), length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(1e-3)
    m = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=0, random_state=seed)
    m.fit(sc.transform(X), f['y'].values)
    mc, sc_ = m.predict(sc.transform(_X(cal, RAW_FEATS)), return_std=True)
    q = conf_q(np.abs(cal['y'].values - mc) / np.maximum(sc_, 1e-6))

    scores = np.sort(np.abs(cal['y'].values - mc) / np.maximum(sc_, 1e-6))

    def predict(df):
        mu, s = m.predict(sc.transform(_X(df, RAW_FEATS)), return_std=True)
        s = np.maximum(s, 1e-6)
        predict._last = (df, mu, s)
        return mu, mu - q * s, mu + q * s

    def levels(df, alphas):
        if predict._last[0] is df:
            mu, s = predict._last[1], predict._last[2]
        else:
            mu, s = m.predict(sc.transform(_X(df, RAW_FEATS)), return_std=True); s = np.maximum(s, 1e-6)
        return [(mu - conf_q(scores, a) * s, mu + conf_q(scores, a) * s) for a in alphas]

    def mean_std(df):
        mu, s = m.predict(sc.transform(_X(df, RAW_FEATS)), return_std=True)
        return mu, np.maximum(s, 1e-6)
    predict._last = (None, None, None)
    predict.levels = levels
    predict.mean_std = mean_std
    return predict


def _xgb(seed, mono=None):
    kw = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.9,
              n_jobs=1, random_state=seed, tree_method='hist')
    if mono is not None:
        kw['monotone_constraints'] = mono
    return xgb.XGBRegressor(**kw)


def _lgb(seed, **extra):
    kw = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.9, n_jobs=1, random_state=seed, verbose=-1)
    kw.update(extra)
    return lgb.LGBMRegressor(**kw)


def fit_lgb_quantile(fit, cal, seed):
    X = _X(fit, RAW_FEATS); y = fit['y'].values
    ms = {q: _lgb(seed, objective='quantile', alpha=q).fit(X, y) for q in (0.05, 0.5, 0.95)}
    Xc = _X(cal, RAW_FEATS)
    E = np.maximum(ms[0.05].predict(Xc) - cal['y'].values, cal['y'].values - ms[0.95].predict(Xc))
    Q = conf_q(E)

    def predict(df):
        Z = _X(df, RAW_FEATS)
        return ms[0.5].predict(Z), ms[0.05].predict(Z) - Q, ms[0.95].predict(Z) + Q
    return predict


def fit_qrf(fit, cal, seed):
    X = _X(fit, RAW_FEATS)
    m = RandomForestQuantileRegressor(n_estimators=100, min_samples_leaf=5, n_jobs=1, random_state=seed)
    m.fit(X, fit['y'].values)
    qc = m.predict(_X(cal, RAW_FEATS), quantiles=[0.05, 0.95])
    E = np.maximum(qc[:, 0] - cal['y'].values, cal['y'].values - qc[:, 1])
    Q = conf_q(E)

    def predict(df):
        Z = _X(df, RAW_FEATS)
        q = m.predict(Z, quantiles=[0.05, 0.95])
        mu = m.predict(Z, quantiles='mean')
        return mu, q[:, 0] - Q, q[:, 1] + Q

    def levels(df, alphas):
        qs = sorted(set([round(a / 2, 4) for a in alphas] + [round(1 - a / 2, 4) for a in alphas]))
        qc_all = m.predict(_X(cal, RAW_FEATS), quantiles=qs)
        qt_all = m.predict(_X(df, RAW_FEATS), quantiles=qs)
        out = []
        for a in alphas:
            i_lo, i_hi = qs.index(round(a / 2, 4)), qs.index(round(1 - a / 2, 4))
            E_a = np.maximum(qc_all[:, i_lo] - cal['y'].values, cal['y'].values - qc_all[:, i_hi])
            Qa = conf_q(E_a, a)
            out.append((qt_all[:, i_lo] - Qa, qt_all[:, i_hi] + Qa))
        return out
    predict.levels = levels
    return predict


def fit_gam(fit, cal, seed):
    X = _X(fit, RAW_FEATS)
    m = make_pipeline(StandardScaler(), SplineTransformer(n_knots=12, degree=3, extrapolation='linear'), Ridge(alpha=1.0))
    m.fit(X, fit['y'].values)
    return _abs_conf(lambda df: m.predict(_X(df, RAW_FEATS)), cal)


def fit_tabpfn(fit, cal, seed):
    from tabpfn import TabPFNRegressor
    f = fit.sample(min(1000, len(fit)), random_state=seed)
    # fit_with_cache: training-set KV cache; predictions verified identical to the default fit mode (tabpfn 9.1)
    m = TabPFNRegressor(device='cpu', model_path=TABPFN_CKPT, n_estimators=2, random_state=seed,
                        ignore_pretraining_limits=True, fit_mode='fit_with_cache')
    m.fit(_X(f, RAW_FEATS), f['y'].values)
    # test rows are predicted independently given the training set, so chunking leaves the predictions unchanged
    pf = lambda df: np.concatenate([m.predict(_X(df.iloc[i:i + 4000], RAW_FEATS)) for i in range(0, len(df), 4000)])
    return _abs_conf(pf, cal)


class _LSTMNet(torch.nn.Module):
    def __init__(self, n_static, h=32):
        super().__init__()
        self.lstm = torch.nn.LSTM(1, h, batch_first=True)
        self.head = torch.nn.Sequential(torch.nn.Linear(h + n_static, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))

    def forward(self, seq, st):
        _, (hn, _) = self.lstm(seq)
        return self.head(torch.cat([hn[-1], st], 1)).squeeze(1)


def fit_lstm(fit, cal, seed):
    torch.manual_seed(seed)
    static = [f for f in RAW_FEATS if f != 'ws']
    S = _X(fit, LAGS); sm, ss = S.mean(), S.std() + 1e-9
    St = _X(fit, static); scs = StandardScaler().fit(St)

    def tens(df):
        s = torch.tensor((_X(df, LAGS) - sm) / ss, dtype=torch.float32)[:, :, None]
        st = torch.tensor(scs.transform(_X(df, static)), dtype=torch.float32)
        return s, st
    s, st = tens(fit); y = torch.tensor(fit['y'].values, dtype=torch.float32)
    net = _LSTMNet(len(static)); opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    n = len(y); g = torch.Generator().manual_seed(seed)
    for ep in range(30):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 128):
            b = perm[i:i + 128]
            opt.zero_grad(); loss = torch.mean((net(s[b], st[b]) - y[b]) ** 2); loss.backward(); opt.step()
    net.eval()

    def pf(df):
        with torch.no_grad():
            a, b = tens(df)
            return net(a, b).numpy().astype(float)
    return _abs_conf(pf, cal)


# ---------------- physics-structured references: learned apparent Cp + rotor scaling + rated clipping ----------------
RHO0_ = 1.225
CP_MAX = 0.7


def _flux(df):
    """per-unit available power at the normalized wind speed, rho0 A v_n^3 / (2 P_r)."""
    vn = np.maximum(df['ws_n'].values, 0.0)
    return 0.5 * RHO0_ * df['area'].values * vn ** 3 / (df['rated_kw'].values * 1000.0)


def _cp_train(fit):
    """records below rated power (y < 0.95) and above 1 m/s; Cp target y / flux, loss weight flux^2, so that
    a squared error in Cp equals the squared error in per-unit power."""
    m = (fit['y'].values < 0.95) & (fit['ws_n'].values > 1.0)
    f = fit[m]
    fl = _flux(f)
    cp = np.clip(f['y'].values / np.maximum(fl, 1e-6), -0.2, CP_MAX)
    return f, cp, fl ** 2


def _cp_power(df, cp_fn, gamma=1.0):
    cp = np.clip(cp_fn(df), 0.0, CP_MAX)
    return np.minimum(1.0, gamma * cp * _flux(df))


def _with_gamma(predict, gamma_fn):
    """Attach the power with a scaled coefficient curve, used for the physical recalibration at a new farm."""
    predict.gamma_fn = gamma_fn
    return predict


def fit_cp_bins(fit, cal, seed):
    f, cp, w = _cp_train(fit)
    v = f['ws_n'].values
    edges = np.arange(0.0, 30.01, 0.5)
    idx = np.digitize(v, edges) - 1
    centers, vals = [], []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() >= 3:
            centers.append(v[m].mean()); vals.append(np.sum(w[m] * cp[m]) / max(np.sum(w[m]), 1e-12))
    centers, vals = np.array(centers), np.array(vals)
    cpf = lambda d: np.interp(d['ws_n'].values, centers, vals)
    return _with_gamma(_abs_conf(lambda df: _cp_power(df, cpf), cal), lambda df, g: _cp_power(df, cpf, g))


def fit_cp_spline(fit, cal, seed):
    f, cp, w = _cp_train(fit)
    m = make_pipeline(SplineTransformer(n_knots=20, degree=3, extrapolation='constant'), Ridge(alpha=1e-3))
    m.fit(f[['ws_n']].values, cp, ridge__sample_weight=w)
    cpf = lambda d: m.predict(d[['ws_n']].values)
    return _with_gamma(_abs_conf(lambda df: _cp_power(df, cpf), cal), lambda df, g: _cp_power(df, cpf, g))


def fit_cp_gbdt(fit, cal, seed):
    f, cp, w = _cp_train(fit)
    feats = ['ws_n', 'ti']
    m = _lgb(seed)
    m.fit(_X(f, feats), cp, sample_weight=w)
    cpf = lambda d: m.predict(_X(d, feats))
    return _with_gamma(_abs_conf(lambda df: _cp_power(df, cpf), cal), lambda df, g: _cp_power(df, cpf, g))


# ---- specification-based parametric power curve (Saint-Drenan et al., Renewable Energy 157 (2020) 754-768),
# with the default settings of the authors' published model: Cp(lambda) of Dai et al. (2016) at zero pitch, optimal
# tip speed ratio bounded by the rotor-speed limits rMin = 188.8 D^-0.7081 and rMax = 793.7 D^-0.8504 rpm,
# conversion efficiency 0.99 x 0.986 x 0.97 x 0.97, rated-power limit, rotor-equivalent wind speed with shear
# exponent 0.15, Gaussian turbulence smoothing with sigma = TI v (here the measured TI of each record), cut-in 3 m/s
# and cut-out 25 m/s. Only the rated power, rotor diameter and hub height of the target turbine enter the curve.
def _sd_cp_dai(tsr):
    c1, c2, c6, c7, c10 = 0.22, 120.0, 5.0, 12.5, 0.035
    tsr = np.maximum(1e-4, tsr)
    li = 1.0 / (1.0 / tsr - c10)
    return np.maximum(0.0, c1 * (c2 / li - c6) * np.exp(-c7 / li))


def _sd_raw_curve(d_rot, p_nom_kw, z_hub, shear=0.15):
    r = d_rot / 2.0
    vtip_min = 188.8 * d_rot ** (-0.7081) * 2 * np.pi * r / 60.0
    vtip_max = 793.7 * d_rot ** (-0.8504) * 2 * np.pi * r / 60.0
    grid = np.arange(0.0, 12.0, 0.001)
    cpg = _sd_cp_dai(grid)
    tsr_opt = grid[cpg == cpg.max()].mean()
    eff = (1 - 0.01) * (1 - 0.014) * (1 - 0.03) * (1 - 0.03)
    n = 2000
    dz = d_rot / n
    zi = z_hub + np.linspace(-r + dz / 2, r - dz / 2, n)
    seg = 2 * np.sqrt(np.maximum(r ** 2 - (zi - z_hub) ** 2, 0.0)) * dz
    k_rews = (np.sum(seg / seg.sum() * (zi / z_hub) ** (3 * shear))) ** (1.0 / 3.0)
    v = np.arange(0.0, 40.0, 0.01)
    vtip = np.minimum(vtip_max, np.maximum(vtip_min, tsr_opt * v))
    tsr = np.where(v > 0, vtip / np.maximum(v, 1e-9), 0.0)
    cp0 = np.maximum(0.0, eff * _sd_cp_dai(tsr))
    pin = 0.5 * 1.225 * np.pi * r ** 2 * v ** 3 / 1000.0
    pu = np.where(pin > 0, cp0 * pin, 0.0) / p_nom_kw
    p = np.minimum(pu, 1.0)
    return v, p, k_rews, pu


def fit_sd_spec(fit, cal, seed):
    """No fitting: the curve follows from the specification of the turbine in each record. The split-conformal
    band width comes from the calibration records, as for the other deterministic baselines."""
    xg, wg = np.polynomial.hermite.hermgauss(11)
    cache = {}

    def pred_fn(df, gamma=1.0):
        out = np.zeros(len(df))
        key_cols = (df['rotor_d'].round(3).astype(str) + '|' + df['rated_kw'].round(3).astype(str) + '|' +
                    df['hub_h'].round(3).astype(str)).values
        for key in np.unique(key_cols):
            if key not in cache:
                d_rot, p_nom, z_hub = map(float, key.split('|'))
                cache[key] = _sd_raw_curve(d_rot, p_nom, z_hub)
            v, p, k, pu = cache[key]
            sel = key_cols == key
            u = k * np.maximum(df['ws_n'].values[sel], 0.0)
            sig = np.maximum(df['ti'].values[sel], 0.0) * u
            pts = u[:, None] + np.sqrt(2.0) * sig[:, None] * xg[None, :]
            if gamma == 1.0:
                pw = np.interp(pts, v, p, left=0.0, right=1.0)
            else:   # power coefficient scaled by gamma (CpMax scaling of the parametric model)
                pw = np.minimum(1.0, gamma * np.interp(pts, v, pu, left=0.0, right=pu[-1]))
            pt = (pw * wg[None, :]).sum(1) / np.sqrt(np.pi)
            pt[(u < 3.0) | (u > 25.0)] = 0.0
            out[sel] = pt
        return out
    return _with_gamma(_abs_conf(pred_fn, cal), lambda df, g: pred_fn(df, g))


PHYS_REFS = {'Cp-Bins': fit_cp_bins, 'Cp-Spline': fit_cp_spline, 'Cp-GBDT': fit_cp_gbdt, 'SD-Spec': fit_sd_spec}

BASELINES = {
    'IEC-Bin': fit_iec_bin,
    'Poly': fit_poly,
    'Logistic5': fit_logistic,
    'WeibullCDF': fit_weibull,
    'kNN': fit_knn,
    'SVR': _sk(lambda s: SVR(C=1.0, epsilon=0.01, gamma='scale'), nmax=2500),
    'GPR': fit_gpr,
    'RF': _sk(lambda s: RandomForestRegressor(100, min_samples_leaf=5, n_jobs=1, random_state=s), scale=False),
    'ExtraTrees': _sk(lambda s: ExtraTreesRegressor(100, min_samples_leaf=5, n_jobs=1, random_state=s), scale=False),
    'XGBoost': _sk(lambda s: _xgb(s), scale=False),
    'LightGBM': _sk(lambda s: _lgb(s), scale=False),
    'CatBoost': _sk(lambda s: cb.CatBoostRegressor(iterations=500, depth=6, learning_rate=0.05, thread_count=1,
                                                   random_seed=s, verbose=0), scale=False),
    'XGB-Mono': _sk(lambda s: _xgb(s, mono=tuple([1] + [0] * (len(RAW_FEATS) - 1))), scale=False),
    'MLP': _sk(lambda s: MLPRegressor(hidden_layer_sizes=(64, 64), learning_rate_init=1e-3, max_iter=300, early_stopping=True,
                                      random_state=s)),
    'SplineGAM': fit_gam,
    'LGBM-Quantile': fit_lgb_quantile,
    'QRF': fit_qrf,
    'TabPFN-v2': fit_tabpfn,
    'LSTM-hist': fit_lstm,
    'XGB+phys': _sk(lambda s: _xgb(s), feats=RAW_FEATS + PHYS_EXTRA, scale=False),
    'LGBM+phys': _sk(lambda s: _lgb(s), feats=RAW_FEATS + PHYS_EXTRA, scale=False),
}
