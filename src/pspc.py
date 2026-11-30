"""PSPC: Physics-Structured Probabilistic Power Curve.

Options used by the additional studies (inactive by default):
  * knot spacing ('knot_h') and Gauss-Hermite order ('gh_n') are configurable (sensitivity study);
  * an apparent-Cp scale gamma (log_gamma = 0 -> factor 1, not trained in fit) used only by adapt() (recalibration at a new farm);
  * predict_levels() returns split-conformal bands at several nominal levels from the stored scores.

Mean model
  1. IEC 61400-12-1 density normalisation  v_n = v (rho/rho0)^(1/3)
  2. zero-turbulence curve  P0(v) = min(P_r, 1/2 rho0 A Cp(v) v^3), Cp(v) piecewise-linear in log-Cp knots,
     hard Betz clamp, monotone-P0 penalty, smoothness penalty
  3. cut-in / grid-connection state pi(v) = sigmoid((v - c)/w); cut-out on the 10-min mean
  4. turbulence smoothing (Albers / IEC Annex M):  mu_phys = pi(v_n) E_z[P0(v_n + kappa TI v_n z)]
  5. bounded GBDT residual on non-dimensional covariates, applied only to farms seen in training
Variance model (error-in-variables propagation) s^2 = (d mu_phys/d v_n)^2 (a + b TI v_n)^2 + c^2,
fitted by Gaussian NLL on calibration half A, normalised split-conformal on half B.
"""
import numpy as np
import torch
import lightgbm as lgb
from scipy.optimize import minimize
from common import RHO0, conf_q, ALPHA

BETZ = 16.0 / 27.0
V_CUTOUT = 25.0

DEFAULT_CFG = dict(dens=True, ticonv=True, shape=True, nondim=True, resid=True, bounded=True,
                   lam1=1e-3, lam2=3e-2, lam_mono=10.0, lam_kappa=1e-3, cutin=True, resid_new_site=False, huber=0.05, B=0.10, supp_scale=0.05,
                   knot_h=0.5, gh_n=11, ci_wspan=1.5, temp_supp=False, temp_scale=2.0,
                   recal_prior=0.3, recal_var=True, var_floor=0.005,
                   resid_feats=('u', 'ti', 'sin_dir', 'cos_dir', 'temp', 'yaw_err', 'mu_phys'),
                   lgb_params=dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=40,
                                   reg_lambda=1.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.9,
                                   verbose=-1, n_jobs=1))
PAPER_CFG = dict(ci_wspan=0.45)   # configuration of PSPC reported in the paper (narrow cut-in bound)


def make_knots(h):
    return np.arange(1.0, 20.0001, h)


def _gh(n):
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return torch.tensor(x, dtype=torch.float64), torch.tensor(w / w.sum(), dtype=torch.float64)


def _interp_knots(knots, vals, v):
    """piecewise-linear interpolation of knot values (torch) at speeds v (torch), clamped at the ends."""
    h = knots[1] - knots[0]
    pos = (v - knots[0]) / h
    pos = torch.clamp(pos, 0.0, len(knots) - 1 - 1e-9)
    i0 = torch.floor(pos).long()
    fr = pos - i0
    return vals[i0] * (1 - fr) + vals[i0 + 1] * fr


class PhysCurve:
    def __init__(self, cfg, area_ref, prated_ref):
        self.cfg = cfg
        self.knots = make_knots(cfg.get('knot_h', 0.5))
        self.gh_x, self.gh_w = _gh(cfg.get('gh_n', 11))
        K = len(self.knots)
        KN = self.knots
        # initialise strictly below the rated cap so that every knot receives data gradient
        g_full = 0.5 * RHO0 * area_ref * 0.42 * KN ** 3 / prated_ref
        if cfg['nondim']:
            init_cp = 0.42 * np.minimum(1.0, 0.85 / g_full)
            init_cp[KN < 3.0] = 0.05
            th = np.log(init_cp)  # log-Cp knots (smoothness acts on multiplicative Cp changes)
        else:
            # direct per-unit power curve parameterisation (ablation "no non-dimensionalisation")
            init_p = np.clip(np.minimum(g_full, 0.85), 1e-3, 0.999)
            init_p[KN < 3.0] = 1e-3
            th = np.log(init_p) - np.log1p(-init_p) if cfg['shape'] else init_p
        self.theta = torch.tensor(th, dtype=torch.float64, requires_grad=True)
        self.kraw = torch.tensor([np.log(0.75 / 1.75) - np.log1p(-0.75 / 1.75)], dtype=torch.float64,
                                 requires_grad=True)
        # cut-in / grid-connection state: pi(v) = sigmoid((v - c)/w), c in [1.5, 5.5], w in [0.05, 0.05+ci_wspan]
        self.ci_raw = torch.tensor([0.0, -0.7], dtype=torch.float64, requires_grad=True)
        # apparent-Cp scale for few-shot recalibration at a new farm (fixed at 1 during fit)
        self.log_gamma = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        self.ti_const = None

    def _use_gamma(self):
        return getattr(self, '_adapting', False) or self.log_gamma.detach().abs().item() > 0

    def cutin(self, v):
        if not self.cfg.get('cutin', True):
            return torch.ones_like(v)
        c = 3.5 + 2.0 * torch.tanh(self.ci_raw[0])
        w = 0.05 + self.cfg.get('ci_wspan', 1.5) * torch.sigmoid(self.ci_raw[1])
        return torch.sigmoid((v - c) / w)

    def kappa(self):
        return 0.25 + 1.75 * torch.sigmoid(self.kraw)

    def knot_values(self):
        c = self.cfg
        if c['nondim']:
            # hard Betz clamp on log-Cp
            return torch.clamp(torch.exp(self.theta), max=BETZ) if c['shape'] else torch.exp(self.theta)
        return torch.sigmoid(self.theta) if c['shape'] else self.theta

    def p0(self, v, area, prated_w):
        """zero-turbulence per-unit power at speed v (torch)."""
        kv = self.knot_values()
        vv = torch.clamp(v, min=0.0)
        if self.cfg['nondim']:
            v_id = getattr(self, 'v_id', None)
            cp = _interp_knots(self.knots, kv, torch.clamp(vv, max=v_id) if v_id is not None else vv)
            if self._use_gamma():
                cp = cp * torch.exp(self.log_gamma[0])
                if self.cfg['shape']:
                    cp = torch.clamp(cp, max=BETZ)
            p = 0.5 * RHO0 * area * cp * vv ** 3 / prated_w
            p = torch.minimum(p, torch.ones_like(p))
        else:
            p = _interp_knots(self.knots, kv, vv)
            if self._use_gamma():
                p = p * torch.exp(self.log_gamma[0])
            p = torch.where(vv < self.knots[0], p * (vv / self.knots[0]) ** 3, p)
            if self.cfg['shape']:
                p = torch.minimum(p, torch.ones_like(p))
        p = torch.where(v <= 0, torch.zeros_like(p), p)
        return p

    def mean(self, vn, sig, area, prated_w):
        # cut-out is a 10-min-mean controller decision (not applied to instantaneous gusts inside the convolution)
        state = self.cutin(vn) * (vn < V_CUTOUT).double()
        if not self.cfg['ticonv']:
            return state * self.p0(vn, area, prated_w)
        s = self.kappa() * sig
        vz = vn[:, None] + s[:, None] * self.gh_x[None, :]
        return state * (self.p0(vz, area[:, None], prated_w[:, None]) * self.gh_w[None, :]).sum(1)

    def penalty(self, area_ref, prated_ref):
        c = self.cfg
        th = self.theta
        pen = c['lam2'] * torch.sum((th[2:] - 2 * th[1:-1] + th[:-2]) ** 2) + c['lam1'] * torch.sum((th[1:] - th[:-1]) ** 2)
        if c['ticonv']:
            pen = pen + c.get('lam_kappa', 0.0) * (self.kappa()[0] - 1.0) ** 2
        if c['shape']:
            vk = torch.tensor(self.knots, dtype=torch.float64)
            pk = self.p0(vk, torch.full_like(vk, area_ref), torch.full_like(vk, prated_ref))
            pen = pen + c['lam_mono'] * torch.sum(torch.relu(pk[:-1] - pk[1:]) ** 2)
        return pen


def _t(x):
    return torch.tensor(np.asarray(x, dtype=np.float64))


class PSPC:
    name = 'PSPC'

    def __init__(self, cfg=None, seed=0):
        self.cfg = dict(DEFAULT_CFG)
        if cfg:
            self.cfg.update(cfg)
        self.seed = seed

    # ------------- helpers -------------
    def _speed(self, df):
        return df['ws_n'].values if self.cfg['dens'] else df['ws'].values

    def _sig(self, df, v):
        if 'ti' in df and np.isfinite(df['ti'].values).all():
            return df['ti'].values * v
        return 0.1 * v

    def _phys(self, df, grad=False):
        v = self._speed(df)
        sig = self._sig(df, v)
        area = df['area'].values
        pr = df['rated_kw'].values * 1000.0
        with torch.set_grad_enabled(grad):
            mu = self.curve.mean(_t(v), _t(sig), _t(area), _t(pr))
        return mu

    def _vrated(self, area, prated_w):
        vg = torch.linspace(2.0, 24.0, 881, dtype=torch.float64)
        with torch.no_grad():
            p = self.curve.p0(vg, torch.full_like(vg, area), torch.full_like(vg, prated_w)).numpy()
        idx = np.where(p >= 0.995)[0]
        return float(vg[idx[0]]) if len(idx) else 24.0

    def _resid_X(self, df, mu_phys):
        v = self._speed(df)
        vr = np.array([self._vr_cache[(a, p)] for a, p in zip(df['area'].values, df['rated_kw'].values)])
        feats = {'u': v / vr, 'mu_phys': mu_phys}
        cols = []
        for f in self.cfg['resid_feats']:
            cols.append(feats[f] if f in feats else df[f].values)
        return np.column_stack(cols), v / vr

    def _ensure_vr(self, df):
        for a, p in set(zip(df['area'].values, df['rated_kw'].values)):
            if (a, p) not in self._vr_cache:
                self._vr_cache[(a, p)] = self._vrated(a, p * 1000.0)

    def _nll_fit(self, dA, sA, rA):
        def nll(lp):
            a, b, cc = np.exp(lp)
            s2 = (dA * (a + b * sA)) ** 2 + cc ** 2
            return 0.5 * np.mean(np.log(s2) + rA ** 2 / s2)
        r0 = minimize(nll, np.log([0.3, 0.5, 0.01]), method='Nelder-Mead', options=dict(maxiter=600, xatol=1e-4, fatol=1e-7))
        return np.exp(r0.x)

    # ------------- fit -------------
    def fit(self, fit_df, cal_df):
        torch.manual_seed(self.seed)
        c = self.cfg
        y = _t(fit_df['y'].values)
        v = _t(self._speed(fit_df))
        sig = _t(self._sig(fit_df, self._speed(fit_df)))
        area = _t(fit_df['area'].values)
        pr = _t(fit_df['rated_kw'].values * 1000.0)
        a_ref, p_ref = float(fit_df['area'].iloc[0]), float(fit_df['rated_kw'].iloc[0] * 1000.0)
        self.curve = PhysCurve(c, a_ref, p_ref)
        params = [self.curve.theta] + ([self.curve.kraw] if c['ticonv'] else []) + ([self.curve.ci_raw] if c.get('cutin', True) else [])
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=400, tolerance_grad=1e-9, tolerance_change=1e-12,
                                history_size=50, line_search_fn='strong_wolfe')
        hub = torch.nn.HuberLoss(delta=c['huber'])

        def closure():
            opt.zero_grad()
            mu = self.curve.mean(v, sig, area, pr)
            loss = hub(mu, y) / 0.05 + self.curve.penalty(a_ref, p_ref)
            loss.backward()
            return loss
        opt.step(closure)
        self._vr_cache = {}
        self._ensure_vr(fit_df)
        mu_fit = self._phys(fit_df).numpy()
        # bounded residual on non-dimensional covariates
        self.res_model = None
        if c['resid']:
            X, u = self._resid_X(fit_df, mu_fit)
            self.u_lo, self.u_hi = np.quantile(u, 0.005), np.quantile(u, 0.995)
            self.t_lo, self.t_hi = np.quantile(fit_df['temp'].values, 0.005), np.quantile(fit_df['temp'].values, 0.995)
            params = dict(c['lgb_params']); params['random_state'] = self.seed
            self.res_model = lgb.LGBMRegressor(**params)
            self.res_model.fit(X, fit_df['y'].values - mu_fit)
        # variance model + conformal on the calibration set (half A: variance, half B: conformal)
        rng = np.random.default_rng(self.seed + 17)
        perm = rng.permutation(len(cal_df))
        hA, hB = cal_df.iloc[perm[: len(perm) // 2]], cal_df.iloc[perm[len(perm) // 2:]]
        muA, dA, sA = self._mean_and_deriv(hA)
        self.var_par = self._nll_fit(dA, sA, hA['y'].values - muA)
        muB, dB, sB = self._mean_and_deriv(hB)
        self.scores = np.sort(np.abs(hB['y'].values - muB) / self._sd(dB, sB))
        self.qhat = conf_q(self.scores, ALPHA)
        self.qreg = self._region_q(hB, np.abs(hB['y'].values - muB) / self._sd(dB, sB), self.qhat)
        # residual is site-specific: a new farm gets the physics-only mean with its own calibration
        self.train_farms = set(fit_df['farm'].unique())
        self.var_par_phys, self.qhat_phys, self.scores_phys = self.var_par, self.qhat, self.scores
        if self.res_model is not None:
            rm, self.res_model = self.res_model, None
            muA, dA, sA = self._mean_and_deriv(hA)
            self.var_par_phys = self._nll_fit(dA, sA, hA['y'].values - muA)
            vp, self.var_par = self.var_par, self.var_par_phys
            muB, dB, sB = self._mean_and_deriv(hB)
            self.scores_phys = np.sort(np.abs(hB['y'].values - muB) / self._sd(dB, sB))
            self.qhat_phys = conf_q(self.scores_phys, ALPHA)
            self.qreg_phys = self._region_q(hB, np.abs(hB['y'].values - muB) / self._sd(dB, sB), self.qhat_phys)
            self.var_par, self.res_model = vp, rm
        else:
            self.qreg_phys = self.qreg
        return self

    # ------------- conformal quantile per operating region (variant 'mondrian') -------------
    REGION_EDGES = (4.0, 9.0, 12.0)

    def _region(self, df):
        return np.digitize(df['ws_n'].values, self.REGION_EDGES)

    def _region_q(self, df, sc, q_all, n_min=30):
        reg = self._region(df)
        return np.array([conf_q(np.sort(sc[reg == k]), ALPHA) if (reg == k).sum() >= n_min else q_all for k in range(4)])

    # ------------- few-shot recalibration at a new farm -------------
    def adapt(self, fit_t, cal_t):
        """Refit only the apparent-Cp scale gamma and the TI scale kappa on target records (physics mean; the
        residual is off at a new farm), with a Gaussian prior that pulls log gamma towards 0 and log kappa towards its
        source value and whose weight is recal_prior divided by the number of days that fit_t spans (at least 0.25).
        Then refit the three variance parameters on fit_t (constant term at least var_floor) and recompute the
        physics-only split-conformal quantile on cal_t."""
        c = self.cfg
        cur = self.curve
        cur._adapting = True
        y = _t(fit_t['y'].values)
        v = _t(self._speed(fit_t))
        sig = _t(self._sig(fit_t, self._speed(fit_t)))
        area = _t(fit_t['area'].values)
        pr = _t(fit_t['rated_kw'].values * 1000.0)
        th0, ci0 = cur.theta.detach().clone(), cur.ci_raw.detach().clone()
        log_k_src = float(np.log(cur.kappa().item()))
        span = (fit_t['time'].max() - fit_t['time'].min()).total_seconds() / 86400.0 if 'time' in fit_t else 1.0
        lam = c.get('recal_prior', 0.0) / max(span, 0.25)
        params = [cur.log_gamma] + ([cur.kraw] if c['ticonv'] else [])
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=200, tolerance_grad=1e-9, tolerance_change=1e-12,
                                history_size=20, line_search_fn='strong_wolfe')
        hub = torch.nn.HuberLoss(delta=c['huber'])

        def closure():
            opt.zero_grad()
            mu = cur.mean(v, sig, area, pr)
            loss = hub(mu, y) / 0.05 + lam * cur.log_gamma[0] ** 2
            if c['ticonv']:
                loss = loss + c.get('lam_kappa', 0.0) * (cur.kappa()[0] - 1.0) ** 2
                loss = loss + lam * (torch.log(cur.kappa()[0]) - log_k_src) ** 2
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            cur.theta.copy_(th0); cur.ci_raw.copy_(ci0)
        self._vr_cache = {}
        rm, self.res_model = self.res_model, None
        vp, self.var_par = self.var_par, self.var_par_phys
        if c.get('recal_var', False):
            mu_f, d_f, s_f = self._mean_and_deriv(fit_t)
            a_, b_, c_ = self._nll_fit(d_f, s_f, fit_t['y'].values - mu_f)
            self.var_par_phys = np.array([a_, b_, max(c_, c.get('var_floor', 0.0))])
            self.var_par = self.var_par_phys
        mu_c, d_c, s_c = self._mean_and_deriv(cal_t)
        self.scores_phys = np.sort(np.abs(cal_t['y'].values - mu_c) / self._sd(d_c, s_c))
        self.qhat_phys = conf_q(self.scores_phys, ALPHA)
        self.qreg_phys = self._region_q(cal_t, np.abs(cal_t['y'].values - mu_c) / self._sd(d_c, s_c), self.qhat_phys)
        self.var_par, self.res_model = vp, rm
        return self

    def _sd(self, d, s):
        a, b, cc = self.var_par
        return np.sqrt((d * (a + b * s)) ** 2 + cc ** 2)

    def _mean_and_deriv(self, df):
        v = self._speed(df)
        sig_base = self._sig(df, v)
        mu_phys = self._phys(df).numpy()
        h = 0.05
        d1 = df.copy()
        if self.cfg['dens']:
            d1['ws_n'] = d1['ws_n'] + h
        else:
            d1['ws'] = d1['ws'] + h
        # keep sigma fixed when differentiating w.r.t. speed
        if 'ti' in d1:
            d1['ti'] = sig_base / np.maximum(self._speed(d1), 1e-6)
        deriv = (self._phys(d1).numpy() - mu_phys) / h
        mu = self._final_mean(df, mu_phys)
        return mu, np.abs(deriv), sig_base

    def _final_mean(self, df, mu_phys):
        if self.res_model is None:
            return mu_phys
        self._ensure_vr(df)
        X, u = self._resid_X(df, mu_phys)
        g = self.res_model.predict(X)
        if self.cfg['bounded']:
            B = self.cfg['B']
            dist = np.maximum(0.0, np.maximum(u - self.u_hi, self.u_lo - u))
            w = np.exp(-(dist / self.cfg['supp_scale']) ** 2)
            if self.cfg.get('temp_supp', False):
                T = df['temp'].values
                dT = np.maximum(0.0, np.maximum(T - self.t_hi, self.t_lo - T))
                w = w * np.exp(-(dT / self.cfg['temp_scale']) ** 2)
            g = B * np.tanh(g / B) * w
        return mu_phys + g

    def _core(self, df):
        """mean, predictive scale and new-farm mask (new farms: physics-only mean and physics calibration)."""
        if not hasattr(self, '_vr_cache'):
            self._vr_cache = {}
        mu, d, s = self._mean_and_deriv(df)
        sd = self._sd(d, s)
        new = ~df['farm'].isin(self.train_farms).values
        if new.any() and self.res_model is not None and not self.cfg['resid_new_site']:
            rm, self.res_model = self.res_model, None
            vp, self.var_par = self.var_par, self.var_par_phys
            sub = df[new]
            m2, d2, s2 = self._mean_and_deriv(sub)
            mu[new], sd[new] = m2, self._sd(d2, s2)
            self.res_model, self.var_par = rm, vp
        elif new.any() and self.res_model is None:
            vp, self.var_par = self.var_par, self.var_par_phys
            sub = df[new]
            m2, d2, s2 = self._mean_and_deriv(sub)
            mu[new], sd[new] = m2, self._sd(d2, s2)
            self.var_par = vp
        use_phys = new & (not self.cfg['resid_new_site'] or self.res_model is None)
        return mu, sd, use_phys

    def predict(self, df):
        mu, sd, newp = self._core(df)
        if self.cfg.get('mondrian', False):
            reg = self._region(df)
            q = np.where(newp, self.qreg_phys[reg], self.qreg[reg])
        else:
            q = np.where(newp, self.qhat_phys, self.qhat)
        self._last = (mu, sd, newp)
        return mu, mu - q * sd, mu + q * sd

    def levels(self, df, alphas, cached=True):
        mu, sd, newp = self._last if cached and hasattr(self, '_last') else self._core(df)
        out = []
        for a in alphas:
            q = np.where(newp, conf_q(self.scores_phys, a), conf_q(self.scores, a))
            out.append((mu - q * sd, mu + q * sd))
        return out

    # ------------- residual diagnostics -------------
    def resid_diag(self, df):
        """Size of the site correction on df (a farm seen in training): quantiles of |correction|, share of records
        near the bound, share of the physics-model error variance removed, and mean correction per 30-degree
        wind-direction sector."""
        if self.res_model is None or not df['farm'].isin(self.train_farms).all():
            return None
        if not hasattr(self, '_vr_cache'):
            self._vr_cache = {}
        mu_phys = self._phys(df).numpy()
        mu = self._final_mean(df, mu_phys)
        corr = mu - mu_phys
        y = df['y'].values
        B = self.cfg['B']
        sec = (np.floor(((df['wdir'].values % 360.0)) / 30.0)).astype(int) if 'wdir' in df else np.zeros(len(y), int)
        out = {'abs_q50': float(np.quantile(np.abs(corr), 0.5)), 'abs_q90': float(np.quantile(np.abs(corr), 0.9)),
               'abs_q99': float(np.quantile(np.abs(corr), 0.99)), 'frac_near_bound': float(np.mean(np.abs(corr) > 0.9 * B)),
               'mse_phys': float(np.mean((y - mu_phys) ** 2)), 'mse_full': float(np.mean((y - mu) ** 2)),
               'sector_mean': [float(corr[sec == k].mean()) if (sec == k).sum() >= 20 else None for k in range(12)],
               'sector_n': [int((sec == k).sum()) for k in range(12)]}
        return out

    # ------------- reporting -------------
    def learned_params(self, area, prated_w):
        kv = self.curve.knot_values().detach().numpy()
        ci = self.curve.ci_raw.detach().numpy()
        KN = self.curve.knots
        out = {'kappa': float(self.curve.kappa().item()) if self.cfg['ticonv'] else None,
               'cutin_c': float(3.5 + 2.0 * np.tanh(ci[0])), 'cutin_w': float(0.05 + self.cfg.get('ci_wspan', 1.5) / (1 + np.exp(-ci[1]))),
               'gamma': float(np.exp(self.curve.log_gamma.item())),
               'var_par': [float(x) for x in self.var_par], 'qhat': float(self.qhat)}
        if self.cfg['nondim']:
            vk = torch.tensor(KN, dtype=torch.float64)
            with torch.no_grad():
                pk = self.curve.p0(vk, torch.full_like(vk, area), torch.full_like(vk, prated_w)).numpy()
            mask = pk < 0.98
            out['cp_knots'] = [float(x) for x in kv]
            out['cp_max_below_rated'] = float(kv[mask].max()) if mask.any() else None
            out['v_at_cp_max'] = float(KN[mask][np.argmax(kv[mask])]) if mask.any() else None
            out['v_rated'] = self._vrated(area, prated_w)
        return out
