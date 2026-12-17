from __future__ import annotations
import itertools, math, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats, signal

from config import imu_file

FS_IMU, FS_FP, FS, G = 500.0, 1000.0, 100.0, 9.81
PRIMARY_L = 1.18                 # frontal-plane pendulum length (m): 1.34 x trochanteric height (Hof et al. 2005), trochanteric height = 0.53 x sample mean stature (1.66 m)
L_SENS = [0.90, 1.00, 1.18, 1.30]
HI = (0.5, 2.0)                  # primary band (Hz)
BROAD = (0.15, 2.0)              # sensitivity band (Hz)
EPOCH = (0.25, 20.25)            # analysis epoch (s)
INCLUDED = [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14]
CORRUPT_FP = {(3, 19)}
MASS_FLAG_PCT = 5.0              # primary exclusion: trial force-derived mass vs the participant's bilateral baseline
MASS_SENS_PCT = 3.0              # stricter sensitivity threshold
TASK_ORDER = ['bilateral', 'tandem', 'onefoot']
COND_ORDER = ['bilateral', 'tandemR', 'tandemL', 'onefootR', 'onefootL']
AXES = ['yaw', 'roll', 'pitch']
CANON = ['Frame', 'SubFrame', 'OR_Fx', 'OR_Fy', 'OR_Fz', 'OR_Mx', 'OR_My', 'OR_Mz', 'OR_Cx', 'OR_Cy', 'OR_Cz',
         'A1_Fx', 'A1_Fy', 'A1_Fz', 'A1_Mx', 'A1_My', 'A1_Mz', 'A1_Cx', 'A1_Cy', 'A1_Cz',
         'A4_Fx', 'A4_Fy', 'A4_Fz', 'A4_Mx', 'A4_My', 'A4_Mz', 'A4_Cx', 'A4_Cy', 'A4_Cz']
IMU_SPECS = {   # 'imu' = condition key used for the IMU file name (config.IMU_PATTERNS)
    'bilateral': {'trials': [6, 7, 8], 'base': 'bilateral', 'side': 'none', 'imu': 'quiet'},
    'tandemR': {'trials': [12, 13, 14], 'base': 'tandem', 'side': 'R', 'imu': 'tandem_right'},
    'tandemL': {'trials': [15, 16, 17], 'base': 'tandem', 'side': 'L', 'imu': 'tandem_left'},
    'onefootR': {'trials': [18, 19, 20], 'base': 'onefoot', 'side': 'R', 'imu': 'onefoot_right'},
    'onefootL': {'trials': [21, 22, 23], 'base': 'onefoot', 'side': 'L', 'imu': 'onefoot_left'},
}


# ============================================================================ signal helpers
def rms(x):
    x = np.asarray(x, float); return float(np.sqrt(np.mean(x * x)))


def bp(x, lo, hi, fs=FS, order=2):
    b, a = signal.butter(order, [lo / (fs / 2), hi / (fs / 2)], btype='band'); return signal.filtfilt(b, a, np.asarray(x, float))


def lp(x, fs, hi=10.0, order=4):
    b, a = signal.butter(order, hi / (fs / 2), btype='low'); return signal.filtfilt(b, a, np.asarray(x, float))


def to100(x, raw_fs):
    q = 5 if raw_fs == FS_IMU else 10
    return signal.resample_poly(np.asarray(x, float), 1, q)


def epoch(x):
    i0, i1 = int(round(EPOCH[0] * FS)), int(round(EPOCH[1] * FS))
    if len(x) < i1: raise ValueError(f'record too short: {len(x)} < {i1}')
    return x[i0:i1]


def read_fp(path):
    with open(path, encoding='utf-8-sig') as fh: first = fh.readline().strip()
    df = pd.read_csv(path) if first.startswith('Frame') else pd.read_csv(path, skiprows=5, header=None, encoding='utf-8-sig')
    df.columns = CANON[:df.shape[1]]; return df


def fp_signals(fp_dir, par, tr):
    """Mediolateral CoP, ML force acting on the body, vertical force and force-derived mass for one trial."""
    p = Path(fp_dir) / f'Par {par}' / f'Trial{tr:02d}.csv'
    if not p.exists(): return None
    fp = read_fp(p)
    if len(fp) < int(EPOCH[1] * FS_FP) + 50: return None
    if tr in (6, 7, 8):   # bilateral stance: two plates
        fz1, fz4 = fp.A1_Fz.to_numpy(float), fp.A4_Fz.to_numpy(float)
        Fz = fz1 + fz4; Fy = -(fp.A1_Fy.to_numpy(float) + fp.A4_Fy.to_numpy(float))
        den = Fz.copy(); den[np.abs(den) < 1e-9] = np.nan
        cop = (fz1 * fp.A1_Cy.to_numpy(float) + fz4 * fp.A4_Cy.to_numpy(float)) / den
    else:
        Fz = fp.A1_Fz.to_numpy(float); Fy = -fp.A1_Fy.to_numpy(float); cop = fp.A1_Cy.to_numpy(float)
    if not np.isfinite(cop).all(): cop = pd.Series(cop).interpolate(limit_direction='both').to_numpy()
    return dict(Fz=Fz, Fy=Fy, cop_ml=cop, mass_fp=float(abs(np.nanmean(Fz)) / G))


def com_from_cop(cop, L):
    n = len(cop); F = np.fft.rfft(cop); fr = np.fft.rfftfreq(n, 1 / FS)
    return np.fft.irfft(F / (1 + (2 * np.pi * fr) ** 2 * L / G), n=n)


def mechanism(sig, mass, L=PRIMARY_L):
    """Hof M1/M2 decomposition (mm) within the analysis epoch."""
    cop = epoch(to100(lp(sig['cop_ml'], FS_FP), FS_FP)); cop = cop - cop.mean()
    fy = epoch(to100(lp(sig['Fy'], FS_FP), FS_FP))
    com = com_from_cop(cop, L); m1 = com - cop
    total = (L / G) * (fy / mass * 1000.0); m2 = total - m1
    out = {'cop': cop}
    for lbl, (lo, hi) in {'high': HI, 'broad': BROAD}.items():
        out[f'm1_{lbl}'] = rms(bp(m1, lo, hi)); out[f'm2_{lbl}'] = rms(bp(m2, lo, hi)); out[f'total_{lbl}'] = rms(bp(total, lo, hi))
        cb = bp(cop, lo, hi)
        out[f'cop_rms_{lbl}'] = rms(cb); out[f'cop_vel_{lbl}'] = float(np.mean(np.abs(np.gradient(cb, 1 / FS))))
    return out


# ============================================================================ statistics
def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0.
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(1., run)
    return adj


def boot_ci(x, nboot=10000, seed=2027):
    rng = np.random.default_rng(seed); x = np.asarray(x, float)
    return tuple(np.quantile(np.mean(rng.choice(x, size=(nboot, len(x)), replace=True), axis=1), [.025, .975]))


def cluster_ols(df, y, xs, cluster='par'):
    """OLS (no intercept; variables are standardised) with participant-clustered (CR1) standard errors."""
    d = df[[y, *xs, cluster]].dropna(); yv = d[y].to_numpy(float); X = np.column_stack([d[x].to_numpy(float) for x in xs])
    b = np.linalg.lstsq(X, yv, rcond=None)[0]; u = yv - X @ b; XtXi = np.linalg.pinv(X.T @ X)
    meat = np.zeros((X.shape[1],) * 2); gs = d[cluster].unique()
    for g in gs:
        ii = np.where(d[cluster].to_numpy() == g)[0]; meat += X[ii].T @ np.outer(u[ii], u[ii]) @ X[ii]
    Gc, N, k = len(gs), len(d), X.shape[1]; V = (Gc / (Gc - 1)) * ((N - 1) / (N - k)) * XtXi @ meat @ XtXi
    se = np.sqrt(np.diag(V)); dof = Gc - 1; t = b / se; crit = stats.t.ppf(.975, dof)
    return pd.DataFrame(dict(term=xs, beta=b, se=se, t=t, p=2 * stats.t.sf(np.abs(t), dof),
                             ci_low=b - crit * se, ci_high=b + crit * se, n=N, clusters=Gc))


def wild_boot_p(df, y, xs, focal, nrep=5000, seed=99):
    """Wild-cluster bootstrap (Rademacher weights, null imposed) p value for the focal term."""
    d = df[[y, *xs, 'par']].dropna(); Y = d[y].to_numpy(float); X = d[xs].to_numpy(float); g = d.par.to_numpy()
    t_obs = float(cluster_ols(d, y, xs).query('term==@focal').iloc[0].t)
    keep = [i for i, x in enumerate(xs) if x != focal]; Xr = X[:, keep]
    br = np.linalg.lstsq(Xr, Y, rcond=None)[0]; ur = Y - Xr @ br
    rng = np.random.default_rng(seed); gs = np.unique(g); ts = []
    for _ in range(nrep):
        w = dict(zip(gs, rng.choice([-1., 1.], size=len(gs))))
        db = d.copy(); db[y] = Xr @ br + ur * np.array([w[x] for x in g])
        ts.append(float(cluster_ols(db, y, xs).query('term==@focal').iloc[0].t))
    # a resample with all weights +1 reproduces the data, so ties are counted explicitly (tolerance for rounding)
    return float(np.mean(np.abs(np.array(ts)) >= abs(t_obs) * (1 - 1e-9))), t_obs


def within_z(df, cols, by=('par', 'condition')):
    """Centre within participant x condition, then scale by the pooled SD."""
    out = df.copy()
    for c in cols:
        w = out[c] - out.groupby(list(by))[c].transform('mean')
        out[c + '_wz'] = w / (w.std(ddof=0) + 1e-12)
    return out


def fit_predict(tr, te, y, f):
    Xt = np.column_stack([np.ones(len(tr))] + [tr[c].to_numpy(float) for c in f])
    b = np.linalg.lstsq(Xt, tr[y].to_numpy(float), rcond=None)[0]
    return np.column_stack([np.ones(len(te))] + [te[c].to_numpy(float) for c in f]) @ b


def r2(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def signflip_p(d):
    """Exact sign-flip permutation p value for a mean difference."""
    d = np.asarray(d, float); obs = abs(d.mean())
    null = np.array([abs(float(np.mean(d * np.asarray(s)))) for s in itertools.product((-1., 1.), repeat=len(d))])
    return float(np.mean(null >= obs - 1e-14))


def rm_interaction(arr, nperm=20000, seed=4096):
    """arr: (n_subj, n_cond, n_axis) -> axis x condition interaction on the log scale (F test and permutation)."""
    y = np.log(arr); n, a, b = y.shape

    def F(y):
        g = y.mean(); am = y.mean((0, 2)); bm = y.mean((0, 1)); abm = y.mean(0)
        sm = y.mean((1, 2)); sam = y.mean(2); sbm = y.mean(1)
        ss = n * np.sum((abm - am[:, None] - bm[None, :] + g) ** 2)
        pred = sam[:, :, None] + sbm[:, None, :] + abm[None, :, :] - sm[:, None, None] - am[None, :, None] - bm[None, None, :] + g
        d1 = (a - 1) * (b - 1); d2 = (n - 1) * d1
        return (ss / d1) / (np.sum((y - pred) ** 2) / d2), ss, np.sum((y - pred) ** 2), d1, d2
    f, ssab, sse, d1, d2 = F(y); rng = np.random.default_rng(seed); ex = 0
    for _ in range(nperm):
        yp = y.copy()
        for s in range(n):
            for c in range(a): yp[s, c] = yp[s, c, rng.permutation(b)]
        ex += F(yp)[0] >= f - 1e-12
    return dict(F=f, df1=d1, df2=d2, p=float(stats.f.sf(f, d1, d2)), p_perm=(ex + 1) / (nperm + 1),
                partial_eta2=float(ssab / (ssab + sse)), n=n)


# ============================================================================ trial features
def build(fp_dir, imu_dir, demo):
    mass = dict(zip(demo.par.astype(int), demo.mass_kg.astype(float)))
    rows = []
    for cond, spec in IMU_SPECS.items():
        df = pd.read_csv(imu_file(spec['imu'], imu_dir))
        pc = 'Participant' if 'Participant' in df.columns else 'participant'
        tc = 'Trial' if 'Trial' in df.columns else 'trial'
        df['pnum'] = (df[pc].astype(int) if pd.api.types.is_numeric_dtype(df[pc])
                      else df[pc].astype(str).str.extract(r'(\d+)')[0].astype(int))
        for par in INCLUDED:
            for tr in spec['trials']:
                g = df[(df.pnum == par) & (df[tc] == tr)].sort_values('time')
                r = dict(par=par, condition=cond, base=spec['base'], side=spec['side'], tr=tr, mass_demo=mass[par],
                         imu_n=len(g), imu_dur=float(g.time.iloc[-1] - g.time.iloc[0]) if len(g) else np.nan)
                if len(g) == 0: r['usable'] = False; r['reason'] = 'missing IMU'; rows.append(r); continue
                # C7 angular velocity, three axes
                for ch, ax in [('cervical_gyro_x', 'yaw'), ('cervical_gyro_z', 'roll'), ('cervical_gyro_y', 'pitch')]:
                    v = g[ch].to_numpy(float); v = v - np.median(v); v = epoch(to100(v, FS_IMU))
                    r[f'c7_{ax}_high'] = rms(bp(v, *HI)); r[f'c7_{ax}_broad'] = rms(bp(v, *BROAD))
                sig = None if (par, tr) in CORRUPT_FP else fp_signals(fp_dir, par, tr)
                if sig is None:
                    r['usable'] = False; r['reason'] = 'corrupt force plate' if (par, tr) in CORRUPT_FP else 'missing/short force plate'
                    rows.append(r); continue
                m = mechanism(sig, mass[par])
                r.update({k: v for k, v in m.items() if k != 'cop'})
                r['mass_fp'] = sig['mass_fp']
                r['mass_err_pct'] = 100 * (sig['mass_fp'] - mass[par]) / mass[par]
                r['usable'] = True; r['reason'] = ''
                rows.append(r)
    F = pd.DataFrame(rows)
    return add_mass_qc(F)


def add_mass_qc(F):
    """Mass check: each trial's force-derived mass vs that participant's median force-derived mass in bilateral
    stance (trials 6-8, both plates). A deviation beyond +/-5% means part of the body weight was not on the measuring
    plate(s), so CoP and GRF for that trial are invalid."""
    F = F.copy()
    base = F[F.usable & (F.base == 'bilateral')].groupby('par').mass_fp.median()
    F['mass_baseline_kg'] = F.par.map(base)
    F['mass_dev_pct'] = 100 * (F.mass_fp / F.mass_baseline_kg - 1)
    F['mass_qc_pass'] = F.usable & (F.mass_dev_pct.abs() <= MASS_FLAG_PCT)
    F['mass_qc_pass_strict'] = F.usable & (F.mass_dev_pct.abs() <= MASS_SENS_PCT)
    return F


def noise_floor(fp_dir, demo):
    """M2-equivalent instrument noise floor from the unloaded plate (AMTI4) during single-leg trials."""
    out = []
    for par in INCLUDED:
        for tr in (18, 20, 21, 22):
            p = Path(fp_dir) / f'Par {par}' / f'Trial{tr:02d}.csv'
            if not p.exists(): continue
            df = read_fp(p)
            if len(df) < int(EPOCH[1] * FS_FP) + 50: continue
            resid = float(abs(np.nanmean(df.A4_Fz.to_numpy(float))) / G)
            fy = epoch(to100(lp(-df.A4_Fy.to_numpy(float), FS_FP), FS_FP))
            out.append(dict(par=par, tr=tr, residual_mass_kg=resid, fy_noise_N=rms(bp(fy, *HI))))
    N = pd.DataFrame(out)
    N['m2_noise_mm'] = (PRIMARY_L / G) * (N.fy_noise_N / N.par.map(dict(zip(demo.par, demo.mass_kg)))) * 1000
    N['unloaded'] = N.residual_mass_kg < 1.0
    return N


# ============================================================================ analyses
def stance_effects(D, metrics):
    PM = D.groupby(['par', 'base'])[metrics].mean().reset_index()
    ts = []; pw = []
    for v in metrics:
        piv = PM.pivot(index='par', columns='base', values=v).reindex(columns=TASK_ORDER).dropna()
        fr = stats.friedmanchisquare(*[piv[c] for c in TASK_ORDER])
        ts.append(dict(metric=v, n=len(piv), friedman_chi2=fr.statistic, friedman_p=fr.pvalue,
                       **{f'{c}_{s}': (piv[c].mean() if s == 'mean' else piv[c].std(ddof=1)) for c in TASK_ORDER for s in ('mean', 'sd')}))
        rows = []; ps = []
        for a, b in [('bilateral', 'tandem'), ('tandem', 'onefoot'), ('bilateral', 'onefoot')]:
            d = piv[b] - piv[a]; w = stats.wilcoxon(d); lo, hi = boot_ci(d.to_numpy())
            rows.append(dict(metric=v, contrast=f'{b}-{a}', n=len(d), mean_difference=d.mean(), ci_low=lo, ci_high=hi,
                             wilcoxon_p=w.pvalue, cohen_dz=float(d.mean() / (d.std(ddof=1) + 1e-12)), n_positive=int((d > 0).sum())))
            ps.append(w.pvalue)
        for r, pa in zip(rows, holm(ps)): r['holm_p'] = pa; pw.append(r)
    return PM, pd.DataFrame(ts), pd.DataFrame(pw)


def coupling(Z):
    models = {
        'PRIMARY  M2 ~ C7roll + band-matched CoP RMS + CoP velocity':
            ('m2_high_wz', ['c7_roll_high_wz', 'cop_rms_high_wz', 'cop_vel_high_wz']),
        'SENS-A   M2 ~ C7roll (unadjusted)': ('m2_high_wz', ['c7_roll_high_wz']),
        'SENS-B   M2 ~ C7roll + broad-band CoP': ('m2_high_wz', ['c7_roll_high_wz', 'cop_rms_broad_wz', 'cop_vel_broad_wz']),
        'SENS-C   M2 ~ C7roll + M1 + band-matched CoP': ('m2_high_wz', ['c7_roll_high_wz', 'm1_high_wz', 'cop_rms_high_wz', 'cop_vel_high_wz']),
        'SPECIFICITY  M1 ~ C7roll (unadjusted)': ('m1_high_wz', ['c7_roll_high_wz']),
        'SPECIFICITY  M1 ~ C7roll + M2 (reciprocal)': ('m1_high_wz', ['c7_roll_high_wz', 'm2_high_wz']),
        'AXIS-JOINT  M2 ~ C7 roll+pitch+yaw + band-matched CoP':
            ('m2_high_wz', ['c7_roll_high_wz', 'c7_pitch_high_wz', 'c7_yaw_high_wz', 'cop_rms_high_wz', 'cop_vel_high_wz']),
        'AXIS-MARGINAL  M2 ~ C7pitch + band-matched CoP': ('m2_high_wz', ['c7_pitch_high_wz', 'cop_rms_high_wz', 'cop_vel_high_wz']),
        'AXIS-MARGINAL  M2 ~ C7yaw + band-matched CoP': ('m2_high_wz', ['c7_yaw_high_wz', 'cop_rms_high_wz', 'cop_vel_high_wz']),
    }
    out = []
    for name, (y, xs) in models.items():
        r = cluster_ols(Z, y, xs); r['model'] = name; r['outcome'] = y; out.append(r)
    return pd.concat(out, ignore_index=True)


def specificity(Z, nboot=10000, seed=5):
    """M2 versus M1: unadjusted standardised slopes on C7 roll and a participant-cluster bootstrap of their difference."""
    bM2 = cluster_ols(Z, 'm2_high_wz', ['c7_roll_high_wz']).iloc[0]
    bM1 = cluster_ols(Z, 'm1_high_wz', ['c7_roll_high_wz']).iloc[0]
    rng = np.random.default_rng(seed); pars = Z.par.unique(); diffs = []
    for _ in range(nboot):
        pick = rng.choice(pars, size=len(pars), replace=True)
        S = pd.concat([Z[Z.par == p].assign(par=f'{p}_{i}') for i, p in enumerate(pick)], ignore_index=True)
        x = S.c7_roll_high_wz.to_numpy()
        b2 = float(np.dot(x, S.m2_high_wz) / np.dot(x, x)); b1 = float(np.dot(x, S.m1_high_wz) / np.dot(x, x))
        diffs.append(b2 - b1)
    diffs = np.array(diffs); lo, hi = np.quantile(diffs, [.025, .975])
    return dict(beta_M2=bM2.beta, p_M2=bM2.p, beta_M1=bM1.beta, p_M1=bM1.p,
                difference=bM2.beta - bM1.beta, diff_ci_low=lo, diff_ci_high=hi,
                p_difference=float(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))))


def _loso_frame(D):
    CV = D.copy()
    for k, v in {'m2_high': 'm2', 'cop_rms_high': 'cop', 'cop_vel_high': 'copv', 'c7_roll_high': 'c7'}.items():
        CV['log_' + v] = np.log(CV[k] + 1e-6)
    CV['task_tandem'] = (CV.base == 'tandem').astype(float); CV['task_onefoot'] = (CV.base == 'onefoot').astype(float)
    return CV


def loso(D):
    """Leave-one-participant-out estimation of log M2 from stance, CoP and C7 roll."""
    CV = _loso_frame(D)
    models = {'task_only': ['task_tandem', 'task_onefoot'],
              'task_plus_cop': ['task_tandem', 'task_onefoot', 'log_cop', 'log_copv'],
              'task_plus_cop_plus_c7': ['task_tandem', 'task_onefoot', 'log_cop', 'log_copv', 'log_c7']}
    preds = []; mets = []
    for name, f in models.items():
        for p in sorted(CV.par.unique()):
            te = CV[CV.par == p]; pr = fit_predict(CV[CV.par != p], te, 'log_m2', f)
            for (_, r), v in zip(te.iterrows(), pr):
                preds.append(dict(model=name, par=int(r.par), condition=r.condition, base=r.base, tr=int(r.tr),
                                  observed_log_m2=float(r.log_m2), predicted_log_m2=float(v)))
        t = pd.DataFrame([x for x in preds if x['model'] == name])
        y = t.observed_log_m2.to_numpy(); q = t.predicted_log_m2.to_numpy()
        tc = t.copy(); tc['oc'] = tc.observed_log_m2 - tc.groupby('condition').observed_log_m2.transform('mean')
        tc['pc'] = tc.predicted_log_m2 - tc.groupby('condition').predicted_log_m2.transform('mean')
        mets.append(dict(model=name, n=len(t), r2=r2(y, q), r2_within_condition=r2(tc.oc, tc.pc),
                         rmse=float(np.sqrt(np.mean((y - q) ** 2))), mae=float(np.mean(np.abs(y - q)))))
    P = pd.DataFrame(preds); M = pd.DataFrame(mets)
    E = []
    for a, b in [('task_only', 'task_plus_cop'), ('task_plus_cop', 'task_plus_cop_plus_c7')]:
        m = P[P.model == a].merge(P[P.model == b], on=['par', 'condition', 'tr'], suffixes=('_a', '_b'))
        m['ea'] = abs(m.observed_log_m2_a - m.predicted_log_m2_a); m['eb'] = abs(m.observed_log_m2_b - m.predicted_log_m2_b)
        pe = m.groupby('par')[['ea', 'eb']].mean(); pe['improvement'] = pe.ea - pe.eb
        E.append(pe.reset_index().assign(step=f'{a} -> {b}', wilcoxon_p=stats.wilcoxon(pe.improvement).pvalue,
                                         n_improved=int((pe.improvement > 0).sum())))
    return P, M, pd.concat(E, ignore_index=True)


def loso_placebo(D, nrep=300, seed=3):
    """How much of the LOSO gain from C7 survives shuffling C7 within participant x condition, or across all trials."""
    CV = _loso_frame(D)
    B = ['task_tandem', 'task_onefoot', 'log_cop', 'log_copv']; A = B + ['log_c7']

    def mae(df, f):
        e = []
        for p in sorted(df.par.unique()):
            te = df[df.par == p]; e.append(np.abs(te.log_m2.values - fit_predict(df[df.par != p], te, 'log_m2', f)))
        return float(np.mean(np.concatenate(e)))
    base = mae(CV, B); obs = base - mae(CV, A); rng = np.random.default_rng(seed); g1 = []; g2 = []
    for _ in range(nrep):
        P = CV.copy(); P['log_c7'] = P.groupby(['par', 'condition']).log_c7.transform(lambda s: rng.permutation(s.values))
        g1.append(base - mae(P, A))
        Q = CV.copy(); Q['log_c7'] = rng.permutation(Q.log_c7.values); g2.append(base - mae(Q, A))
    g1 = np.array(g1); g2 = np.array(g2)
    return dict(observed_gain=obs, within_cell_shuffle_gain=float(g1.mean()), full_shuffle_gain=float(g2.mean()),
                pct_from_participant_level=float(100 * g1.mean() / obs),
                pct_from_trial_to_trial=float(100 * (obs - g1.mean()) / obs),
                p_vs_within_cell=float((np.sum(g1 >= obs) + 1) / (len(g1) + 1)))


def mechanism_share(D, Z):
    """C7 roll versus the relative use of M2: log(M2/M1) and M2/(M1+M2), and the stance effect on the share."""
    rows = []
    for out, lbl in [('log_m2_over_m1', 'log(M2/M1)'), ('m2_share', 'M2/(M1+M2)')]:
        for xs, mlab in [(['c7_roll_high_wz'], 'unadjusted'),
                         (['c7_roll_high_wz', 'cop_rms_high_wz', 'cop_vel_high_wz'], '+ band-matched CoP')]:
            r = cluster_ols(Z, out + '_wz', xs).iloc[0]
            rows.append(dict(outcome=lbl, model=mlab, term='c7_roll', beta=r.beta, ci_low=r.ci_low, ci_high=r.ci_high, p=r.p, n=int(r.n)))
    j = cluster_ols(Z, 'log_m2_over_m1_wz', ['c7_roll_high_wz', 'c7_pitch_high_wz', 'c7_yaw_high_wz', 'cop_rms_high_wz', 'cop_vel_high_wz'])
    for _, r in j[j.term.str.startswith('c7')].iterrows():
        rows.append(dict(outcome='log(M2/M1)', model='joint 3-axis + band-matched CoP', term=r.term.replace('_high_wz', ''),
                         beta=r.beta, ci_low=r.ci_low, ci_high=r.ci_high, p=r.p, n=int(r.n)))
    PM = D.groupby(['par', 'base'])[['m2_share', 'log_m2_over_m1']].mean().reset_index()
    st = []
    for v in ['m2_share', 'log_m2_over_m1']:
        piv = PM.pivot(index='par', columns='base', values=v).reindex(columns=TASK_ORDER).dropna()   # complete cases
        fr = stats.friedmanchisquare(*[piv[c] for c in TASK_ORDER]); ps = []; rr = []
        for a, b in [('bilateral', 'tandem'), ('tandem', 'onefoot'), ('bilateral', 'onefoot')]:
            d = piv[b] - piv[a]; w = stats.wilcoxon(d)
            rr.append(dict(metric=v, contrast=f'{b}-{a}', mean_difference=d.mean(), wilcoxon_p=w.pvalue,
                           n_positive=int((d > 0).sum()), n=len(d), friedman_p=fr.pvalue,
                           bilateral_mean=piv.bilateral.mean(), tandem_mean=piv.tandem.mean(), onefoot_mean=piv.onefoot.mean()))
            ps.append(w.pvalue)
        for r, pa in zip(rr, holm(ps)): r['holm_p'] = pa; st.append(r)
    return pd.DataFrame(rows), pd.DataFrame(st), PM


def c7_reorg(D):
    """C7 axis x stance interaction and relative-yaw contrasts."""
    PM = D.groupby(['par', 'base'])[[f'c7_{a}_high' for a in AXES]].mean().reset_index()
    arr = np.array([[[PM[(PM.par == p) & (PM.base == b)][f'c7_{a}_high'].iloc[0] for a in AXES] for b in TASK_ORDER] for p in INCLUDED])
    inter = rm_interaction(arr)
    PM['relyaw_log'] = np.log(PM.c7_yaw_high / np.sqrt(PM.c7_roll_high * PM.c7_pitch_high))
    PM['share_roll'] = PM.c7_roll_high / (PM.c7_yaw_high + PM.c7_roll_high + PM.c7_pitch_high)
    w = PM.pivot(index='par', columns='base', values='relyaw_log'); rows = []; ps = []; pe = []
    for a, b in [('tandem', 'bilateral'), ('onefoot', 'bilateral'), ('onefoot', 'tandem')]:
        d = (w[a] - w[b]).to_numpy(); n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n); crit = stats.t.ppf(.975, n - 1)
        rows.append(dict(metric='C7 relative yaw', contrast=f'{a}-{b}', n=n, estimate_log=m,
                         ratio=math.exp(m), ratio_ci_low=math.exp(m - crit * se), ratio_ci_high=math.exp(m + crit * se),
                         t=m / se, df=n - 1, p_raw=float(2 * stats.t.sf(abs(m / se), n - 1)), p_exact_signflip=signflip_p(d),
                         dz=m / d.std(ddof=1)))
        ps.append(rows[-1]['p_raw']); pe.append(rows[-1]['p_exact_signflip'])
    for r, a, b in zip(rows, holm(ps), holm(pe)): r['p_holm'] = a; r['p_exact_holm'] = b
    return PM, inter, pd.DataFrame(rows)


# ============================================================================ main
def main(fp_dir, imu_dir, out_dir, demo_path):
    fp_dir, imu_dir, out_dir = Path(fp_dir), Path(imu_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    demo = pd.read_csv(demo_path)
    F = build(fp_dir, imu_dir, demo); F.to_csv(out_dir / 'qc_trial_inventory.csv', index=False)
    NF = noise_floor(fp_dir, demo); NF.to_csv(out_dir / 'noise_floor.csv', index=False)
    _nf = NF[NF.unloaded]
    nf_mm = float(_nf.m2_noise_mm.median()); nf_lo, nf_hi = float(_nf.m2_noise_mm.quantile(.25)), float(_nf.m2_noise_mm.quantile(.75))

    D = F[F.mass_qc_pass].copy(); Ds = F[F.mass_qc_pass_strict].copy()
    D.to_csv(out_dir / 'analysis_trial_features.csv', index=False)
    qc = dict(force_plate_trials_present=int(F.usable.sum()) + 1,   # + the one corrupt recording
              usable_paired_trials=int(F.usable.sum()),
              excluded_corrupt=int((~F.usable & F.reason.str.contains('corrupt', na=False)).sum()),
              excluded_mass_check=int((F.usable & ~F.mass_qc_pass).sum()),
              analysis_n_primary=len(D), analysis_n_strict3pct=len(Ds),
              m2_noise_floor_mm_median=nf_mm, m2_noise_floor_mm_IQR=[nf_lo, nf_hi], noise_floor_trials=int(_nf.shape[0]))

    # force-plate-derived metrics use trials that passed the mass check; C7-only metrics use every trial with IMU data
    D_imu = F[F.imu_n > 0].copy()
    PM1, TS1, PW1 = stance_effects(D, ['m2_high', 'm1_high', 'cop_rms_high', 'cop_vel_high'])
    PM2, TS2, PW2 = stance_effects(D_imu, ['c7_roll_high', 'c7_pitch_high', 'c7_yaw_high'])
    PM = PM1.merge(PM2, on=['par', 'base'], how='outer')
    TS = pd.concat([TS1, TS2], ignore_index=True); PW = pd.concat([PW1, PW2], ignore_index=True)
    PM.to_csv(out_dir / 'participant_task_means.csv', index=False)
    TS.to_csv(out_dir / 'stance_omnibus_stats.csv', index=False); PW.to_csv(out_dir / 'stance_pairwise_stats.csv', index=False)

    zcols = [c for c in D.columns if c.endswith(('_high', '_broad')) and D[c].dtype != object]
    Z = within_z(D, zcols); Z.to_csv(out_dir / 'within_condition_standardized_features.csv', index=False)
    CP = coupling(Z); CP.to_csv(out_dir / 'coupling_models.csv', index=False)
    prim = CP[(CP.model.str.startswith('PRIMARY')) & (CP.term == 'c7_roll_high_wz')].iloc[0]
    wp, tobs = wild_boot_p(Z, 'm2_high_wz', ['c7_roll_high_wz', 'cop_rms_high_wz', 'cop_vel_high_wz'], 'c7_roll_high_wz')
    SP = specificity(Z); pd.DataFrame([SP]).to_csv(out_dir / 'm2_vs_m1_specificity.csv', index=False)

    # sensitivity: mass QC threshold, pendulum length, stance side
    sens = []
    Zs = within_z(Ds, zcols)
    for lbl, ZZ in [('primary (mass check: >5% from bilateral baseline excluded)', Z), ('strict (>3% from bilateral baseline excluded)', Zs)]:
        r = cluster_ols(ZZ, 'm2_high_wz', ['c7_roll_high_wz', 'cop_rms_high_wz', 'cop_vel_high_wz']).iloc[0]
        sens.append(dict(analysis='mass QC', variant=lbl, beta=r.beta, ci_low=r.ci_low, ci_high=r.ci_high, p=r.p, n=int(r.n)))
    for L in L_SENS:
        rows = []
        for _, r in D.iterrows():
            sig = fp_signals(fp_dir, int(r.par), int(r.tr)); m = mechanism(sig, r.mass_demo, L)
            rows.append(dict(par=r.par, condition=r.condition, m2_high=m['m2_high'],
                             cop_rms_high=m['cop_rms_high'], cop_vel_high=m['cop_vel_high'], c7_roll_high=r.c7_roll_high))
        ZL = within_z(pd.DataFrame(rows), ['m2_high', 'cop_rms_high', 'cop_vel_high', 'c7_roll_high'])
        rr = cluster_ols(ZL, 'm2_high_wz', ['c7_roll_high_wz', 'cop_rms_high_wz', 'cop_vel_high_wz']).iloc[0]
        sens.append(dict(analysis='pendulum length', variant=f'L={L:.2f} m', beta=rr.beta, ci_low=rr.ci_low, ci_high=rr.ci_high, p=rr.p, n=int(rr.n)))
    for s, cs in [('Right', ['tandemR', 'onefootR']), ('Left', ['tandemL', 'onefootL'])]:
        S = Z[Z.condition.isin(cs)]
        rr = cluster_ols(S, 'm2_high_wz', ['c7_roll_high_wz', 'cop_rms_high_wz', 'cop_vel_high_wz']).iloc[0]
        sens.append(dict(analysis='side (sensitivity only)', variant=s, beta=rr.beta, ci_low=rr.ci_low, ci_high=rr.ci_high, p=rr.p, n=int(rr.n)))
    SI = Z[Z.condition.isin(['tandemR', 'onefootR', 'tandemL', 'onefootL'])].copy()
    SI['c7_x_left'] = SI.c7_roll_high_wz * (SI.side == 'L').astype(float)
    ii = cluster_ols(SI, 'm2_high_wz', ['c7_roll_high_wz', 'c7_x_left', 'cop_rms_high_wz', 'cop_vel_high_wz'])
    ii = ii[ii.term == 'c7_x_left'].iloc[0]
    sens.append(dict(analysis='side (sensitivity only)', variant='side x C7 interaction', beta=ii.beta, ci_low=ii.ci_low, ci_high=ii.ci_high, p=ii.p, n=int(ii.n)))
    SENS = pd.DataFrame(sens); SENS.to_csv(out_dir / 'sensitivity_analyses.csv', index=False)

    PRED, MET, ERR = loso(D)
    PRED.to_csv(out_dir / 'loso_predictions.csv', index=False); MET.to_csv(out_dir / 'loso_metrics.csv', index=False)
    ERR.to_csv(out_dir / 'loso_participant_error.csv', index=False)
    PL = loso_placebo(D); pd.DataFrame([PL]).to_csv(out_dir / 'loso_placebo_decomposition.csv', index=False)

    D['log_m2_over_m1'] = np.log(D.m2_high / D.m1_high); D['m2_share'] = D.m2_high / (D.m2_high + D.m1_high)
    Z = within_z(D, zcols + ['log_m2_over_m1', 'm2_share'])
    MS, MSST, MSPM = mechanism_share(D, Z)
    MS.to_csv(out_dir / 'mechanism_share_models.csv', index=False)
    MSST.to_csv(out_dir / 'mechanism_share_stance_effects.csv', index=False)
    ms_wp, _ = wild_boot_p(Z, 'log_m2_over_m1_wz', ['c7_roll_high_wz', 'cop_rms_high_wz', 'cop_vel_high_wz'], 'c7_roll_high_wz', nrep=2000)
    CPM, CINT, CPAIR = c7_reorg(D_imu)
    CPM.to_csv(out_dir / 'c7_reorganization_participant_means.csv', index=False)
    pd.DataFrame([CINT]).to_csv(out_dir / 'c7_axis_stance_interaction.csv', index=False)
    CPAIR.to_csv(out_dir / 'c7_relative_yaw_contrasts.csv', index=False)

    pd.DataFrame([dict(model='M2 ~ C7 roll + band-matched CoP', wild_cluster_bootstrap_p=wp, nrep=5000),
                  dict(model='log(M2/M1) ~ C7 roll + band-matched CoP', wild_cluster_bootstrap_p=ms_wp, nrep=2000)]
                 ).to_csv(out_dir / 'wild_bootstrap_p.csv', index=False)
    with open(out_dir / 'qc_summary.json', 'w') as fh: json.dump(qc, fh, indent=2)
    return dict(F=F, D=D, D_imu=D_imu, PM=PM, TS=TS, PW=PW, Z=Z, CP=CP, SP=SP, SENS=SENS, PRED=PRED, MET=MET, ERR=ERR, PL=PL,
                CPM=CPM, CINT=CINT, CPAIR=CPAIR, NF=NF, qc=qc, wild_p=wp, prim=prim, out=out_dir,
                MS=MS, MSST=MSST, ms_wp=ms_wp, nf=(nf_mm, nf_lo, nf_hi))
