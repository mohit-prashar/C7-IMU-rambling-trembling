import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch, lfilter
from scipy.interpolate import CubicSpline, interp1d
from scipy.stats import pearsonr, spearmanr, ttest_rel, f as fdist

from config import FP_DIR, imu_file, DEMOGRAPHICS_FILE

# ----------------------------------------------------------------------------- study design
PARTICIPANTS = [p for p in range(1, 15) if p != 7]            # 13 participants (P07 excluded)
EXCLUDE_TRIALS = {(3, 19)}                                     # unusable force-plate recording
TRIAL_MAP = {'quiet': [6, 7, 8], 'tandem_right': [12, 13, 14], 'tandem_left': [15, 16, 17],
             'onefoot_right': [18, 19, 20], 'onefoot_left': [21, 22, 23]}
CONDITIONS = list(TRIAL_MAP)
LAB = {'quiet': 'Quiet', 'tandem_right': 'Tandem R', 'tandem_left': 'Tandem L',
       'onefoot_right': 'One-Foot R', 'onefoot_left': 'One-Foot L'}
SHORT = {'quiet': 'Q', 'tandem_right': 'TR', 'tandem_left': 'TL', 'onefoot_right': 'OFR', 'onefoot_left': 'OFL'}
FP_PLATE = {'quiet': 'bilateral', 'tandem_right': 'AMTI1', 'tandem_left': 'AMTI1',
            'onefoot_right': 'AMTI1', 'onefoot_left': 'AMTI1'}

# Table 1 demographics (par, age_years, sex, height_cm, mass_kg) are kept with the participant data
if DEMOGRAPHICS_FILE.exists():
    DEMOGRAPHICS = pd.read_csv(DEMOGRAPHICS_FILE)
    MASS_KG = dict(zip(DEMOGRAPHICS.par, DEMOGRAPHICS.mass_kg))
else:
    DEMOGRAPHICS, MASS_KG = None, {}


def require_demographics():
    if DEMOGRAPHICS is None:
        raise SystemExit(f'Participant demographics not found: {DEMOGRAPHICS_FILE}  (set DEMOGRAPHICS_FILE in config.py)')

# ----------------------------------------------------------------------------- processing constants
FS_FP, FS_IMU, FS_OUT = 1000.0, 500.0, 100.0   # IMU CSVs are on a uniform 500 Hz grid (native ~51 or ~100 Hz, linearly interpolated)
LP_FC, MIN_IEP = 10.0, 0.2                     # 10 Hz low-pass; minimum equilibrium-point interval (s)
CF_ALPHA, BUTTER_CUT = 0.98, 0.5               # complementary-filter weight; slow/fast split (Hz)
MASS_CHECK_PCT = 5.0                           # mass check: max deviation from the participant's bilateral baseline (%)


def lowpass(x, fc, fs, order=4):
    b, a = butter(order, fc / (fs / 2), 'low')
    return filtfilt(b, a, x)


def meanfreq(x, fs=FS_OUT):
    x = np.asarray(x, float).ravel()
    if len(x) < 16 or np.all(np.isnan(x)): return np.nan
    x = np.where(np.isnan(x), 0., x)
    f, P = welch(x - np.nanmean(x), fs=fs, nperseg=min(len(x), int(fs * 10)))
    return np.sum(f * P) / np.sum(P)


# ----------------------------------------------------------------------------- force plate
_CANON = ['Frame', 'Sub Frame'] + [f'{p} {s}' for p in ['OR6-7', 'AMTI1', 'AMTI4']
                                   for s in ['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz', 'Cx', 'Cy', 'Cz']]


def load_fp(par, tr):
    """Vicon force-plate export -> DataFrame with standard column names (None if missing/short)."""
    fp = os.path.join(str(FP_DIR), f'Par {par}', f'Trial{tr:02d}.csv')
    if not os.path.exists(fp): return None
    with open(fp, encoding='utf-8-sig', errors='replace') as fh: lines = fh.readlines()
    sep = '\t' if lines[0].count('\t') > lines[0].count(',') else ','
    start = None
    for i, l in enumerate(lines):
        f = l.split(sep)
        if len(f) < 10: continue
        try:
            if int(float(f[0])) >= 1 and int(float(f[1])) >= 0: start = i; break
        except (ValueError, IndexError):
            continue
    if start is None: return None
    df = pd.read_csv(fp, sep=sep, skiprows=start, header=None, encoding='utf-8-sig', low_memory=False)
    n = len(df.columns); df.columns = _CANON[:n] + [f'_x{i}' for i in range(max(0, n - len(_CANON)))]
    for c in df.columns: df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=['Frame']).reset_index(drop=True)
    return df if len(df) >= 100 else None


def compute_cop(d, cfg):
    """CoP (AP = Cx, ML = Cy) and horizontal GRF sign-reversed to act on the body. Bilateral = Fz-weighted average."""
    if cfg == 'bilateral':
        fz1, fz4 = d['AMTI1 Fz'].values, d['AMTI4 Fz'].values; fz = fz1 + fz4
        cop_ap = (fz1 * d['AMTI1 Cx'].values + fz4 * d['AMTI4 Cx'].values) / fz
        cop_ml = (fz1 * d['AMTI1 Cy'].values + fz4 * d['AMTI4 Cy'].values) / fz
        fx = -(d['AMTI1 Fx'].values + d['AMTI4 Fx'].values); fy = -(d['AMTI1 Fy'].values + d['AMTI4 Fy'].values)
    else:
        cop_ap, cop_ml = d['AMTI1 Cx'].values, d['AMTI1 Cy'].values
        fx, fy = -d['AMTI1 Fx'].values, -d['AMTI1 Fy'].values
    return cop_ap, cop_ml, fx, fy


def find_ieps(grf, t, mi=MIN_IEP):
    """Instantaneous equilibrium points: zero-crossings of demeaned horizontal GRF, >= 0.2 s apart."""
    g = grf - np.mean(grf); zc = np.where(np.diff(np.sign(g)) != 0)[0]
    if len(zc) == 0: return np.array([], int)
    keep = [zc[0]]
    for i in zc[1:]:
        if t[i] - t[keep[-1]] >= mi: keep.append(i)
    return np.array(keep)


def ramtrem(cop, idx, t):
    """Rambling = cubic spline (scipy default, not-a-knot) through CoP at equilibrium points; trembling = residual."""
    if len(idx) < 3: return np.full_like(cop, np.nan), np.full_like(cop, np.nan)
    it, iv = t[idx], cop[idx]
    if it[0] > t[0]: it = np.insert(it, 0, t[0]); iv = np.insert(iv, 0, cop[0])
    if it[-1] < t[-1]: it = np.append(it, t[-1]); iv = np.append(iv, cop[-1])
    r = CubicSpline(it, iv)(t)
    return r, cop - r


def fp_cop_100hz(d, cfg):
    """10 Hz low-passed CoP and GRF at 100 Hz (used by fp_decomp and Figure 2)."""
    ca, cm, fx, fy = compute_cop(d, cfg); ds = int(FS_FP / FS_OUT)
    return (lowpass(ca, LP_FC, FS_FP)[::ds], lowpass(cm, LP_FC, FS_FP)[::ds],
            lowpass(fx - fx.mean(), LP_FC, FS_FP)[::ds], lowpass(fy - fy.mean(), LP_FC, FS_FP)[::ds])


def fp_mass(d, cfg):
    """Force-derived body mass (kg): mean vertical force on the measuring plate(s) / g."""
    fz = d['AMTI1 Fz'].values + (d['AMTI4 Fz'].values if cfg == 'bilateral' else 0)
    return float(abs(np.nanmean(fz)) / 9.81)


def mass_check(trials, pct=MASS_CHECK_PCT):
    """Flag trials whose force-derived mass deviates by more than pct% from that participant's median force-derived
    mass in bilateral (quiet) stance, i.e. part of the body weight was off the measuring plate."""
    T = trials.copy()
    base = T[T.condition == 'quiet'].groupby('participant').mass_fp.median()
    T['mass_dev_pct'] = 100 * (T.mass_fp / T.participant.map(base) - 1)
    T['mass_qc_pass'] = T.mass_dev_pct.abs() <= pct
    return T


def fp_decomp(d, cfg):
    if len(d) < 500: return None
    cop_ap, cop_ml, fxf, fyf = fp_cop_100hz(d, cfg)
    t = np.arange(len(cop_ap)) / FS_OUT
    r_ap, tr_ap = ramtrem(cop_ap, find_ieps(fxf, t), t); r_ml, tr_ml = ramtrem(cop_ml, find_ieps(fyf, t), t)
    path = np.sum(np.sqrt(np.diff(cop_ap) ** 2 + np.diff(cop_ml) ** 2)); dur = len(cop_ap) / FS_OUT
    return dict(duration=dur, cop_rms_ap=np.std(cop_ap), cop_rms_ml=np.std(cop_ml), cop_path=path,
                r_rms_ap=np.std(r_ap), r_rms_ml=np.std(r_ml), r_mf_ap=meanfreq(r_ap), r_mf_ml=meanfreq(r_ml),
                tr_rms_ap=np.std(tr_ap), tr_rms_ml=np.std(tr_ml), tr_mf_ap=meanfreq(tr_ap), tr_mf_ml=meanfreq(tr_ml),
                tr_ratio_ap=np.std(tr_ap) / np.std(r_ap) if np.std(r_ap) > 0 else np.nan,
                tr_ratio_ml=np.std(tr_ml) / np.std(r_ml) if np.std(r_ml) > 0 else np.nan,
                trem_grf_ap=np.corrcoef(tr_ap, -fxf)[0, 1], trem_grf_ml=np.corrcoef(tr_ml, -fyf)[0, 1],
                n_iep_ap=len(find_ieps(fxf, t)), mass_fp=fp_mass(d, cfg))


# ----------------------------------------------------------------------------- C7 IMU
_imu_cache = {}


def load_imu_condition(cond):
    """One IMU CSV with normalised integer columns 'par' and 'trial'."""
    if cond not in _imu_cache:
        df = pd.read_csv(imu_file(cond))
        pc = 'Participant' if 'Participant' in df.columns else 'participant'
        tc = 'Trial' if 'Trial' in df.columns else 'trial'
        df['par'] = df[pc].astype(str).str.extract(r'(\d+)')[0].astype(int)
        df['trial'] = df[tc].astype(int)
        _imu_cache[cond] = df
    return _imu_cache[cond]


def imu_trial(cond, par, tr):
    df = load_imu_condition(cond)
    g = df[(df.par == par) & (df.trial == tr)].sort_values('time').reset_index(drop=True)
    return g if len(g) >= 100 else None


def comp_tilt(acc_ap, acc_ml, gyro_ap, gyro_ml, acc_vert, fs=FS_IMU):
    """First-order complementary filter: theta_i = a*(theta_{i-1} + w_i*dt) + (1-a)*(a_h,i / g).

    alpha = 0.98, dt = 1/500 s. The gyroscope is converted from deg/s to rad/s (acc/g is in radians), the AP
    gyroscope (gyro_y) sign is aligned with the AP accelerometer (acc_z), and the filter is initialised at the
    accelerometer tilt.
    """
    acc_ap, acc_ml, acc_vert = (np.asarray(x, float) for x in (acc_ap, acc_ml, acc_vert))
    g = np.mean(np.sqrt(acc_ap ** 2 + acc_ml ** 2 + acc_vert ** 2)); dt = 1.0 / fs
    a_ap, a_ml = acc_ap / (g + 1e-10), acc_ml / (g + 1e-10)

    def run(a, w):
        u = CF_ALPHA * dt * np.asarray(w, float) + (1 - CF_ALPHA) * a
        return lfilter([1.0], [1.0, -CF_ALPHA], u, zi=[CF_ALPHA * a[0]])[0]
    return run(a_ap, -np.radians(gyro_ap)), run(a_ml, np.radians(gyro_ml))


def tilt_from_trial(g):
    """Return (tilt_ap, tilt_ml) at the 500 Hz grid for one IMU trial DataFrame."""
    return comp_tilt(g.cervical_acc_z.to_numpy(float), g.cervical_acc_y.to_numpy(float),
                     g.cervical_gyro_y.to_numpy(float), g.cervical_gyro_z.to_numpy(float), g.cervical_acc_x.to_numpy(float))


def bdecomp(sig, cut=BUTTER_CUT, fs=FS_OUT):
    """Slow (<0.5 Hz, rambling-like) and fast (residual, trembling-like) components."""
    sig = np.asarray(sig, float).copy(); m = np.isnan(sig)
    if m.all(): return np.full_like(sig, np.nan), np.full_like(sig, np.nan)
    if m.any():
        idx = np.arange(len(sig)); sig[m] = np.interp(idx[m], idx[~m], sig[~m])
    s = sig - np.mean(sig); slow = lowpass(s, cut, fs)
    return slow, s - slow


def imu_decomp(g):
    t_raw = g.time.to_numpy(float); t_raw = t_raw - t_raw[0]
    n_out = int(t_raw[-1] * FS_OUT); t_out = np.arange(n_out) / FS_OUT
    rs = lambda sig: interp1d(t_raw, lowpass(sig, LP_FC, FS_IMU), bounds_error=False, fill_value=np.nan)(t_out)
    tap, tml = tilt_from_trial(g); tap, tml = rs(tap), rs(tml)
    r_ap, tr_ap = bdecomp(tap); r_ml, tr_ml = bdecomp(tml)
    return dict(tilt_rms_ap=np.nanstd(tap), tilt_rms_ml=np.nanstd(tml),
                r_rms_ap=np.nanstd(r_ap), r_rms_ml=np.nanstd(r_ml), r_mf_ap=meanfreq(r_ap), r_mf_ml=meanfreq(r_ml),
                tr_rms_ap=np.nanstd(tr_ap), tr_rms_ml=np.nanstd(tr_ml), tr_mf_ap=meanfreq(tr_ap), tr_mf_ml=meanfreq(tr_ml),
                tr_ratio_ap=np.nanstd(tr_ap) / np.nanstd(r_ap) if np.nanstd(r_ap) > 0 else np.nan,
                tr_ratio_ml=np.nanstd(tr_ml) / np.nanstd(r_ml) if np.nanstd(r_ml) > 0 else np.nan)


def build_trial_metrics(verbose=True):
    """Trial-level force-plate and IMU metrics for all 13 participants x 5 conditions x 3 trials.
    Force-plate rows carry the mass check (column mass_qc_pass); IMU rows are unaffected by plate loading."""
    fp_rows, imu_rows = [], []
    for par in PARTICIPANTS:
        for cond in CONDITIONS:
            for tr in TRIAL_MAP[cond]:
                if (par, tr) in EXCLUDE_TRIALS: continue
                d = load_fp(par, tr)
                if d is not None:
                    r = fp_decomp(d, FP_PLATE[cond])
                    if r: fp_rows.append(dict(participant=par, condition=cond, trial=tr, **r))
                g = imu_trial(cond, par, tr)
                if g is not None: imu_rows.append(dict(participant=par, condition=cond, trial=tr, **imu_decomp(g)))
        if verbose: print(f'  participant {par:2d} processed', flush=True)
    return mass_check(pd.DataFrame(fp_rows)), pd.DataFrame(imu_rows)


def participant_means(trials):
    return trials.groupby(['participant', 'condition']).mean(numeric_only=True).reset_index()


# ----------------------------------------------------------------------------- statistics
def wide(pm, col):
    return pm.pivot(index='participant', columns='condition', values=col).reindex(columns=CONDITIONS).dropna()


def gg_eps(S, k):
    dbar = np.mean(np.diag(S)); gbar = np.mean(S); rb = np.mean(S, 1)
    num = k ** 2 * (dbar - gbar) ** 2; den = (k - 1) * (np.sum(S ** 2) - 2 * k * np.sum(rb ** 2) + k ** 2 * gbar ** 2)
    return min(max(num / den, 1 / (k - 1)), 1.0)


def rm_anova(w):
    """One-way repeated-measures ANOVA: F, generalized eta squared, Greenhouse-Geisser epsilon and p."""
    M = w.values; n, k = M.shape; gm = M.mean()
    SSc = n * np.sum((M.mean(0) - gm) ** 2); SSs = k * np.sum((M.mean(1) - gm) ** 2)
    SSe = np.sum((M - gm) ** 2) - SSc - SSs
    d1, d2 = k - 1, (k - 1) * (n - 1); F = (SSc / d1) / (SSe / d2)
    eps = gg_eps(np.cov(M.T, ddof=1), k)
    return dict(n=n, F=F, df1=d1, df2=d2, p_unc=fdist.sf(F, d1, d2), eta2G=SSc / (SSc + SSs + SSe),
                gg_eps=eps, df1_gg=eps * d1, df2_gg=eps * d2, p_gg=fdist.sf(F, eps * d1, eps * d2))


def icc31(T):
    """ICC(3,1), consistency, single measures, with 95% CI (McGraw & Wong)."""
    n, k = T.shape; gm = T.mean()
    SSr = k * np.sum((T.mean(1) - gm) ** 2); SSc = n * np.sum((T.mean(0) - gm) ** 2)
    SSe = np.sum((T - gm) ** 2) - SSr - SSc
    MSR = SSr / (n - 1); MSE = SSe / ((n - 1) * (k - 1)); icc = (MSR - MSE) / (MSR + (k - 1) * MSE)
    Fv = MSR / MSE; d1, d2 = n - 1, (n - 1) * (k - 1)
    FL = Fv / fdist.ppf(.975, d1, d2); FU = Fv * fdist.ppf(.975, d2, d1)
    return icc, (FL - 1) / (FL + (k - 1)), (FU - 1) / (FU + (k - 1)), n


def posthoc_vs_quiet(pm, metrics, device):
    """Paired t-tests quiet vs each condition; Bonferroni over all tests in `metrics`; Cohen's dz (sample SD)."""
    comp = [c for c in CONDITIONS if c != 'quiet']; nt = len(metrics) * len(comp); out = []
    for col, lab in metrics:
        qv = pm[pm.condition == 'quiet'].set_index('participant')[col]
        for cond in comp:
            ov = pm[pm.condition == cond].set_index('participant')[col]
            idx = qv.index.intersection(ov.index); dd = ov[idx].values - qv[idx].values
            t, p = ttest_rel(qv[idx].values, ov[idx].values)
            out.append(dict(device=device, metric=lab, comparison=f'Quiet vs {LAB[cond]}', n=len(idx), t=t,
                            dz=dd.mean() / np.std(dd, ddof=1), p_uncorrected=p, p_bonferroni=min(p * nt, 1.0)))
    return pd.DataFrame(out)


def agreement(fp_pm, im_pm, pairs):
    """Participant-level Pearson and Spearman correlations between devices, per condition."""
    out = []
    for col, lab in pairs:
        for cond in CONDITIONS:
            a = fp_pm[fp_pm.condition == cond].set_index('participant')[col].dropna()
            b = im_pm[im_pm.condition == cond].set_index('participant')[col].dropna()
            idx = a.index.intersection(b.index)
            r, pr = pearsonr(a[idx], b[idx]); rho, ps = spearmanr(a[idx], b[idx])
            out.append(dict(metric=lab, condition=LAB[cond], n=len(idx), pearson_r=r, pearson_p=pr,
                            spearman_rho=rho, spearman_p=ps))
    return pd.DataFrame(out)
