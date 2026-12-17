import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import signal, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FP_DIR, RESULTS_DIR, check_paths
import rt_core as rt
import rotational_analysis as RA

check_paths(); rt.require_demographics()
OUT = RESULTS_DIR / 'robustness'; OUT.mkdir(parents=True, exist_ok=True)
RT, ROTO = RESULTS_DIR / 'rambling_trembling', RESULTS_DIR / 'rotational' / 'model_outputs'
if not (ROTO / 'analysis_trial_features.csv').exists(): raise SystemExit('Run analysis.py first.')
HEIGHT_M = dict(zip(rt.DEMOGRAPHICS.par, rt.DEMOGRAPHICS.height_cm / 100))
COM_HEIGHT_FRACTION = 0.55          # whole-body centre-of-mass height as a fraction of stature
PRIMARY = ['c7_roll_high_wz', 'cop_rms_high_wz', 'cop_vel_high_wz']


def summarise(name, D, extra=None):
    """Primary model, wild-cluster bootstrap, and the unadjusted M2-vs-M1 comparison for a trial table D."""
    zc = [c for c in D.columns if c.endswith(('_high', '_broad')) and D[c].dtype != object]
    Z = RA.within_z(D, zc)
    p = RA.cluster_ols(Z, 'm2_high_wz', PRIMARY).iloc[0]
    wp, _ = RA.wild_boot_p(Z, 'm2_high_wz', PRIMARY, 'c7_roll_high_wz')
    sp = RA.specificity(Z)
    return dict(analysis=name, n=int(p.n), beta=p.beta, ci_low=p.ci_low, ci_high=p.ci_high, p=p.p, wild_p=wp,
                beta_M2_unadj=sp['beta_M2'], beta_M1_unadj=sp['beta_M1'], diff=sp['difference'],
                diff_ci_low=sp['diff_ci_low'], diff_ci_high=sp['diff_ci_high'], p_diff=sp['p_difference'], **(extra or {}))


# ============================================================================ A. CoM from force integration
print('A. M1/M2 with force-integrated centre of mass ...', flush=True)


def mechanism_force_com(sig, mass, h):
    """Hof: (h/g) x_com'' = (x_com - CoP) + M2, with x_com'' = F_ML/m double-integrated in the frequency domain."""
    cop = RA.epoch(RA.to100(RA.lp(sig['cop_ml'], RA.FS_FP), RA.FS_FP)); cop = cop - cop.mean()
    acc = RA.epoch(RA.to100(RA.lp(sig['Fy'], RA.FS_FP), RA.FS_FP)) / mass * 1000.0        # mm/s^2
    n = len(acc); f = np.fft.rfftfreq(n, 1 / RA.FS); A = np.fft.rfft(acc - acc.mean())
    X = np.zeros_like(A); keep = f >= 0.2                                                   # below the analysis band
    X[keep] = -A[keep] / (2 * np.pi * f[keep]) ** 2
    com = np.fft.irfft(X, n=n)
    m1 = com - cop; total = (h / RA.G) * acc; m2 = total - m1
    out = {}
    for lbl, (lo, hi) in {'high': RA.HI}.items():
        out[f'm1_{lbl}'] = RA.rms(RA.bp(m1, lo, hi)); out[f'm2_{lbl}'] = RA.rms(RA.bp(m2, lo, hi))
        cb = RA.bp(cop, lo, hi); out[f'cop_rms_{lbl}'] = RA.rms(cb)
        out[f'cop_vel_{lbl}'] = float(np.mean(np.abs(np.gradient(cb, 1 / RA.FS))))
    return out


D0 = pd.read_csv(ROTO / 'analysis_trial_features.csv')
rows = []
for _, r in D0.iterrows():
    sig = RA.fp_signals(FP_DIR, int(r.par), int(r.tr))
    m = mechanism_force_com(sig, r.mass_demo, COM_HEIGHT_FRACTION * HEIGHT_M[int(r.par)])
    rows.append(dict(par=int(r.par), condition=r.condition, base=r.base, tr=int(r.tr), c7_roll_high=r.c7_roll_high,
                     c7_pitch_high=r.c7_pitch_high, c7_yaw_high=r.c7_yaw_high,
                     m2_pend=r.m2_high, m1_pend=r.m1_high, **m))
DF = pd.DataFrame(rows); DF.to_csv(OUT / 'A_force_integrated_com_trials.csv', index=False)
TSF = RA.stance_effects(DF, ['m2_high', 'm1_high'])[1]
A_rows = [summarise('pendulum-filter CoM (primary)', D0[['par', 'condition', 'tr', 'c7_roll_high', 'm2_high', 'm1_high',
                                                          'cop_rms_high', 'cop_vel_high']].copy()),
          summarise('force-integrated CoM', DF[['par', 'condition', 'tr', 'c7_roll_high', 'm2_high', 'm1_high',
                                                'cop_rms_high', 'cop_vel_high']].copy())]
A_res = pd.DataFrame(A_rows)
A_res['r_M2_pend_vs_force'] = [np.nan, stats.spearmanr(DF.m2_pend, DF.m2_high)[0]]
A_res.to_csv(OUT / 'A_m2_force_integrated_com.csv', index=False)
TSF.to_csv(OUT / 'A_m2_force_integrated_stance_means.csv', index=False)
print(A_res.round(4).to_string(index=False)); print(TSF.round(3).to_string(index=False))

# A2. Participant-specific pendulum length. Hof et al. (2005) give the frontal-plane pendulum length as 1.34 x
# trochanteric height; trochanteric height is taken as 0.53 x stature (standard anthropometric proportions, Winter).
# Applied to the sample mean stature this gives the primary L = 1.18 m; here it is applied to each participant.
print('A2. Participant-specific pendulum length ...', flush=True)
FRONTAL_L_FACTOR, TROCH_FRACTION = 1.34, 0.53
L_PAR = {p: FRONTAL_L_FACTOR * TROCH_FRACTION * h for p, h in HEIGHT_M.items()}
rows = []
for _, r in D0.iterrows():
    sig = RA.fp_signals(FP_DIR, int(r.par), int(r.tr))
    m = RA.mechanism(sig, r.mass_demo, L_PAR[int(r.par)])
    rows.append(dict(par=int(r.par), condition=r.condition, tr=int(r.tr), c7_roll_high=r.c7_roll_high,
                     m2_high=m['m2_high'], m1_high=m['m1_high'], cop_rms_high=m['cop_rms_high'], cop_vel_high=m['cop_vel_high']))
DL = pd.DataFrame(rows)
inc = sorted({int(p) for p in D0.par})
A2 = pd.DataFrame([summarise('participant-specific L (1.34 x 0.53 x stature)', DL,
                             dict(L_min=min(L_PAR[p] for p in inc), L_max=max(L_PAR[p] for p in inc),
                                  L_at_mean_stature=FRONTAL_L_FACTOR * TROCH_FRACTION * np.mean([HEIGHT_M[p] for p in inc]),
                                  r_M2_vs_primary=stats.spearmanr(D0.m2_high, DL.m2_high)[0]))])
A2.to_csv(OUT / 'A2_participant_specific_pendulum_length.csv', index=False)
print(A2.round(4).to_string(index=False))


# ============================================================================ B/C. C7 tilt variants and cut-offs
print('B/C. C7 tilt validity and cut-off sensitivity ...', flush=True)
NATIVE_FS = {p: (51.2 if p in (1, 3) else 102.4) for p in rt.PARTICIPANTS}   # Shimmer3 native rates


def _cf(a, w, fs, alpha=rt.CF_ALPHA, init=True):
    from scipy.signal import lfilter
    dt = 1.0 / fs; u = alpha * dt * np.asarray(w, float) + (1 - alpha) * np.asarray(a, float)
    zi = [alpha * a[0]] if init else [0.0]
    return lfilter([1.0], [1.0, -alpha], u, zi=zi)[0]


def tilt_parts(acc_ap, acc_ml, gyro_ap, gyro_ml, acc_v, fs, alpha=rt.CF_ALPHA):
    """Complementary-filter tilt and its exact split into accelerometer-driven and gyroscope-driven parts."""
    g = np.mean(np.sqrt(acc_ap ** 2 + acc_ml ** 2 + acc_v ** 2))
    a_ap, a_ml = acc_ap / g, acc_ml / g; w_ap, w_ml = -np.radians(gyro_ap), np.radians(gyro_ml)
    full = (_cf(a_ap, w_ap, fs, alpha), _cf(a_ml, w_ml, fs, alpha))
    acc_only = (_cf(a_ap, 0 * w_ap, fs, alpha), _cf(a_ml, 0 * w_ml, fs, alpha))     # linear: full = acc part + gyro part
    gyro_int = (np.cumsum(w_ap) / fs, np.cumsum(w_ml) / fs)                         # pure gyroscope integration
    return full, acc_only, gyro_int


def _rot_to(u, t):
    u = u / np.linalg.norm(u); t = t / np.linalg.norm(t); v = np.cross(u, t); c = float(np.dot(u, t)); s = np.linalg.norm(v)
    if s < 1e-12: return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def to_out(x, t, fs_out=rt.FS_OUT):
    """10 Hz low-pass at the source rate, then linear resampling to 100 Hz (as in rt_core.imu_decomp)."""
    fs = 1 / np.median(np.diff(t)); n_out = int(t[-1] * fs_out); t_out = np.arange(n_out) / fs_out
    return np.interp(t_out, t, rt.lowpass(x, min(rt.LP_FC, 0.45 * fs), fs))


def split(x, cut):
    slow, fast = rt.bdecomp(x, cut=cut); return slow, fast


rows, parts = [], []
CUTS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
for cond in rt.CONDITIONS:
    for par in rt.PARTICIPANTS:
        for tr in rt.TRIAL_MAP[cond]:
            if (par, tr) in rt.EXCLUDE_TRIALS: continue          # same trial set as the primary analysis
            g = rt.imu_trial(cond, par, tr)
            if g is None: continue
            t = g.time.to_numpy(float); t = t - t[0]
            ax, ay, az = (g[c].to_numpy(float) for c in ('cervical_acc_x', 'cervical_acc_y', 'cervical_acc_z'))
            gx, gy, gz = (g[c].to_numpy(float) for c in ('cervical_gyro_x', 'cervical_gyro_y', 'cervical_gyro_z'))
            (fap, fml), (aap, aml), (iap, iml) = tilt_parts(az, ay, gy, gz, ax, rt.FS_IMU)
            var = {'primary': (fap, fml, t)}
            # gyroscope-only fast tilt (integration drift removed by the high-pass split)
            var['gyro_only'] = (iap, iml, t)
            # gravity-aligned sensor axes
            A = np.column_stack([ax, ay, az]); W = np.column_stack([gx, gy, gz]); R = _rot_to(A.mean(0), np.array([-1.0, 0, 0]))
            A2, W2 = A @ R.T, W @ R.T
            (gap, gml), _, _ = tilt_parts(A2[:, 2], A2[:, 1], W2[:, 1], W2[:, 2], A2[:, 0], rt.FS_IMU)
            var['gravity_aligned'] = (gap, gml, t)
            # native sampling rate: resample the 500 Hz grid at the native rate, same filter time constant
            fsn = NATIVE_FS[par]; tn = np.arange(0, t[-1], 1 / fsn); tau = rt.CF_ALPHA / (1 - rt.CF_ALPHA) / rt.FS_IMU
            alpha_n = tau / (tau + 1 / fsn); rs = lambda x: np.interp(tn, t, x)
            (nap, nml), _, _ = tilt_parts(rs(az), rs(ay), rs(gy), rs(gz), rs(ax), fsn, alpha_n)
            var['native_rate'] = (nap, nml, tn)
            base = dict(participant=par, condition=cond, trial=tr)
            for vname, (xap, xml, tt) in var.items():
                pap, pml = to_out(xap, tt), to_out(xml, tt)
                for cut in (CUTS if vname == 'primary' else [0.5]):
                    sap, fap_ = split(pap, cut); sml, fml_ = split(pml, cut)
                    rows.append(dict(base, variant=vname, cut=cut, r_rms_ap=np.nanstd(sap), r_rms_ml=np.nanstd(sml),
                                     tr_rms_ap=np.nanstd(fap_), tr_rms_ml=np.nanstd(fml_)))
            # share of fast-component variance driven by the accelerometer input (exact, by linearity)
            for axn, full, accp in [('AP', fap, aap), ('ML', fml, aml)]:
                _, ff = split(to_out(full, t), 0.5); _, fa = split(to_out(accp, t), 0.5); _, sf = split(to_out(full, t), 0.5)
                slow_f, _ = split(to_out(full, t), 0.5); slow_a, _ = split(to_out(accp, t), 0.5)
                parts.append(dict(base, axis=axn, fast_acc_var_share=np.nanvar(fa) / np.nanvar(ff),
                                  fast_r_full_vs_gyro_only=np.corrcoef(ff[~np.isnan(ff)], split(to_out(iap if axn == 'AP' else iml, t), 0.5)[1][~np.isnan(ff)])[0, 1],
                                  slow_acc_var_share=np.nanvar(slow_a) / np.nanvar(slow_f)))
V = pd.DataFrame(rows); V.to_csv(OUT / 'BC_tilt_variant_trial_metrics.csv', index=False)
PARTS = pd.DataFrame(parts); PARTS.to_csv(OUT / 'B_accelerometer_share_by_trial.csv', index=False)

# summaries: participant-level association with force plate, and condition effect, for each variant
FP_ALL = pd.read_csv(RT / 'force_plate_trial_metrics.csv'); FPq = FP_ALL[FP_ALL.mass_qc_pass]
FAILED = set(map(tuple, FP_ALL[~FP_ALL.mass_qc_pass][['participant', 'trial']].values))
fp_pm = rt.participant_means(FPq)


def variant_summary(T, label):
    out = []
    Tm = T[[(p, t) not in FAILED for p, t in zip(T.participant, T.trial)]]
    im_all, im_m = rt.participant_means(T), rt.participant_means(Tm)
    for col, lab in [('r_rms_ml', 'Rambling(-like) RMS ML'), ('tr_rms_ml', 'Trembling(-like) RMS ML'),
                     ('r_rms_ap', 'Rambling(-like) RMS AP'), ('tr_rms_ap', 'Trembling(-like) RMS AP')]:
        a = rt.rm_anova(rt.wide(im_all, col))
        ag = rt.agreement(fp_pm, im_m, [(col, lab)])
        out.append(dict(variant=label, metric=lab, F=a['F'], p_gg=a['p_gg'], eta2G=a['eta2G'],
                        **{f'r_{c}': ag.set_index('condition').loc[rt.LAB[c], 'pearson_r'] for c in rt.CONDITIONS},
                        **{f'p_{c}': ag.set_index('condition').loc[rt.LAB[c], 'pearson_p'] for c in rt.CONDITIONS}))
    return out


S = []
for (vname, cut), T in V.groupby(['variant', 'cut']):
    S += variant_summary(T.drop(columns=['variant', 'cut']), f'{vname} @ {cut:.1f} Hz')
S = pd.DataFrame(S); S.to_csv(OUT / 'BC_tilt_variant_summary.csv', index=False)
# trial-level similarity of each variant to the primary metrics
P0 = V[(V.variant == 'primary') & (V.cut == 0.5)].set_index(['participant', 'condition', 'trial'])
SIM = []
for (vname, cut), T in V.groupby(['variant', 'cut']):
    T = T.set_index(['participant', 'condition', 'trial'])
    for col in ['r_rms_ml', 'tr_rms_ml', 'r_rms_ap', 'tr_rms_ap']:
        SIM.append(dict(variant=vname, cut=cut, metric=col, spearman_vs_primary=stats.spearmanr(T[col], P0.loc[T.index, col])[0],
                        median_ratio_to_primary=float(np.median(T[col] / P0.loc[T.index, col]))))
pd.DataFrame(SIM).to_csv(OUT / 'BC_tilt_variant_similarity.csv', index=False)
print(PARTS.groupby(['axis']).agg(fast_acc_share=('fast_acc_var_share', 'median'), r_gyro=('fast_r_full_vs_gyro_only', 'median'),
                                  slow_acc_share=('slow_acc_var_share', 'median')).round(3))

# CoP with the same frequency split as C7 (0.5 Hz Butterworth instead of Zatsiorsky-Duarte)
print('C2. CoP frequency split ...', flush=True)
crow = []
for par in rt.PARTICIPANTS:
    for cond in rt.CONDITIONS:
        for tr in rt.TRIAL_MAP[cond]:
            if (par, tr) in rt.EXCLUDE_TRIALS or (par, tr) in FAILED: continue
            d = rt.load_fp(par, tr)
            if d is None: continue
            ca, cm, _, _ = rt.fp_cop_100hz(d, rt.FP_PLATE[cond])
            sa, fa = rt.bdecomp(ca, fs=rt.FS_OUT); sm, fm = rt.bdecomp(cm, fs=rt.FS_OUT)
            crow.append(dict(participant=par, condition=cond, trial=tr, r_rms_ap=np.std(sa), r_rms_ml=np.std(sm),
                             tr_rms_ap=np.std(fa), tr_rms_ml=np.std(fm)))
CF = pd.DataFrame(crow); CF.to_csv(OUT / 'C_cop_frequency_split_trials.csv', index=False)
cf_pm = rt.participant_means(CF)
im_m = rt.participant_means(V[(V.variant == 'primary') & (V.cut == 0.5)].drop(columns=['variant', 'cut']).pipe(
    lambda T: T[[(p, t) not in FAILED for p, t in zip(T.participant, T.trial)]]))
pairs = [('r_rms_ml', 'Slow RMS ML'), ('tr_rms_ml', 'Fast RMS ML'), ('r_rms_ap', 'Slow RMS AP'), ('tr_rms_ap', 'Fast RMS AP')]
CA = rt.agreement(cf_pm, im_m, pairs).assign(comparison='CoP 0.5-Hz split vs C7 0.5-Hz split')
CZ = rt.agreement(fp_pm, cf_pm, [('r_rms_ml', 'Slow RMS ML'), ('tr_rms_ml', 'Fast RMS ML'), ('r_rms_ap', 'Slow RMS AP'),
                                 ('tr_rms_ap', 'Fast RMS AP')]).assign(comparison='Zatsiorsky-Duarte vs CoP 0.5-Hz split')
pd.concat([CA, CZ]).to_csv(OUT / 'C_cop_frequency_split_associations.csv', index=False)
print(pd.concat([CA, CZ]).pivot_table(index=['comparison', 'metric'], columns='condition', values='pearson_r').round(2))

# fast-component (bridge) model with gyroscope-only fast ML tilt (pure angular motion, no accelerometer input)
print('B2. Fast-component model with gyroscope-only C7 tilt ...', flush=True)
BF = pd.read_csv(RESULTS_DIR / 'fast_component' / 'fast_component_trial_features.csv')
gyro_fast = []
for _, r in BF.iterrows():
    cond = {'bilateral': 'quiet', 'tandemR': 'tandem_right', 'tandemL': 'tandem_left',
            'onefootR': 'onefoot_right', 'onefootL': 'onefoot_left'}[r.condition]
    g = rt.imu_trial(cond, int(r.par), int(r.tr))
    out = {}
    for axn, ch, sgn in [('ML', 'cervical_gyro_z', 1), ('AP', 'cervical_gyro_y', -1)]:
        w = sgn * np.radians(g[ch].to_numpy(float)); ang = np.cumsum(w - np.median(w)) / RA.FS_IMU
        out[f'c7_fast{axn}_gyro'] = RA.rms(RA.bp(RA.epoch(RA.to100(ang, RA.FS_IMU)), *RA.HI))
    gyro_fast.append(out)
BF = pd.concat([BF, pd.DataFrame(gyro_fast)], axis=1)
BD = BF[BF.mass_qc_pass].copy()
BZ = RA.within_z(BD, ['c7_fastML', 'c7_fastML_gyro', 'c7_fastAP_gyro', 'fp_fastML', 'cop_vel_high', 'm2_high', 'm1_high', 'c7_roll_high'])
fc = []
for y, lab in [('c7_fastML_wz', 'complementary-filter fast-ML tilt (primary)'), ('c7_fastML_gyro_wz', 'gyroscope-only fast-ML tilt')]:
    r = RA.cluster_ols(BZ, y, ['fp_fastML_wz', 'cop_vel_high_wz', 'm2_high_wz']).set_index('term').loc['m2_high_wz']
    wp, _ = RA.wild_boot_p(BZ, y, ['fp_fastML_wz', 'cop_vel_high_wz', 'm2_high_wz'], 'm2_high_wz')
    fc.append(dict(outcome=lab, beta=r.beta, ci_low=r.ci_low, ci_high=r.ci_high, p=r.p, wild_p=wp, n=int(r.n)))
FC = pd.DataFrame(fc); FC['r_with_c7_roll'] = [BZ[['c7_fastML_wz', 'c7_roll_high_wz']].corr().iloc[0, 1],
                                               BZ[['c7_fastML_gyro_wz', 'c7_roll_high_wz']].corr().iloc[0, 1]]
FC.to_csv(OUT / 'B_fast_component_model_gyro_only.csv', index=False); print(FC.round(4).to_string(index=False))

# ============================================================================ D. reliability, both devices
print('D. Reliability ...', flush=True)


def icc_full(T):
    """ICC(3,1) and ICC(3,k) (two-way mixed, consistency) with 95% CIs, and SEM = sqrt(MS_error)."""
    n, k = T.shape; gm = T.mean()
    SSr = k * np.sum((T.mean(1) - gm) ** 2); SSc = n * np.sum((T.mean(0) - gm) ** 2); SSe = np.sum((T - gm) ** 2) - SSr - SSc
    MSR = SSr / (n - 1); MSE = SSe / ((n - 1) * (k - 1)); d1, d2 = n - 1, (n - 1) * (k - 1)
    F = MSR / MSE; FL = F / stats.f.ppf(.975, d1, d2); FU = F * stats.f.ppf(.975, d2, d1)
    i1 = (MSR - MSE) / (MSR + (k - 1) * MSE); ik = (MSR - MSE) / MSR
    return dict(n=n, ICC3_1=i1, ICC3_1_lo=(FL - 1) / (FL + k - 1), ICC3_1_hi=(FU - 1) / (FU + k - 1),
                ICC3_k=ik, ICC3_k_lo=1 - 1 / FL, ICC3_k_hi=1 - 1 / FU, SEM=np.sqrt(MSE), SEM_pct=100 * np.sqrt(MSE) / gm)


IM = pd.read_csv(RT / 'imu_trial_metrics.csv')
REL = []
for dev, T, mets in [('Force plate', FPq, [('r_rms_ap', 'Rambling RMS AP'), ('r_rms_ml', 'Rambling RMS ML'),
                                          ('tr_rms_ap', 'Trembling RMS AP'), ('tr_rms_ml', 'Trembling RMS ML'),
                                          ('r_mf_ap', 'Rambling mean frequency AP'), ('tr_mf_ap', 'Trembling mean frequency AP')]),
                     ('C7 IMU', IM, [('tilt_rms_ap', 'Tilt RMS AP'), ('tilt_rms_ml', 'Tilt RMS ML'),
                                     ('r_rms_ap', 'Rambling-like RMS AP'), ('r_rms_ml', 'Rambling-like RMS ML'),
                                     ('tr_rms_ap', 'Trembling-like RMS AP'), ('tr_rms_ml', 'Trembling-like RMS ML'),
                                     ('r_mf_ap', 'Rambling-like mean frequency AP'), ('tr_mf_ap', 'Trembling-like mean frequency AP')])]:
    for col, lab in mets:
        for cond in rt.CONDITIONS:
            w = T[T.condition == cond].pivot_table(index='participant', columns='trial', values=col).dropna()
            if len(w) < 5: continue
            REL.append(dict(device=dev, metric=lab, condition=rt.LAB[cond], **icc_full(w.values)))
REL = pd.DataFrame(REL); REL.to_csv(OUT / 'D_reliability_both_devices.csv', index=False)
print(REL.groupby(['device', 'metric'])[['ICC3_1', 'ICC3_k', 'SEM_pct']].agg(['min', 'max']).round(2).to_string())

# ============================================================================ E. correlation robustness
print('E. Correlation robustness ...', flush=True)
im_mt = pd.read_csv(RT / 'imu_participant_means_matched_trials.csv')
AG = pd.read_csv(RT / 'S1D_imu_force_plate_agreement.csv')
col_of = {'Rambling RMS AP': 'r_rms_ap', 'Rambling RMS ML': 'r_rms_ml', 'Trembling RMS AP': 'tr_rms_ap',
          'Trembling RMS ML': 'tr_rms_ml', 'Trembling:rambling ratio AP': 'tr_ratio_ap',
          'Trembling:rambling ratio ML': 'tr_ratio_ml', 'Rambling mean frequency AP': 'r_mf_ap', 'Trembling mean frequency AP': 'tr_mf_ap'}
cond_of = {v: k for k, v in rt.LAB.items()}
rob = []
for _, r in AG.iterrows():
    c, cond = col_of[r.metric], cond_of[r.condition]
    a = fp_pm[fp_pm.condition == cond].set_index('participant')[c].dropna(); b = im_mt[im_mt.condition == cond].set_index('participant')[c].dropna()
    idx = a.index.intersection(b.index); x, y = a[idx].values, b[idx].values; n = len(idx)
    z = np.arctanh(r.pearson_r); se = 1 / np.sqrt(n - 3)
    loo = [stats.pearsonr(np.delete(x, i), np.delete(y, i))[0] for i in range(n)]
    rob.append(dict(metric=r.metric, condition=r.condition, n=n, r=r.pearson_r, ci_low=np.tanh(z - 1.96 * se),
                    ci_high=np.tanh(z + 1.96 * se), p=r.pearson_p, loo_min=min(loo), loo_max=max(loo)))
ROB = pd.DataFrame(rob)
# Benjamini-Hochberg FDR across all 40 participant-level correlations
o = np.argsort(ROB.p.values); m = len(o); q = np.empty(m); run = 1.0
for rank, i in zip(range(m, 0, -1), o[::-1]):
    run = min(run, ROB.p.values[i] * m / rank); q[i] = run
ROB['q_fdr'] = q
ROB.to_csv(OUT / 'E_correlation_robustness.csv', index=False)
print(ROB[ROB.metric.isin(['Rambling RMS ML', 'Trembling RMS ML', 'Trembling RMS AP'])].round(3).to_string(index=False))

# ============================================================================ B3. accelerometer vs gyroscope angle by band
print('B3. Accelerometer-derived vs gyroscope-integrated angle ...', flush=True)
band_rows = []
for cond in rt.CONDITIONS:
    for par in rt.PARTICIPANTS:
        for tr in rt.TRIAL_MAP[cond]:
            if (par, tr) in rt.EXCLUDE_TRIALS: continue          # same trial set as the primary analysis
            g = rt.imu_trial(cond, par, tr)
            if g is None: continue
            ax_, ay_, az_ = (g[c].to_numpy(float) for c in ('cervical_acc_x', 'cervical_acc_y', 'cervical_acc_z'))
            G = np.mean(np.sqrt(ax_ ** 2 + ay_ ** 2 + az_ ** 2))
            for axn, a, w in [('AP', az_ / G, -np.radians(g.cervical_gyro_y.to_numpy(float))),
                              ('ML', ay_ / G, np.radians(g.cervical_gyro_z.to_numpy(float)))]:
                for lo, hi in [(0.1, 0.5), (0.5, 2.0)]:
                    ang = RA.bp(np.cumsum(w) / rt.FS_IMU, lo, hi, fs=rt.FS_IMU); acc = RA.bp(a, lo, hi, fs=rt.FS_IMU)
                    band_rows.append(dict(participant=par, condition=cond, trial=tr, axis=axn, band=f'{lo}-{hi} Hz',
                                          r=np.corrcoef(acc, ang)[0, 1], rms_ratio=acc.std() / ang.std()))
BB = pd.DataFrame(band_rows); BB.to_csv(OUT / 'B_accelerometer_vs_gyroscope_angle_by_band.csv', index=False)
BBs = BB.groupby(['band', 'axis'])[['r', 'rms_ratio']].quantile([.25, .5, .75]).unstack(); BBs.to_csv(OUT / 'B_accelerometer_vs_gyroscope_summary.csv')
print(BB.groupby(['band', 'axis'])[['r', 'rms_ratio']].median().round(2))
print('Done. Outputs in:', OUT)
