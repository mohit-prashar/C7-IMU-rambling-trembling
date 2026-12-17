import sys, json, math
from pathlib import Path
import numpy as np, pandas as pd
from scipy import signal, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FP_DIR, IMU_DIR, RESULTS_DIR, check_paths, imu_file
import rt_core as rt
import rotational_analysis as RA

check_paths(); rt.require_demographics()
OUT = RESULTS_DIR
for sub in ('rambling_trembling', 'rotational', 'fast_component'): (OUT / sub).mkdir(parents=True, exist_ok=True)
RT, ROT, BR = OUT / 'rambling_trembling', OUT / 'rotational', OUT / 'fast_component'
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 30)

# ============================================================================ A. RAMBLING-TREMBLING
print('A. Rambling-trembling: processing force-plate and IMU trials ...', flush=True)
FP_ALL, IM = rt.build_trial_metrics()
FP_ALL.to_csv(RT / 'force_plate_trial_metrics.csv', index=False); IM.to_csv(RT / 'imu_trial_metrics.csv', index=False)
# mass check: force-plate trials with body weight partly off the measuring plate are excluded from every analysis
FAILED = set(map(tuple, FP_ALL[~FP_ALL.mass_qc_pass][['participant', 'trial']].values))
FP_ALL[~FP_ALL.mass_qc_pass][['participant', 'condition', 'trial', 'mass_fp', 'mass_dev_pct']].to_csv(
    RT / 'mass_check_excluded_trials.csv', index=False)
print(f'   mass check: {len(FAILED)} force-plate trials excluded', flush=True)
FP = FP_ALL[FP_ALL.mass_qc_pass]
in_fp = lambda T: T[[(p, t) not in FAILED for p, t in zip(T.participant, T.trial)]]
fp_pm, im_pm = rt.participant_means(FP), rt.participant_means(IM)                 # IMU: all trials
im_pm_matched = rt.participant_means(in_fp(IM))                                   # IMU: trials valid on both devices
fp_pm.to_csv(RT / 'force_plate_participant_means.csv', index=False); im_pm.to_csv(RT / 'imu_participant_means.csv', index=False)
im_pm_matched.to_csv(RT / 'imu_participant_means_matched_trials.csv', index=False)

# implementation check (quiet stance)
q = fp_pm[fp_pm.condition == 'quiet']; qt = FP[FP.condition == 'quiet']
iep = q.participant.map((qt.n_iep_ap / qt.duration).groupby(qt.participant).mean())
VAL = pd.DataFrame([
    dict(check='Rambling mean frequency AP (Hz)', mean=q.r_mf_ap.mean(), sd=q.r_mf_ap.std()),
    dict(check='Trembling mean frequency AP (Hz)', mean=q.tr_mf_ap.mean(), sd=q.tr_mf_ap.std()),
    dict(check='Trembling-GRF correlation AP', mean=q.trem_grf_ap.mean(), sd=q.trem_grf_ap.std()),
    dict(check='Trembling-GRF correlation ML', mean=q.trem_grf_ml.mean(), sd=q.trem_grf_ml.std()),
    dict(check='Equilibrium-point rate AP (Hz)', mean=iep.mean(), sd=iep.std())])
VAL.to_csv(RT / 'quiet_stance_implementation_check.csv', index=False)

ANOVA_FP = [('cop_rms_ap', 'CoP RMS AP'), ('cop_rms_ml', 'CoP RMS ML'), ('cop_path', 'Path length'),
            ('r_rms_ap', 'Rambling RMS AP'), ('r_rms_ml', 'Rambling RMS ML'), ('tr_rms_ap', 'Trembling RMS AP'),
            ('tr_rms_ml', 'Trembling RMS ML'), ('tr_ratio_ap', 'Trembling:rambling ratio AP'),
            ('tr_ratio_ml', 'Trembling:rambling ratio ML'), ('r_mf_ap', 'Rambling mean frequency AP'),
            ('tr_mf_ap', 'Trembling mean frequency AP')]
ANOVA_IMU = [('tilt_rms_ap', 'Tilt RMS AP'), ('tilt_rms_ml', 'Tilt RMS ML'), ('r_rms_ap', 'Rambling-like RMS AP'),
             ('r_rms_ml', 'Rambling-like RMS ML'), ('tr_rms_ap', 'Trembling-like RMS AP'),
             ('tr_rms_ml', 'Trembling-like RMS ML'), ('tr_ratio_ap', 'Trembling:rambling-like ratio AP'),
             ('tr_ratio_ml', 'Trembling:rambling-like ratio ML'), ('r_mf_ap', 'Rambling-like mean frequency AP'),
             ('tr_mf_ap', 'Trembling-like mean frequency AP')]
rows = []
for pm, mets, dev in [(fp_pm, ANOVA_FP, 'Force plate'), (im_pm, ANOVA_IMU, 'C7 IMU')]:
    for col, lab in mets:
        a = rt.rm_anova(rt.wide(pm, col))
        rows.append(dict(device=dev, metric=lab, n=a['n'], F=a['F'], df1=a['df1'], df2=a['df2'], gg_epsilon=a['gg_eps'],
                         df1_gg=a['df1_gg'], df2_gg=a['df2_gg'], p_uncorrected=a['p_unc'], p_gg=a['p_gg'], eta2G=a['eta2G']))
ANOVA = pd.DataFrame(rows); ANOVA.to_csv(RT / 'S1A_condition_anova.csv', index=False)

RMS4 = [('r_rms_ap', 'Rambling{} RMS AP'), ('r_rms_ml', 'Rambling{} RMS ML'), ('tr_rms_ap', 'Trembling{} RMS AP'),
        ('tr_rms_ml', 'Trembling{} RMS ML')]                        # the four primary decomposition metrics, both devices
PH = pd.concat([rt.posthoc_vs_quiet(fp_pm, [(c, l.format('')) for c, l in RMS4], 'Force plate'),
                rt.posthoc_vs_quiet(im_pm, [(c, l.format('-like')) for c, l in RMS4], 'C7 IMU')], ignore_index=True)
PH.to_csv(RT / 'S1B_posthoc_vs_quiet.csv', index=False)

ICC_M = [('tilt_rms_ap', 'Tilt RMS AP'), ('tilt_rms_ml', 'Tilt RMS ML'), ('r_rms_ap', 'Rambling-like RMS AP'),
         ('r_rms_ml', 'Rambling-like RMS ML'), ('tr_rms_ap', 'Trembling-like RMS AP'), ('tr_rms_ml', 'Trembling-like RMS ML'),
         ('r_mf_ap', 'Rambling-like mean frequency AP'), ('tr_mf_ap', 'Trembling-like mean frequency AP')]
rows = []
for col, lab in ICC_M:
    for cond in rt.CONDITIONS:
        w = IM[IM.condition == cond].pivot_table(index='participant', columns='trial', values=col).dropna()
        icc, lo, hi, n = rt.icc31(w.values)
        rows.append(dict(device='C7 IMU', metric=lab, condition=rt.LAB[cond], n=n, ICC3_1=icc, ci_low=lo, ci_high=hi))
ICC = pd.DataFrame(rows); ICC.to_csv(RT / 'S1C_icc_reliability.csv', index=False)

PAIRS = [('r_rms_ap', 'Rambling RMS AP'), ('r_rms_ml', 'Rambling RMS ML'), ('tr_rms_ap', 'Trembling RMS AP'),
         ('tr_rms_ml', 'Trembling RMS ML'), ('tr_ratio_ap', 'Trembling:rambling ratio AP'),
         ('tr_ratio_ml', 'Trembling:rambling ratio ML'), ('r_mf_ap', 'Rambling mean frequency AP'),
         ('tr_mf_ap', 'Trembling mean frequency AP')]
AGR = rt.agreement(fp_pm, im_pm_matched, PAIRS); AGR.to_csv(RT / 'S1D_imu_force_plate_agreement.csv', index=False)
# sensitivity: agreement when the trials that failed the mass check are kept
AGR_ALL = rt.agreement(rt.participant_means(FP_ALL), im_pm, PAIRS)
AGR_ALL.to_csv(RT / 'agreement_sensitivity_including_mass_check_failures.csv', index=False)

# ============================================================================ B. ROTATIONAL (Hof M1/M2)
print('B. Rotational analysis (Hof M1/M2) ...', flush=True)
demo_csv = ROT / 'demographics_mass.csv'; rt.DEMOGRAPHICS[['par', 'mass_kg']].to_csv(demo_csv, index=False)
R = RA.main(FP_DIR, IMU_DIR, ROT / 'model_outputs', demo_csv)

# --- sensitivity: gyroscope axes rotated to align with gravity (the sensor was inclined on the vest)
def _rot_to(u, t):
    u = u / np.linalg.norm(u); t = t / np.linalg.norm(t); v = np.cross(u, t); c = float(np.dot(u, t)); s = np.linalg.norm(v)
    if s < 1e-12: return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)

D0 = R['D'].copy(); rows, tilts = [], []
for cond, spec in RA.IMU_SPECS.items():
    df = pd.read_csv(imu_file(spec['imu']))
    pc = 'Participant' if 'Participant' in df.columns else 'participant'; tc = 'Trial' if 'Trial' in df.columns else 'trial'
    df['pnum'] = df[pc].astype(str).str.extract(r'(\d+)')[0].astype(int)
    for (par, tr), g in df.groupby(['pnum', tc]):
        if par not in RA.INCLUDED or tr not in spec['trials']: continue
        g = g.sort_values('time')
        A = g[['cervical_acc_x', 'cervical_acc_y', 'cervical_acc_z']].to_numpy(float)
        Wg = g[['cervical_gyro_x', 'cervical_gyro_y', 'cervical_gyro_z']].to_numpy(float)
        up = A.mean(0); Wa = Wg @ _rot_to(up, np.array([-1.0, 0, 0])).T        # sensor 'up' is -x in this dataset
        tilts.append(dict(par=par, condition=cond, tr=tr, inclination_deg=np.degrees(np.arccos(-up[0] / np.linalg.norm(up)))))
        r = dict(par=par, condition=cond, tr=tr)
        for j, ax in [(0, 'yaw'), (2, 'roll'), (1, 'pitch')]:
            v = Wa[:, j] - np.median(Wa[:, j]); v = RA.epoch(RA.to100(v, RA.FS_IMU))
            r[f'c7_{ax}_high'] = RA.rms(RA.bp(v, *RA.HI)); r[f'c7_{ax}_broad'] = RA.rms(RA.bp(v, *RA.BROAD))
        rows.append(r)
TILT = pd.DataFrame(tilts); TILT.to_csv(ROT / 'sensor_inclination_by_trial.csv', index=False)
A_ = pd.DataFrame(rows); c7 = [c for c in A_.columns if c.startswith('c7_')]
Da = D0.drop(columns=c7).merge(A_, on=['par', 'condition', 'tr'], how='left')
D0_imu = R['D_imu'].copy(); Da_imu = D0_imu.drop(columns=c7).merge(A_, on=['par', 'condition', 'tr'], how='left')

def rot_summary(D, D_imu, label):
    """D: trials that passed the mass check (models with M1/M2/CoP); D_imu: all trials with IMU data (C7-only)."""
    zc = [c for c in D.columns if c.endswith(('_high', '_broad')) and D[c].dtype != object]
    CP = RA.coupling(RA.within_z(D, zc))
    D = D.copy(); D['log_m2_over_m1'] = np.log(D.m2_high / D.m1_high); D['m2_share'] = D.m2_high / (D.m2_high + D.m1_high)
    MS, _, _ = RA.mechanism_share(D, RA.within_z(D, zc + ['log_m2_over_m1', 'm2_share']))
    PM, CINT, _ = RA.c7_reorg(D_imu)
    tot = PM.c7_yaw_high + PM.c7_roll_high + PM.c7_pitch_high
    SH = pd.DataFrame({'base': PM.base, 'yaw': PM.c7_yaw_high / tot, 'roll': PM.c7_roll_high / tot,
                       'pitch': PM.c7_pitch_high / tot}).groupby('base').mean().reindex(RA.TASK_ORDER)
    return CP.assign(axes=label), MS.assign(axes=label), SH.assign(axes=label), dict(axes=label, **CINT)

o, a = rot_summary(D0, D0_imu, 'sensor frame (primary)'), rot_summary(Da, Da_imu, 'gravity-aligned (sensitivity)')
pd.concat([o[0], a[0]]).to_csv(ROT / 'coupling_models_sensor_vs_gravity_aligned.csv', index=False)
pd.concat([o[1], a[1]]).to_csv(ROT / 'mechanism_share_sensor_vs_gravity_aligned.csv', index=False)
pd.concat([o[2], a[2]]).to_csv(ROT / 'axis_shares_sensor_vs_gravity_aligned.csv')
pd.DataFrame([o[3], a[3]]).to_csv(ROT / 'axis_by_stance_interaction_sensor_vs_gravity_aligned.csv', index=False)

# --- sensitivity: excluding the two ~51 Hz participants (P1, P3)
rows = []
for lab, d in [('all participants', D0), ('excluding P1 and P3 (~51 Hz IMU)', D0[~D0.par.isin([1, 3])])]:
    zc = [c for c in d.columns if c.endswith(('_high', '_broad')) and d[c].dtype != object]
    r = RA.cluster_ols(RA.within_z(d, zc), 'm2_high_wz', ['c7_roll_high_wz', 'cop_rms_high_wz', 'cop_vel_high_wz']).iloc[0]
    rows.append(dict(analysis=lab, beta=r.beta, ci_low=r.ci_low, ci_high=r.ci_high, p=r.p, n=int(r.n), clusters=int(r.clusters)))
SR = pd.DataFrame(rows); SR.to_csv(ROT / 'sensitivity_sampling_rate.csv', index=False)

# --- the rotational analysis must exclude exactly the same trials
F_inv = R['F']
rot_failed = set(map(tuple, F_inv[F_inv.usable & ~F_inv.mass_qc_pass][['par', 'tr']].astype(int).values))
assert rot_failed == FAILED, f'mass-check lists differ: {sorted(rot_failed ^ FAILED)}'

# ============================================================================ C. FAST-COMPONENT ANALYSIS
print('C. Fast-component analysis ...', flush=True)
def _lp(x, fc, fs, order=4):
    b, a_ = signal.butter(order, fc / (fs / 2), btype='low'); return signal.filtfilt(b, a_, np.asarray(x, float))

def _slow_fast(x100):
    x = np.asarray(x100, float); x = x - x.mean(); return RA.rms(_lp(x, RA.HI[0], RA.FS)), RA.rms(RA.bp(x, *RA.HI))

def _fp_cop_axes(par, tr):
    p = FP_DIR / f'Par {par}' / f'Trial{tr:02d}.csv'
    if not p.exists(): return None
    fp = RA.read_fp(p)
    if len(fp) < int(RA.EPOCH[1] * RA.FS_FP) + 50: return None
    if tr in (6, 7, 8):
        fz1, fz4 = fp.A1_Fz.to_numpy(float), fp.A4_Fz.to_numpy(float); den = (fz1 + fz4).copy(); den[np.abs(den) < 1e-9] = np.nan
        cml = (fz1 * fp.A1_Cy.to_numpy(float) + fz4 * fp.A4_Cy.to_numpy(float)) / den
        cap = (fz1 * fp.A1_Cx.to_numpy(float) + fz4 * fp.A4_Cx.to_numpy(float)) / den
    else:
        cml, cap = fp.A1_Cy.to_numpy(float), fp.A1_Cx.to_numpy(float)
    out = {}
    for lbl, c in [('ml', cml), ('ap', cap)]:
        if not np.isfinite(c).all(): c = pd.Series(c).interpolate(limit_direction='both').to_numpy()
        out[lbl] = RA.epoch(RA.to100(_lp(c, 10.0, RA.FS_FP), RA.FS_FP))
    return out

rows = []
for cond, spec in RA.IMU_SPECS.items():
    for par in RA.INCLUDED:
        for tr in spec['trials']:
            if (par, tr) in RA.CORRUPT_FP: continue
            g = rt.imu_trial(spec['imu'], par, tr)
            sig = RA.fp_signals(FP_DIR, par, tr); cops = _fp_cop_axes(par, tr)
            if g is None or sig is None or cops is None: continue
            t_ap, t_ml = rt.tilt_from_trial(g)
            sML, fML = _slow_fast(RA.epoch(RA.to100(t_ml, RA.FS_IMU))); sAP, fAP = _slow_fast(RA.epoch(RA.to100(t_ap, RA.FS_IMU)))
            gml = g.cervical_gyro_z.to_numpy(float); roll = RA.epoch(RA.to100(gml - np.median(gml), RA.FS_IMU))
            m = RA.mechanism(sig, rt.MASS_KG[par]); cml = cops['ml'] - cops['ml'].mean(); cap = cops['ap'] - cops['ap'].mean()
            rows.append(dict(par=par, condition=cond, tr=tr, c7_slowML=sML, c7_fastML=fML, c7_slowAP=sAP, c7_fastAP=fAP,
                             c7_roll_high=RA.rms(RA.bp(roll, *RA.HI)), m1_high=m['m1_high'], m2_high=m['m2_high'],
                             cop_rms_high=m['cop_rms_high'], cop_vel_high=m['cop_vel_high'],
                             fp_slowML=RA.rms(_lp(cml, RA.HI[0], RA.FS)), fp_fastML=RA.rms(RA.bp(cml, *RA.HI)),
                             fp_slowAP=RA.rms(_lp(cap, RA.HI[0], RA.FS)), fp_fastAP=RA.rms(RA.bp(cap, *RA.HI)),
                             cop_vel_ap=float(np.mean(np.abs(np.gradient(RA.bp(cap, *RA.HI), 1 / RA.FS)))),
                             ))
BF = pd.DataFrame(rows); BF['mass_qc_pass'] = [(p, t) not in FAILED for p, t in zip(BF.par, BF.tr)]
BF.to_csv(BR / 'fast_component_trial_features.csv', index=False)
BD = BF[BF.mass_qc_pass].copy(); BD['log_m2_over_m1'] = np.log(BD.m2_high / BD.m1_high)
zc = ['c7_slowML', 'c7_fastML', 'c7_slowAP', 'c7_fastAP', 'c7_roll_high', 'm1_high', 'm2_high', 'cop_rms_high',
      'cop_vel_high', 'cop_vel_ap', 'fp_slowML', 'fp_fastML', 'fp_slowAP', 'fp_fastAP', 'log_m2_over_m1']
BZ = RA.within_z(BD, zc)
co = lambda y, xs, term: RA.cluster_ols(BZ, y, xs).set_index('term').loc[term]
def _r2(xs):
    d = BZ[['c7_fastML_wz', *xs]].dropna(); X = np.column_stack([np.ones(len(d))] + [d[x] for x in xs]); y = d.c7_fastML_wz.to_numpy()
    return 1 - np.sum((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2) / np.sum((y - y.mean()) ** 2)
b_m2 = co('c7_fastML_wz', ['fp_fastML_wz', 'cop_vel_high_wz', 'm2_high_wz'], 'm2_high_wz')
b_lr = co('c7_fastML_wz', ['fp_fastML_wz', 'cop_vel_high_wz', 'log_m2_over_m1_wz'], 'log_m2_over_m1_wz')
wp_m2, _ = RA.wild_boot_p(BZ, 'c7_fastML_wz', ['fp_fastML_wz', 'cop_vel_high_wz', 'm2_high_wz'], 'm2_high_wz')
wp_lr, _ = RA.wild_boot_p(BZ, 'c7_fastML_wz', ['fp_fastML_wz', 'cop_vel_high_wz', 'log_m2_over_m1_wz'], 'log_m2_over_m1_wz')
b_xml = co('c7_fastML_wz', ['fp_fastML_wz', 'cop_vel_high_wz', 'c7_fastAP_wz', 'm2_high_wz'], 'm2_high_wz')
b_xap = co('c7_fastAP_wz', ['fp_fastAP_wz', 'cop_vel_ap_wz', 'c7_fastML_wz', 'm2_high_wz'], 'm2_high_wz')
b_ap = co('c7_fastAP_wz', ['fp_fastAP_wz', 'cop_vel_ap_wz', 'm2_high_wz'], 'm2_high_wz')
r2_cop, r2_full = _r2(['fp_fastML_wz', 'cop_vel_high_wz']), _r2(['fp_fastML_wz', 'cop_vel_high_wz', 'm2_high_wz'])
r_red = float(BZ[['c7_fastML_wz', 'c7_roll_high_wz']].corr().iloc[0, 1])
FASTC = pd.DataFrame([
    dict(model='M2 -> C7 fast-ML | CoP fast-ML RMS, CoP velocity', beta=b_m2.beta, ci_low=b_m2.ci_low, ci_high=b_m2.ci_high, p=b_m2.p, wild_p=wp_m2),
    dict(model='log(M2/M1) -> C7 fast-ML | CoP fast-ML RMS, CoP velocity', beta=b_lr.beta, ci_low=b_lr.ci_low, ci_high=b_lr.ci_high, p=b_lr.p, wild_p=wp_lr),
    dict(model='Cross-plane: M2 -> C7 fast-ML | fast-AP', beta=b_xml.beta, ci_low=b_xml.ci_low, ci_high=b_xml.ci_high, p=b_xml.p, wild_p=np.nan),
    dict(model='Cross-plane: M2 -> C7 fast-AP | fast-ML', beta=b_xap.beta, ci_low=b_xap.ci_low, ci_high=b_xap.ci_high, p=b_xap.p, wild_p=np.nan),
    dict(model='M2 -> C7 fast-AP (no cross-plane adjustment)', beta=b_ap.beta, ci_low=b_ap.ci_low, ci_high=b_ap.ci_high, p=b_ap.p, wild_p=np.nan)])
FASTC.to_csv(BR / 'fast_component_models.csv', index=False)
pd.DataFrame([dict(n_trials=len(BD), R2_cop_only=r2_cop, R2_with_M2=r2_full, delta_R2=r2_full - r2_cop,
                   within_cell_r_fastML_tilt_vs_roll=r_red)]).to_csv(BR / 'fast_component_variance_and_redundancy.csv', index=False)

# ============================================================================ D. KEY RESULTS
print('D. Collecting key results ...', flush=True)
TS = R['TS'].set_index('metric'); PW = R['PW']; CP = R['CP']; MET = R['MET'].set_index('model'); SENS = R['SENS']
MS = R['MS']; MSST = R['MSST']; CINT = R['CINT']; SP = R['SP']; PL = R['PL']; prim = R['prim']
an = lambda dev, m: ANOVA[(ANOVA.device == dev) & (ANOVA.metric == m)].iloc[0]
ag = lambda T, m, c, k='pearson_r': T[(T.metric == m) & (T.condition == c)].iloc[0][k]
s = lambda x, d=3: (f'{x:.{d}f}'.replace('0.', '.', 1) if abs(x) < 1 else f'{x:.{d}f}').replace('-', '−')
joint = CP[CP.model.str.startswith('AXIS-JOINT')].set_index('term')
def dz_range(m):
    d = PH[(PH.device == 'Force plate') & (PH.metric == m)].dz; return f'{d.min():.2f}–{d.max():.2f}'
def icc_range(ms):
    d = ICC[ICC.metric.isin(ms)].ICC3_1; return f'{s(d.min())}–{s(d.max())}'
rng = lambda T, m: f"{s(T[T.metric == m].pearson_r.min(), 2)} to {s(T[T.metric == m].pearson_r.max(), 2)}"
fa, fl = an('Force plate', 'Rambling RMS AP'), an('Force plate', 'Rambling RMS ML')
ta, tl = an('Force plate', 'Trembling RMS AP'), an('Force plate', 'Trembling RMS ML')
ims = {k: an('C7 IMU', k) for k in ['Rambling-like RMS AP', 'Rambling-like RMS ML', 'Trembling-like RMS AP', 'Trembling-like RMS ML']}
shares = o[2]; shares_a = a[2]
side = SENS[SENS.analysis.str.startswith('side')].set_index('variant')
pend = SENS[SENS.analysis.isin(['mass QC', 'pendulum length'])]
ms_prim = MS[(MS.outcome == 'log(M2/M1)') & (MS.model == '+ band-matched CoP')].iloc[0]
share_st = MSST[MSST.metric == 'm2_share']
ga_cp = a[0]; ga_prim = ga_cp[(ga_cp.model.str.startswith('PRIMARY')) & (ga_cp.term == 'c7_roll_high_wz')].iloc[0]
ga_joint = ga_cp[ga_cp.model.str.startswith('AXIS-JOINT')].set_index('term').loc['c7_roll_high_wz']
nf = json.load(open(ROT / 'model_outputs' / 'qc_summary.json'))['m2_noise_floor_mm_median']
N = [
 ('Rambling-trembling', 'Quiet rambling mean frequency AP (Hz)', f'{VAL.iloc[0]["mean"]:.3f}±{VAL.iloc[0].sd:.3f}'),
 ('Rambling-trembling', 'Quiet trembling mean frequency AP (Hz)', f'{VAL.iloc[1]["mean"]:.3f}±{VAL.iloc[1].sd:.3f}'),
 ('Rambling-trembling', 'Trembling-GRF r AP / ML', f'+{VAL.iloc[2]["mean"]:.3f}±{VAL.iloc[2].sd:.3f} / +{VAL.iloc[3]["mean"]:.3f}±{VAL.iloc[3].sd:.3f}'),
 ('Rambling-trembling', 'Equilibrium-point rate (Hz)', f'{VAL.iloc[4]["mean"]:.2f}±{VAL.iloc[4].sd:.2f}'),
 ('Rambling-trembling', 'Path length quiet / OFR / OFL (mm)',
  ' / '.join(f"{fp_pm[fp_pm.condition == c].cop_path.mean():.1f}±{fp_pm[fp_pm.condition == c].cop_path.std():.1f}" for c in ['quiet', 'onefoot_right', 'onefoot_left'])),
 ('Rambling-trembling', 'Rambling RMS AP ANOVA', f'n={fa.n}; F({fa.df1_gg:.2f},{fa.df2_gg:.2f})={fa.F:.2f}, p={s(fa.p_gg)}, η²G={s(fa.eta2G)}'),
 ('Rambling-trembling', 'Rambling RMS ML ANOVA', f'n={fl.n}; F({fl.df1_gg:.2f},{fl.df2_gg:.2f})={fl.F:.2f}, p={fl.p_gg:.1e}, η²G={s(fl.eta2G)}'),
 ('Rambling-trembling', 'Trembling RMS AP ANOVA', f'n={ta.n}; F({ta.df1_gg:.2f},{ta.df2_gg:.2f})={ta.F:.2f}, p={s(ta.p_gg)}, η²G={s(ta.eta2G)}'),
 ('Rambling-trembling', 'Trembling RMS ML ANOVA', f'n={tl.n}; F({tl.df1_gg:.2f},{tl.df2_gg:.2f})={tl.F:.2f}, p={tl.p_gg:.1e}, η²G={s(tl.eta2G)}'),
 ('Rambling-trembling', 'ML rambling dz (quiet vs each)', dz_range('Rambling RMS ML')),
 ('Rambling-trembling', 'ML trembling dz (quiet vs each)', dz_range('Trembling RMS ML')),
 ('Rambling-trembling', 'C7 F (η²G): rambling-like AP / ML, trembling-like AP / ML',
  ' / '.join(f'{v.F:.2f} ({s(v.eta2G)})' for v in ims.values()) + f'; max GG p={max(v.p_gg for v in ims.values()):.1e}'),
 ('Rambling-trembling', 'ICC trembling-like mean frequency AP', icc_range(['Trembling-like mean frequency AP'])),
 ('Rambling-trembling', 'ICC trembling-like RMS ML', icc_range(['Trembling-like RMS ML'])),
 ('Rambling-trembling', 'ICC tilt RMS (AP and ML)', icc_range(['Tilt RMS AP', 'Tilt RMS ML'])),
 ('Rambling-trembling', 'ICC rambling-like mean frequency AP', icc_range(['Rambling-like mean frequency AP'])),
 ('Rambling-trembling', 'Rambling RMS ML agreement r (ρ): quiet / OFR / OFL',
  ' / '.join(f"{s(ag(AGR, 'Rambling RMS ML', c), 2)} ({s(ag(AGR, 'Rambling RMS ML', c, 'spearman_rho'), 2)})" for c in ['Quiet', 'One-Foot R', 'One-Foot L'])),
 ('Rambling-trembling', 'Rambling RMS ML agreement r (p), all conditions Q / TR / TL / OFR / OFL',
  ' / '.join(f"{s(ag(AGR, 'Rambling RMS ML', c), 2)} ({s(ag(AGR, 'Rambling RMS ML', c, 'pearson_p'))})" for c in ['Quiet', 'Tandem R', 'Tandem L', 'One-Foot R', 'One-Foot L'])),
 ('Rambling-trembling', 'Trembling RMS ML r range', rng(AGR, 'Trembling RMS ML')),
 ('Rambling-trembling', 'Trembling RMS AP r range (significant conditions listed)',
  rng(AGR, 'Trembling RMS AP') + '; significant: ' + ', '.join(AGR[(AGR.metric == 'Trembling RMS AP') & (AGR.pearson_p < .05)].condition)),
 ('Rambling-trembling', 'Mass check: force-plate trials excluded', f'{len(FAILED)}: ' + ', '.join(f'P{p} T{t}' for p, t in sorted(FAILED))),
 ('Rambling-trembling', 'Participants per condition, force plate (Q/TR/TL/OFR/OFL)', ' / '.join(str(fp_pm[fp_pm.condition == c].participant.nunique()) for c in rt.CONDITIONS)),
 ('Rambling-trembling', 'Sensitivity incl. mass-check failures: rambling RMS ML r, Q / TR / TL / OFR / OFL',
  ' / '.join(s(ag(AGR_ALL, 'Rambling RMS ML', c), 2) for c in ['Quiet', 'Tandem R', 'Tandem L', 'One-Foot R', 'One-Foot L'])),
 ('Rambling-trembling', 'Sensitivity incl. mass-check failures: trembling RMS ML / AP r ranges', rng(AGR_ALL, 'Trembling RMS ML') + ' / ' + rng(AGR_ALL, 'Trembling RMS AP')),
 ('Rotational', 'Rotational trials after QC', str(R['qc']['analysis_n_primary'])),
 ('Rotational', 'M2 RMS bilateral / tandem / single-leg (mm)',
  ' / '.join(f"{TS.loc['m2_high', c + '_mean']:.3f}±{TS.loc['m2_high', c + '_sd']:.3f}" for c in RA.TASK_ORDER)),
 ('Rotational', 'M2 adjacent Holm p', ' / '.join(s(PW[(PW.metric == 'm2_high') & (PW.contrast == c)].holm_p.iloc[0], 5) for c in ['tandem-bilateral', 'onefoot-tandem'])),
 ('Rotational', 'M2 noise floor (mm)', f'{nf:.4f}'),
 ('Rotational', 'C7 roll RMS (°/s)',
  ' / '.join(f"{TS.loc['c7_roll_high', c + '_mean']:.3f}±{TS.loc['c7_roll_high', c + '_sd']:.3f}" for c in RA.TASK_ORDER)),
 ('Rotational', 'Primary roll -> M2',
  f"β={s(prim.beta)}, 95% CI {s(prim.ci_low)}–{prim.ci_high:.3f}, p={s(prim.p, 4)}; wild p={s(R['wild_p'], 4)}"),
 ('Rotational', 'Joint-axis model: roll / pitch / yaw',
  ' / '.join(f"β={s(joint.loc[f'c7_{x}_high_wz'].beta)} p={s(joint.loc[f'c7_{x}_high_wz'].p, 4)}" for x in ['roll', 'pitch', 'yaw'])),
 ('Rotational', 'Unadjusted slopes M2 vs M1 (difference p)', f"{s(SP['beta_M2'])} vs {s(SP['beta_M1'])} (p={s(SP['p_difference'])})"),
 ('Rotational', 'Roll -> log(M2/M1) | CoP',
  f"β={s(ms_prim.beta)}, 95% CI {s(ms_prim.ci_low)}–{s(ms_prim.ci_high)}, p={s(ms_prim.p, 4)}; wild p={s(R['ms_wp'], 4)}"),
 ('Rotational', 'M2/(M1+M2) bilateral / tandem / single-leg (Friedman p; T->S Holm p)',
  f"{s(share_st.bilateral_mean.iloc[0])} / {s(share_st.tandem_mean.iloc[0])} / {s(share_st.onefoot_mean.iloc[0])} (p={s(share_st.friedman_p.iloc[0], 4)}; p={s(share_st[share_st.contrast == 'onefoot-tandem'].holm_p.iloc[0], 4)})"),
 ('Rotational', 'LOSO R²: stance / +CoP / +C7', ' / '.join(s(MET.loc[m, 'r2']) for m in ['task_only', 'task_plus_cop', 'task_plus_cop_plus_c7'])),
 ('Rotational', 'LOSO MAE', ' / '.join(s(MET.loc[m, 'mae']) for m in ['task_only', 'task_plus_cop', 'task_plus_cop_plus_c7'])),
 ('Rotational', 'Within-condition R²: +CoP -> +C7', f"{s(MET.loc['task_plus_cop', 'r2_within_condition'])} -> {s(MET.loc['task_plus_cop_plus_c7', 'r2_within_condition'])}"),
 ('Rotational', 'Share of LOSO gain retained after within-cell C7 shuffle', f"{PL['pct_from_participant_level']:.0f}%"),
 ('Rotational', 'Axis x stance interaction', f"F={CINT['F']:.2f}, p={CINT['p']:.1e}, partial η²={s(CINT['partial_eta2'])}"),
 ('Rotational', 'Roll share bilateral -> single-leg; pitch share',
  f"{s(shares.loc['bilateral', 'roll'])} -> {s(shares.loc['onefoot', 'roll'])}; {s(shares.loc['bilateral', 'pitch'])} -> {s(shares.loc['onefoot', 'pitch'])}"),
 ('Rotational', 'Gravity-aligned: primary roll; joint roll; roll share',
  f"β={s(ga_prim.beta)} p={s(ga_prim.p, 4)}; β={s(ga_joint.beta)} p={s(ga_joint.p, 4)}; {s(shares_a.loc['bilateral', 'roll'])} -> {s(shares_a.loc['onefoot', 'roll'])}"),
 ('Rotational', 'Pendulum length / mass-QC: roll β range (max p)', f"{s(pend.beta.min(), 2)} to {s(pend.beta.max(), 2)} (max p={s(pend.p.max(), 4)})"),
 ('Rotational', 'Side: left / right / interaction',
  f"β={side.loc['Left'].beta:.2f} p={s(side.loc['Left'].p, 4)} / β={s(side.loc['Right'].beta, 2)} p={s(side.loc['Right'].p)} / p={s(side.loc['side x C7 interaction'].p)}"),
 ('Fast component', 'M2 -> C7 fast-ML | CoP',
  f"β={s(b_m2.beta)}, 95% CI {s(b_m2.ci_low)}–{s(b_m2.ci_high)}, p={b_m2.p:.5f}; wild p={s(wp_m2, 4)}"),
 ('Fast component', 'R² CoP-only -> +M2 (ΔR²)', f'{s(r2_cop)} -> {s(r2_full)} ({s(r2_full - r2_cop)})'),
 ('Fast component', 'log(M2/M1) -> C7 fast-ML',
  f"β={s(b_lr.beta)}, 95% CI {s(b_lr.ci_low)}–{s(b_lr.ci_high)}, p={s(b_lr.p)}; wild p={s(wp_lr, 4)}"),
 ('Fast component', 'Cross-plane: M2 -> fast-ML | fast-AP; M2 -> fast-AP | fast-ML',
  f'β={s(b_xml.beta, 2)} p={b_xml.p:.5f}; β={s(b_xap.beta, 2)} p={s(b_xap.p, 2)}'),
 ('Fast component', 'M2 -> fast-AP without cross-plane adjustment', f'β={s(b_ap.beta, 2)}, p={b_ap.p:.1e}'),
 ('Fast component', 'Within-cell r(C7 fast-ML tilt, C7 roll)', s(r_red, 2)),
 ('Methods', 'Sensor inclination from vertical (deg), range', f"{TILT.inclination_deg.min():.0f}–{TILT.inclination_deg.max():.0f}"),
 ('Sensitivity', 'Primary association excluding P1 and P3 (~51 Hz)', f"β={s(SR.iloc[1].beta)}, p={s(SR.iloc[1].p)}"),
]
NUM = pd.DataFrame(N, columns=['section', 'quantity', 'value'])
NUM.to_csv(OUT / 'key_results.csv', index=False)
pd.set_option('display.max_colwidth', 80)
print(NUM.to_string(index=False))
print(f'\nDone. Outputs in: {OUT}')
