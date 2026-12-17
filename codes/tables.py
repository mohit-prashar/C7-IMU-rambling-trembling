import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import TABLES_DIR, RESULTS_DIR
import rt_core as rt

RT = RESULTS_DIR / 'rambling_trembling'
if not (RT / 'S1A_condition_anova.csv').exists():
    raise SystemExit('Run analysis.py first.')
TABLES_DIR.mkdir(parents=True, exist_ok=True)
try:
    import docx
    from docx.shared import Pt, Cm
    from docx.enum.section import WD_ORIENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    HAVE_DOCX = True
except ImportError:
    HAVE_DOCX = False
    print('python-docx not installed: writing CSV only (pip install python-docx for Word tables).')

COND_LABELS = [rt.LAB[c] for c in rt.CONDITIONS]
fmt_p = lambda p: '<.001' if p < .001 else f'{p:.3f}'.replace('0.', '.', 1)
nz = lambda x, d=2: (f'{x:.{d}f}'.replace('0.', '.', 1) if abs(x) < 1 else f'{x:.{d}f}').replace('-', '−')   # true minus sign

# ----------------------------------------------------------------------------- Table 1
rt.require_demographics(); d = rt.DEMOGRAPHICS
T1 = pd.DataFrame({'Participant': [f'P{p:02d}' for p in d.par], 'Age (years)': d.age_years.map('{:.1f}'.format),
                   'Sex (M/F)': d.sex, 'Height (cm)': d.height_cm.map('{:.1f}'.format), 'Mass (kg)': d.mass_kg.map('{:.1f}'.format)})
T1.loc[len(T1)] = ['Mean (SD)', f'{d.age_years.mean():.1f} ({d.age_years.std():.1f})',
                   f"{(d.sex == 'F').sum()} F / {(d.sex == 'M').sum()} M",
                   f'{d.height_cm.mean():.1f} ({d.height_cm.std():.1f})', f'{d.mass_kg.mean():.1f} ({d.mass_kg.std():.1f})']
T1.to_csv(TABLES_DIR / 'Table1_participant_demographics.csv', index=False)

# ----------------------------------------------------------------------------- Table 2
fp_pm = pd.read_csv(RT / 'force_plate_participant_means.csv'); im_pm = pd.read_csv(RT / 'imu_participant_means.csv')
rows = []
for pm, dev, unit, dec, mets in [
        (fp_pm, 'Force plate', 'mm', None, [('cop_rms_ap', 'CoP RMS AP'), ('cop_rms_ml', 'CoP RMS ML'), ('cop_path', 'Path length'),
                                            ('r_rms_ap', 'Rambling RMS AP'), ('r_rms_ml', 'Rambling RMS ML'),
                                            ('tr_rms_ap', 'Trembling RMS AP'), ('tr_rms_ml', 'Trembling RMS ML')]),
        (im_pm, 'IMU (C7)', 'rad', 4, [('tilt_rms_ap', 'Tilt RMS AP'), ('tilt_rms_ml', 'Tilt RMS ML'),
                                       ('r_rms_ap', 'Rambling-like RMS AP'), ('r_rms_ml', 'Rambling-like RMS ML'),
                                       ('tr_rms_ap', 'Trembling-like RMS AP'), ('tr_rms_ml', 'Trembling-like RMS ML')])]:
    for col, lab in mets:
        r = {'Device': dev, 'Metric': lab, 'Units': unit}
        k = dec if dec is not None else (1 if col == 'cop_path' else 2)
        for c in rt.CONDITIONS:
            v = pm[pm.condition == c][col]; r[rt.LAB[c]] = f'{v.mean():.{k}f} ({v.std():.{k}f})'
        rows.append(r)
T2 = pd.DataFrame(rows); T2.to_csv(TABLES_DIR / 'Table2_descriptive_statistics.csv', index=False)

# ----------------------------------------------------------------------------- Supplementary Table 1 (parts A-D)
A = pd.read_csv(RT / 'S1A_condition_anova.csv')
SA = pd.DataFrame({'Device': A.device, 'Metric': A.metric, 'n': A.n, 'F': A.F.map('{:.2f}'.format),
                   'df (GG)': [f'{a:.2f}, {b:.2f}' for a, b in zip(A.df1_gg, A.df2_gg)], 'ε (GG)': A.gg_epsilon.map(lambda x: nz(x, 3)),
                   'p (GG)': A.p_gg.map(fmt_p), 'η²G': A.eta2G.map(lambda x: nz(x, 3))})
B = pd.read_csv(RT / 'S1B_posthoc_vs_quiet.csv')
SB = pd.DataFrame({'Device': B.device, 'Metric': B.metric, 'Comparison': B.comparison, 'n': B.n, 't': B.t.map(lambda x: nz(x, 2)),
                   'dz': B.dz.map(lambda x: nz(x, 2)), 'p (Bonferroni)': B.p_bonferroni.map(fmt_p)})
REV = RESULTS_DIR / 'robustness'
C = pd.read_csv(REV / 'D_reliability_both_devices.csv')
C['cell'] = [f'{nz(a, 2)} / {nz(b, 2)} ({c:.0f}%)' for a, b, c in zip(C.ICC3_1, C.ICC3_k, C.SEM_pct)]
SC = C.pivot_table(index=['device', 'metric'], columns='condition', values='cell', aggfunc='first').reindex(columns=COND_LABELS)
SC = SC.reindex(pd.MultiIndex.from_frame(C[['device', 'metric']].drop_duplicates())).reset_index().rename(
    columns={'device': 'Device', 'metric': 'Metric'}).fillna('–')
Dg = pd.read_csv(RT / 'S1D_imu_force_plate_agreement.csv')
RB = pd.read_csv(REV / 'E_correlation_robustness.csv')
Dg = Dg.merge(RB[['metric', 'condition', 'ci_low', 'ci_high', 'loo_min', 'loo_max', 'q_fdr']], on=['metric', 'condition'])
SD = pd.DataFrame({'Metric': Dg.metric, 'Condition': Dg.condition, 'n': Dg.n, 'Pearson r [95% CI]':
                   [f'{nz(r)} [{nz(a)}, {nz(b)}]' for r, a, b in zip(Dg.pearson_r, Dg.ci_low, Dg.ci_high)],
                   'p (r)': Dg.pearson_p.map(fmt_p), 'q (FDR)': Dg.q_fdr.map(fmt_p),
                   'r, leave-one-out range': [f'{nz(a)} to {nz(b)}' for a, b in zip(Dg.loo_min, Dg.loo_max)],
                   'Spearman ρ': Dg.spearman_rho.map(lambda x: nz(x, 2)), 'p (ρ)': Dg.spearman_p.map(fmt_p)})

# --- parts E-H: robustness analyses
E_ = pd.concat([pd.read_csv(REV / 'A_m2_force_integrated_com.csv'),
                pd.read_csv(REV / 'A2_participant_specific_pendulum_length.csv')], ignore_index=True)
SE = pd.DataFrame({'Centre-of-mass estimate': ['Single-link pendulum filter applied to CoP, L = 1.18 m (primary)',
                                               'Double integration of the ML ground-reaction force',
                                               'Single-link pendulum filter, participant-specific L'],
                   'C7 roll → M2, β [95% CI]': [f'{nz(b, 3)} [{nz(a, 3)}, {nz(c, 3)}]' for a, b, c in zip(E_.ci_low, E_.beta, E_.ci_high)],
                   'p': E_.p.map(lambda x: nz(x, 4)), 'Wild-bootstrap p': E_.wild_p.map(lambda x: nz(x, 4)),
                   'Unadjusted β, M2 vs M1': [f'{nz(a, 3)} vs {nz(b, 3)}' for a, b in zip(E_.beta_M2_unadj, E_.beta_M1_unadj)],
                   'Difference [95% CI], p': [f'{nz(d, 3)} [{nz(a, 3)}, {nz(b, 3)}], p = {nz(p, 3)}' for d, a, b, p in
                                              zip(E_['diff'], E_.diff_ci_low, E_.diff_ci_high, E_.p_diff)]})
BBq = pd.read_csv(REV / 'B_accelerometer_vs_gyroscope_angle_by_band.csv')
PART = pd.read_csv(REV / 'B_accelerometer_share_by_trial.csv'); FCg = pd.read_csv(REV / 'B_fast_component_model_gyro_only.csv')
SIM = pd.read_csv(REV / 'BC_tilt_variant_similarity.csv')
q3 = lambda v, d=2: f'{nz(np.median(v), d)} [{nz(np.percentile(v, 25), d)}, {nz(np.percentile(v, 75), d)}]'
rowsF = []
for band in ['0.1-0.5 Hz', '0.5-2.0 Hz']:
    for axn in ['AP', 'ML']:
        b = BBq[(BBq.band == band) & (BBq.axis == axn)]
        rowsF.append(['Accelerometer-derived vs gyroscope-integrated angle', f'{band}, {axn}', f'r = {q3(b.r)}; amplitude ratio = {q3(b.rms_ratio)}'])
for axn in ['AP', 'ML']:
    b = PART[PART.axis == axn]
    rowsF.append(['Share of fast-component variance from the accelerometer input', axn, q3(b.fast_acc_var_share)])
for vname, lab in [('native_rate', 'Native sampling rate (~51/102 Hz) vs 500 Hz grid'), ('gravity_aligned', 'Gravity-aligned vs sensor axes'),
                   ('gyro_only', 'Gyroscope-only vs complementary-filter tilt')]:
    v = SIM[(SIM.variant == vname) & (SIM.cut == 0.5)].set_index('metric').spearman_vs_primary
    mets = ['tr_rms_ap', 'tr_rms_ml'] if vname == 'gyro_only' else ['r_rms_ap', 'r_rms_ml', 'tr_rms_ap', 'tr_rms_ml']
    names = {'r_rms_ap': 'slow AP', 'r_rms_ml': 'slow ML', 'tr_rms_ap': 'fast AP', 'tr_rms_ml': 'fast ML'}
    rowsF.append(['Trial-level Spearman ρ with primary C7 metrics', lab, '; '.join(f'{names[m]} {nz(v[m], 3)}' for m in mets)])
for _, r in FCg.iterrows():
    rowsF.append(['M2 → C7 fast-ML tilt | CoP fast-ML RMS, CoP velocity', r.outcome,
                  f'β = {nz(r.beta, 3)} [{nz(r.ci_low, 3)}, {nz(r.ci_high, 3)}], p = {nz(r.p, 4)}, wild p = {nz(r.wild_p, 4)}'])
SF = pd.DataFrame(rowsF, columns=['Check', 'Comparison', 'Result: median [IQR] or estimate'])
VS = pd.read_csv(REV / 'BC_tilt_variant_summary.csv')
VS = VS[VS.variant.str.startswith('primary') & VS.metric.str.contains('ML')]
SG = pd.DataFrame({'Cut-off': VS.variant.str.extract(r'@ (.*)')[0], 'C7 metric': VS.metric.str.replace('(-like)', '-like', regex=False),
                   'F (condition)': VS.F.map('{:.2f}'.format), 'η²G': VS.eta2G.map(lambda x: nz(x, 3)),
                   **{f'r, {rt.LAB[c]}': VS[f'r_{c}'].map(lambda x: nz(x)) for c in rt.CONDITIONS}})
CS = pd.read_csv(REV / 'C_cop_frequency_split_associations.csv')
_zd = CS[CS.comparison == 'Zatsiorsky-Duarte vs CoP 0.5-Hz split']
_rng = lambda d: f"{nz(d.pearson_r.min(), 2)}–{nz(d.pearson_r.max(), 2)}"
ZD_SLOW, ZD_FAST = _rng(_zd[_zd.metric.str.startswith('Slow')]), _rng(_zd[_zd.metric.str.startswith('Fast')])
CS = CS[CS.comparison.str.startswith('CoP 0.5')]
SG2 = CS.pivot_table(index='metric', columns='condition', values='pearson_r').reindex(columns=COND_LABELS).map(lambda x: nz(x)).reset_index().rename(columns={'metric': 'CoP vs C7 (both split at 0.5 Hz)'})

PARTS = [
    ('A', 'Condition effects (one-way repeated-measures ANOVA across the five standing conditions).', SA,
     'n = participants with data in all five conditions (complete cases). Force-plate trials that failed the mass check '
     '(body weight partly off the measuring plate) were excluded, so force-plate ANOVAs include 10 participants; C7 IMU '
     'ANOVAs include all 13. GG = Greenhouse–Geisser correction (degrees of freedom, epsilon and p value); '
     'η²G = generalized eta squared. '
     'Force-plate metrics from the Zatsiorsky–Duarte decomposition; C7 IMU metrics from complementary-filter tilt '
     'separated at 0.5 Hz into rambling-like and trembling-like components.'),
    ('B', 'Planned comparisons of quiet stance versus each challenging condition (paired t-tests).', SB,
     'The four primary decomposition metrics (rambling and trembling RMS, AP and ML) were compared for both devices. '
     'n = participants with data in both conditions; t has n − 1 degrees of freedom. dz = mean difference divided by the '
     'standard deviation of the differences. Bonferroni correction across the 16 comparisons of each device.'),
    ('C', 'Within-condition reliability across the three trials, both devices: ICC(3,1) / ICC(3,3) (SEM as % of the mean).', SC,
     'ICC(3,1) and ICC(3,3) = two-way mixed, consistency, single and average measures (Koo and Li); SEM = √(within-'
     'participant mean square error), expressed relative to the grand mean. Participants with all three valid trials in a '
     'condition were included (force plate n = 7–13; C7 IMU n = 12–13).'),
    ('D', 'Participant-level association between force-plate and C7 IMU metrics (participant means across trials).', SD,
     'Participant means use the same trials for both devices (trials that failed the force-plate mass check excluded). '
     'Pearson r with Fisher-z 95% CI; q = Benjamini–Hochberg false discovery rate across all 40 correlations; '
     'leave-one-out range = smallest and largest r after removing each participant in turn.'),
    ('E', 'Counter-rotation (M2) with alternative centre-of-mass estimates and pendulum lengths.', SE,
     'Primary model: within participant×condition standardized M2 regressed on C7 roll, adjusting for band-matched CoP RMS '
     'and velocity, with participant-clustered standard errors and wild-cluster bootstrap (n = 179 trials, 13 participants). '
     'Force-integrated estimate: centre-of-mass acceleration = ML ground-reaction force / body mass, double-integrated in the '
     'frequency domain; scaling height = 0.55 × stature. Pendulum length: frontal-plane L = 1.34 × trochanteric height (Hof et al., '
     '2005), with trochanteric height = 0.53 × stature; the primary L = 1.18 m is this value at the sample mean stature '
     '(1.66 m), and the participant-specific values ranged from 1.09 to 1.28 m. Unadjusted β compares C7 roll slopes for M2 and M1.'),
    ('F', 'Validity of the C7 tilt estimate.', SF,
     'Amplitude ratio = RMS of accelerometer-derived angle / RMS of gyroscope-integrated angle in the same band. Accelerometer '
     'share = variance of the accelerometer-driven part of the complementary-filter output in the fast (>0.5 Hz) component, '
     'divided by the variance of the fast component (exact, by linearity of the filter).'),
    ('G', 'Sensitivity of C7 results to the slow/fast cut-off frequency.', SG,
     'F and η²G: one-way repeated-measures ANOVA across conditions (n = 13). r: participant-level Pearson correlation with the '
     'corresponding force-plate Zatsiorsky–Duarte metric (rambling RMS ML or trembling RMS ML).'),
    ('H', 'CoP and C7 decomposed with the same 0.5-Hz frequency split: participant-level Pearson r.', SG2,
     'Both signals separated with the same fourth-order zero-phase 0.5-Hz Butterworth filter. The CoP frequency split and the '
     f'Zatsiorsky–Duarte decomposition were themselves highly correlated across participants (slow components r = {ZD_SLOW}; '
     f'fast components r = {ZD_FAST}).'),
]
for k, _, df, _ in PARTS: df.to_csv(TABLES_DIR / f'Supplementary_Table_1{k}.csv', index=False)
try:
    with pd.ExcelWriter(TABLES_DIR / 'Supplementary_Table_1.xlsx', engine='openpyxl') as xw:
        for k, title, df, note in PARTS:
            df.to_excel(xw, sheet_name=f'S1{k}', index=False, startrow=1)
            xw.sheets[f'S1{k}'].cell(row=1, column=1, value=f'Supplementary Table 1{k}. {title}')
            xw.sheets[f'S1{k}'].cell(row=len(df) + 3, column=1, value=note)
except ImportError:
    print('openpyxl not installed: skipping the .xlsx version (pip install openpyxl).')

# ----------------------------------------------------------------------------- Word output
def _border(cell, edge, sz=8):
    tcPr = cell._tc.get_or_add_tcPr(); b = tcPr.find(qn('w:tcBorders'))
    if b is None: b = OxmlElement('w:tcBorders'); tcPr.append(b)
    e = OxmlElement(f'w:{edge}'); e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), str(sz)); e.set(qn('w:color'), '000000'); b.append(e)

def add_table(doc, df, font=8.5, left_cols=1):
    t = doc.add_table(rows=1, cols=len(df.columns)); t.autofit = True
    for j, h in enumerate(df.columns):
        c = t.rows[0].cells[j]; c.text = ''; r = c.paragraphs[0].add_run(str(h)); r.bold = True; r.font.size = Pt(font)
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if j < left_cols else WD_ALIGN_PARAGRAPH.CENTER
        _border(c, 'top'); _border(c, 'bottom', 4)
    prev = None
    for i, row in df.iterrows():
        cells = t.add_row().cells
        for j, v in enumerate(row):
            txt = '' if (j == 0 and left_cols > 1 and v == prev) else str(v)
            p = cells[j].paragraphs[0]; run = p.add_run(txt); run.font.size = Pt(font)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j < left_cols else WD_ALIGN_PARAGRAPH.CENTER
        prev = row.iloc[0]
    for c in t.rows[-1].cells: _border(c, 'bottom')
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs: p.paragraph_format.space_after = Pt(0); p.paragraph_format.space_before = Pt(0)
    return t

def new_doc(landscape=False):
    doc = docx.Document(); st = doc.styles['Normal']; st.font.name = 'Palatino Linotype'; st.font.size = Pt(10)
    sec = doc.sections[0]
    if landscape:
        sec.orientation = WD_ORIENT.LANDSCAPE; sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for m in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'): setattr(sec, m, Cm(1.8))
    return doc

def caption(doc, label, text):
    p = doc.add_paragraph(); r = p.add_run(label + ' '); r.bold = True; r.font.size = Pt(9); p.add_run(text).font.size = Pt(9)

def note(doc, text):
    p = doc.add_paragraph(); r = p.add_run(text); r.font.size = Pt(8); p.paragraph_format.space_after = Pt(12)

if HAVE_DOCX:
    doc = new_doc(); caption(doc, 'Table 1.', 'Participant demographics.'); add_table(doc, T1, 9)
    note(doc, 'Values are mean (standard deviation); n = 13 participants who completed the full protocol. M = male; F = female.')
    doc.save(TABLES_DIR / 'Table1_participant_demographics.docx')

    doc = new_doc(landscape=True)
    caption(doc, 'Table 2.', 'Primary descriptive statistics for force-plate and cervical IMU metrics across five standing '
                             'conditions of increasing difficulty. Values are mean (SD).')
    add_table(doc, T2, 9, left_cols=2)
    nfp = {rt.LAB[c]: fp_pm[fp_pm.condition == c].participant.nunique() for c in rt.CONDITIONS}
    note(doc, f"Values are mean (standard deviation) of participant means. IMU: n = 13 in every condition. Force plate: "
              f"n = 13, except Tandem R (n = {nfp['Tandem R']}) and Tandem L (n = {nfp['Tandem L']}), because trials with body "
              f"weight partly off the measuring plate were excluded. Force-plate metrics are reported in millimetres (mm); IMU metrics are "
              'reported in radians (rad). Abbreviations: CoP = centre of pressure; RMS = root mean square; AP = anteroposterior; '
              'ML = mediolateral; IMU = inertial measurement unit; C7 = seventh cervical vertebra. Conditions: Tandem R = tandem '
              'stance right foot forward; Tandem L = tandem stance left foot forward; One-Foot R = single-leg stance right; '
              'One-Foot L = single-leg stance left.')
    doc.save(TABLES_DIR / 'Table2_descriptive_statistics.docx')

    doc = new_doc(landscape=True)
    h = doc.add_paragraph(); r = h.add_run('Supplementary Table 1. Complete condition ANOVA, post hoc, reliability, association and robustness '
                                           'statistics'); r.bold = True; r.font.size = Pt(11)
    for k, title, df, nt in PARTS:
        caption(doc, f'Table S1{k}.', title)
        add_table(doc, df, 8, left_cols=2 if k in ('A', 'B', 'C', 'D', 'F', 'G') else 1)
        note(doc, nt)
    note(doc, 'Abbreviations: AP = anteroposterior; ML = mediolateral; CoP = centre of pressure; RMS = root mean square; '
              'IMU = inertial measurement unit; C7 = seventh cervical vertebra; ICC = intraclass correlation coefficient; '
              'CI = confidence interval; Tandem R/L = tandem stance right/left foot forward; One-Foot R/L = single-leg stance right/left.')
    doc.save(TABLES_DIR / 'Supplementary_Table_1.docx')

print('Done. Tables written to:', TABLES_DIR)
for f in sorted(TABLES_DIR.glob('*.*')): print('  ', f.name)
