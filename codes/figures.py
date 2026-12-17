import sys, json, zipfile
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
if 'ipykernel' not in sys.modules: matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FIG_DIR, RESULTS_DIR, check_paths
import rt_core as rt

check_paths()
RT, ROT = RESULTS_DIR / 'rambling_trembling', RESULTS_DIR / 'rotational' / 'model_outputs'
if not (RT / 'force_plate_participant_means.csv').exists() or not (ROT / 'qc_summary.json').exists():
    raise SystemExit('Run analysis.py first.')
fp_pm = pd.read_csv(RT / 'force_plate_participant_means.csv'); im_pm = pd.read_csv(RT / 'imu_participant_means.csv')
im_pm_matched = pd.read_csv(RT / 'imu_participant_means_matched_trials.csv')   # same trials as the force plate (Figure 4)
wide = lambda pm, col: pm.pivot(index='participant', columns='condition', values=col).reindex(columns=rt.CONDITIONS)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
BLUE, RED, ORANGE, DBLUE = '#4C96C8', '#E06666', '#E8820C', '#1F5FA0'
SHORT = [rt.SHORT[c] for c in rt.CONDITIONS]
saved = []

def save(fig, name):
    for ext in ('png', 'tif'):
        f = FIG_DIR / f'{name}.{ext}'
        fig.savefig(f, dpi=600, bbox_inches='tight', **({'pil_kwargs': {'compression': 'tiff_lzw'}} if ext == 'tif' else {}))
        saved.append(f)
    plt.show() if 'ipykernel' in sys.modules else plt.close(fig)

# ============================================================================ FIGURE 1
print('Figure 2 ...', flush=True)
F1_TRIALS = {'quiet': 6, 'tandem_right': 12, 'tandem_left': 15, 'onefoot_right': 18, 'onefoot_left': 21}
F1_COL = {'quiet': '#1F5FA0', 'tandem_right': '#4DAA2E', 'tandem_left': '#1E9E50', 'onefoot_right': '#D7191C',
          'onefoot_left': '#F26A10'}
path = wide(fp_pm, 'cop_path')
TR = {}
for cond in rt.CONDITIONS:
    d = rt.load_fp(1, F1_TRIALS[cond]); ap, ml, _, _ = rt.fp_cop_100hz(d, rt.FP_PLATE[cond])
    TR[cond] = (ap - ap.mean(), ml - ml.mean())
LIM = 1.05 * max(np.abs(np.concatenate(v)).max() for v in TR.values())        # identical, equal-scaled axes in all panels
fig, axs = plt.subplots(1, 5, figsize=(14.5, 3.9), sharex=True, sharey=True)
for ax, cond in zip(axs, rt.CONDITIONS):
    ap, ml = TR[cond]; h = len(ap) // 2; col = F1_COL[cond]
    ax.axhline(0, color='0.85', lw=.6, zorder=0); ax.axvline(0, color='0.85', lw=.6, zorder=0)
    ax.plot(ml[:h + 1], ap[:h + 1], color=col, lw=.8, alpha=.4); ax.plot(ml[h:], ap[h:], color=col, lw=.8, alpha=.95)
    ax.plot(ml[0], ap[0], 'o', mfc='white', mec=col, mew=1.5, ms=6, zorder=5)
    ax.plot(ml[-1], ap[-1], 's', color=col, ms=5, zorder=5)
    ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect('equal', adjustable='box')
    ax.set_title(f'{rt.LAB[cond]}\n{path[cond].mean():.0f}±{path[cond].std():.0f} mm', color=col, fontweight='bold', fontsize=10)
    ax.set_xlabel('ML displacement (mm)')
axs[0].set_ylabel('AP displacement (mm)')
fig.legend(handles=[Line2D([], [], marker='o', ls='', mfc='white', mec='0.4', label='Start'),
                    Line2D([], [], marker='s', ls='', color='0.4', label='End'),
                    Line2D([], [], color='0.4', alpha=.4, label='Early'), Line2D([], [], color='0.4', label='Late')],
           loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(.5, -.04))
plt.tight_layout(rect=(0, .05, 1, 1)); save(fig, 'Figure2')

# ============================================================================ FIGURE 2
print('Figure 3 ...', flush=True)
cols = [('r_rms_ap', 'Rambling AP', BLUE), ('r_rms_ml', 'Rambling ML', BLUE),
        ('tr_rms_ap', 'Trembling AP', RED), ('tr_rms_ml', 'Trembling ML', RED)]
fig, axs = plt.subplots(2, 4, figsize=(13, 6.2)); rng = np.random.default_rng(1)
for row, (pm, dev, unit) in enumerate([(fp_pm, 'Force plate', 'mm'), (im_pm, 'IMU (C7)', 'rad')]):
    for j, (col, title, colour) in enumerate(cols):
        ax = axs[row, j]; w = wide(pm, col); m, s = w.mean(), w.std()
        ax.bar(range(5), m, yerr=s, color=colour, alpha=.9, capsize=3, error_kw=dict(lw=1),
               hatch=None if row == 0 else '//', edgecolor='white' if row == 0 else 'black', linewidth=0 if row == 0 else .6)
        for k, c in enumerate(rt.CONDITIONS):
            v = w[c].dropna(); ax.scatter(k + rng.uniform(-.12, .12, len(v)), v, s=7, color='0.35', alpha=.7, zorder=3)
        ax.set_xticks(range(5)); ax.set_xticklabels(SHORT); ax.set_ylim(bottom=0)
        ax.set_title(title if row == 0 else title.replace('Rambling', 'Rambling-like').replace('Trembling', 'Trembling-like'),
                     fontweight='bold' if row == 0 else 'normal')
        if j == 0: ax.set_ylabel(('Rambling RMS' if row == 0 else 'C7 tilt RMS') + f' ({unit})')
        if j == 3: ax.text(1.04, .5, dev, transform=ax.transAxes, rotation=270, va='center', fontweight='bold',
                           color=DBLUE if row == 0 else ORANGE)
fig.legend(handles=[Patch(facecolor='0.6', label='Force plate'), Patch(facecolor='0.6', hatch='//', edgecolor='black', label='IMU (C7)')],
           loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.5, -.02))
plt.tight_layout(rect=(0, .04, 1, 1)); save(fig, 'Figure3')

# ============================================================================ FIGURE 3
print('Figure 4 ...', flush=True)
stars = lambda p: '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else ''
panels = [('r_rms_ml', 'Rambling RMS - ML axis'), ('tr_rms_ml', 'Trembling RMS - ML axis'), ('r_rms_ap', 'Rambling RMS - AP axis')]
fig, axs = plt.subplots(1, 3, figsize=(14, 5))
for ax, letter, (col, title) in zip(axs, 'ABC', panels):
    wf, wi = wide(fp_pm, col), wide(im_pm_matched, col); ax2 = ax.twinx()
    for p in wf.index: ax.plot(range(5), wf.loc[p], color=BLUE, lw=.8, alpha=.35)
    for p in wi.index: ax2.plot(range(5), wi.loc[p], color=ORANGE, lw=.8, alpha=.35, ls='--')
    ax.plot(range(5), wf.mean(), 'o-', color=DBLUE, lw=2.5, ms=6, label='FP mean (mm)', zorder=5)
    ax2.plot(range(5), wi.mean(), 's--', color=ORANGE, lw=2.5, ms=6, label='IMU mean (rad)', zorder=5)
    ax.set_xticks(range(5)); ax.set_xticklabels(SHORT)
    ax.set_ylabel('FP (mm)', color=DBLUE); ax2.set_ylabel('IMU (rad)', color=ORANGE)
    ax.tick_params(axis='y', colors=DBLUE); ax2.tick_params(axis='y', colors=ORANGE); ax2.spines['right'].set_visible(True)
    ax.annotate('r =', (0, 0), xycoords='axes fraction', xytext=(-14, -24), textcoords='offset points', ha='right', va='top', fontsize=8, color='0.2')
    ax.set_title(title, fontweight='bold'); ax.text(-.12, 1.04, letter, transform=ax.transAxes, fontsize=13, fontweight='bold')
    for k, c in enumerate(rt.CONDITIONS):
        idx = wf[c].dropna().index.intersection(wi[c].dropna().index); r, p = pearsonr(wf.loc[idx, c], wi.loc[idx, c])
        ax.annotate(f'{r:+.2f}{stars(p)}', (k, 0), xycoords=('data', 'axes fraction'), xytext=(0, -24),
                    textcoords='offset points', ha='center', va='top', fontsize=8, color='0.2')
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=8, frameon=False)
plt.tight_layout(rect=(0, .03, 1, 1)); save(fig, 'Figure4')

# ============================================================================ FIGURE 4
print('Figure 5 ...', flush=True)
TASKS = ['bilateral', 'tandem', 'onefoot']; TLAB = ['Bilateral', 'Tandem', 'Single-leg']
PM = pd.read_csv(ROT / 'participant_task_means.csv')
nf = json.load(open(ROT / 'qc_summary.json'))['m2_noise_floor_mm_median']
CPm = pd.read_csv(ROT / 'coupling_models.csv'); SPm = pd.read_csv(ROT / 'm2_vs_m1_specificity.csv').iloc[0]
MSm = pd.read_csv(ROT / 'mechanism_share_models.csv'); MET = pd.read_csv(ROT / 'loso_metrics.csv').set_index('model')
Z = pd.read_csv(ROT / 'within_condition_standardized_features.csv')
RM = pd.read_csv(ROT / 'c7_reorganization_participant_means.csv')
fig, axs = plt.subplots(2, 3, figsize=(10.2, 6.0))

def stance_panel(ax, col, ylab, title, floor=None):
    w = PM.pivot(index='par', columns='base', values=col).reindex(columns=TASKS)
    for p in w.index: ax.plot(range(3), w.loc[p], color='0.8', lw=.8)
    ax.plot(range(3), w.mean(), 'o-', color='#2E6FBA', lw=2.5, ms=7, zorder=5)
    if floor is not None:
        ax.axhline(floor, color='0.3', ls=':', lw=1.2); ax.text(.05, floor + .01, 'noise floor', fontsize=8, color='0.35', va='bottom')
    ax.set_xticks(range(3)); ax.set_xticklabels(TLAB, rotation=20); ax.set_ylabel(ylab); ax.set_title(title)

stance_panel(axs[0, 0], 'm2_high', 'M2 RMS, 0.5–2 Hz (mm)', 'Counter-rotation (M2)', floor=nf)
stance_panel(axs[0, 1], 'c7_roll_high', 'C7 roll gyro RMS (°/s)', 'C7 roll amplitude')

# C: added-variable plot for the primary model (residuals after CoP RMS and velocity)
ax = axs[0, 2]; cov = ['cop_rms_high_wz', 'cop_vel_high_wz']
d = Z[['m2_high_wz', 'c7_roll_high_wz', *cov]].dropna(); X = d[cov].to_numpy()
res = lambda y: y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
ry, rx = res(d.m2_high_wz.to_numpy()), res(d.c7_roll_high_wz.to_numpy())
prim = CPm[CPm.model.str.startswith('PRIMARY') & (CPm.term == 'c7_roll_high_wz')].iloc[0]
ax.scatter(rx, ry, s=10, color='#2E6FBA', alpha=.45, lw=0)
xx = np.linspace(rx.min(), rx.max(), 10); ax.plot(xx, prim.beta * xx, 'k--', lw=1.5)
ax.text(.04, .96, f'β={prim.beta:.2f} [{prim.ci_low:.2f}, {prim.ci_high:.2f}]\np={prim.p:.5f}', transform=ax.transAxes, va='top', fontsize=8)
ax.set_xlabel('C7 roll, within-condition residual (z)'); ax.set_ylabel('M2, within-condition residual (z)'); ax.set_title('C7 roll ↔ M2 (adjusted)')

# D: leave-one-participant-out estimation of log M2
ax = axs[1, 0]; mods = ['task_only', 'task_plus_cop', 'task_plus_cop_plus_c7']
cols_d = ['#C8C8C8', '#999999', '#2E6FBA']
ax.bar(range(3), [MET.loc[m, 'r2'] for m in mods], color=cols_d, width=.62)
for k, m in enumerate(mods):
    ax.text(k, MET.loc[m, 'r2'] + .005, f"{MET.loc[m, 'r2']:.3f}", ha='center', va='bottom', fontsize=8)
    ax.text(k, .03, f"MAE\n{MET.loc[m, 'mae']:.3f}", ha='center', va='bottom', fontsize=8, color='white' if k == 2 else '0.3')
ax.set_xticks(range(3)); ax.set_xticklabels(['Task\nonly', 'Task\n+ CoP', 'Task + CoP\n+ C7'], fontsize=8)
ax.set_ylim(0, 1); ax.set_ylabel('LOSO R² (log M2)'); ax.set_title('Out-of-participant estimation')

# E: mechanism specificity (standardized coefficients with 95% CI)
ax = axs[1, 1]
m2u = CPm[CPm.model.str.startswith('SENS-A') & (CPm.term == 'c7_roll_high_wz')].iloc[0]
m1u = CPm[(CPm.model == 'SPECIFICITY  M1 ~ C7roll (unadjusted)') & (CPm.term == 'c7_roll_high_wz')].iloc[0]
lr = MSm[(MSm.outcome == 'log(M2/M1)') & (MSm.model == '+ band-matched CoP')].iloc[0]
items = [('C7 → M2\n(unadjusted)', m2u.beta, m2u.ci_low, m2u.ci_high, '0.4'),
         ('C7 → M1\n(unadjusted)', m1u.beta, m1u.ci_low, m1u.ci_high, '0.4'),
         ('difference\nM2 − M1', SPm.difference, SPm.diff_ci_low, SPm.diff_ci_high, '0.7'),
         ('C7 → log(M2/M1)\n(adj. CoP)', lr.beta, lr.ci_low, lr.ci_high, '#2E6FBA')]
for k, (lab, b, lo, hi, c) in enumerate(items):
    y = len(items) - 1 - k; ax.plot([lo, hi], [y, y], color=c, lw=2.5); ax.plot(b, y, 'o', color=c, ms=7)
ax.axvline(0, color='0.5', ls='--', lw=1); ax.set_yticks(range(len(items))); ax.set_yticklabels([i[0] for i in items][::-1], fontsize=8)
ax.set_xlabel('Standardized β'); ax.set_title('Mechanism specificity')

# F: share of C7 rotational RMS by axis (mean of participant-level shares)
ax = axs[1, 2]; tot = RM.c7_yaw_high + RM.c7_roll_high + RM.c7_pitch_high
for axname, colr, mk in [('yaw', '#2E6FBA', 'o'), ('roll', '#C4513A', 's'), ('pitch', '0.45', '^')]:
    sh = (RM[f'c7_{axname}_high'] / tot).groupby(RM.base).mean().reindex(TASKS)
    ax.plot(range(3), sh, marker=mk, color=colr, lw=2.5, ms=7, label=axname.capitalize())
ax.set_xticks(range(3)); ax.set_xticklabels(TLAB, rotation=20); ax.set_ylabel('Share of C7 rotational RMS')
ax.set_ylim(.21, None); ax.legend(frameon=False, fontsize=8, loc='lower center', ncol=3); ax.set_title('C7 axis reorganization')
for ax, L in zip(axs.flat, 'ABCDEF'): ax.text(-.2, 1.06, L, transform=ax.transAxes, fontsize=13, fontweight='bold')
plt.tight_layout(); save(fig, 'Figure5')

# ============================================================================ upload bundle
with zipfile.ZipFile(FIG_DIR / 'Figures.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for k in range(1, 6):
        if (FIG_DIR / f'Figure{k}.tif').exists(): z.write(FIG_DIR / f'Figure{k}.tif', f'Figure{k}.tif')
print('Done. Figures written to:', FIG_DIR)
for f in sorted(FIG_DIR.glob('*')): print(f'   {f.name}  ({f.stat().st_size / 1e6:.1f} MB)')
