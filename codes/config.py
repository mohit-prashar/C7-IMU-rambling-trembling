import os
from pathlib import Path

# ----------------------------------------------------------------------------- EDIT: data locations
IMU_DIR = 'data/IMU'                 # folder containing the five C7 IMU CSV files
FP_DIR = 'data/Force Plate Data'     # folder containing 'Par 1', 'Par 2', ... with Trial06.csv, Trial07.csv, ...
DEMOGRAPHICS_FILE = 'data/demographics.csv'   # participant, age_years, sex, height_cm, mass_kg (Table 1)
# -----------------------------------------------------------------------------------------------------

CODES_DIR = Path(__file__).resolve().parent
PROJECT_DIR = Path(os.environ.get('RT_PROJECT_DIR', str(CODES_DIR.parent)))


def _resolve(p):
    p = Path(p).expanduser()
    return p if p.is_absolute() else PROJECT_DIR / p


IMU_DIR = _resolve(os.environ.get('RT_IMU_DIR', IMU_DIR))
FP_DIR = _resolve(os.environ.get('RT_FP_DIR', FP_DIR))
DEMOGRAPHICS_FILE = _resolve(os.environ.get('RT_DEMOGRAPHICS_FILE', DEMOGRAPHICS_FILE))
TABLES_DIR = PROJECT_DIR / 'tables'
RESULTS_DIR = TABLES_DIR / 'analysis_outputs'
FIG_DIR = PROJECT_DIR / 'figures to submit'

# IMU file for each standing condition (if several files match, the shortest name is used)
IMU_PATTERNS = {'quiet': 'Cervical_Data*.csv', 'tandem_right': 'Tandem_right*.csv', 'tandem_left': 'Tandem_left*.csv',
                'onefoot_right': 'onefoot_right*.csv', 'onefoot_left': 'onefoot_left*.csv'}


def imu_file(cond, imu_dir=None):
    folder = Path(imu_dir) if imu_dir is not None else IMU_DIR
    hits = sorted(folder.glob(IMU_PATTERNS[cond]), key=lambda p: (len(p.name), p.name))
    if not hits:
        raise FileNotFoundError(f'No IMU file matching {IMU_PATTERNS[cond]} in {folder} (set IMU_DIR in config.py)')
    return hits[0]


def check_paths():
    if not IMU_DIR.exists(): raise SystemExit(f'IMU folder not found: {IMU_DIR}  (set IMU_DIR in config.py)')
    if not (FP_DIR / 'Par 1').exists():
        raise SystemExit(f"Force-plate folder must contain 'Par 1', 'Par 2', ...: {FP_DIR}  (set FP_DIR in config.py)")
    for c in IMU_PATTERNS: imu_file(c)
    for d in (TABLES_DIR, RESULTS_DIR, FIG_DIR): d.mkdir(parents=True, exist_ok=True)
