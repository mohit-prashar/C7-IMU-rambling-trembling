# Cervical (C7) IMU and force-plate rambling–trembling analysis

Analysis code for the article *A Wearable Cervical (C7) Inertial Sensor Characterizes Rambling–Trembling Sway Across Increasing Stance Difficulty and Is Associated with Model-Derived Balance Mechanisms* (Sensors, 2026).

The code reproduces every analysis, table and figure in the article from the raw force-plate and IMU recordings:

- Zatsiorsky–Duarte rambling–trembling decomposition of force-plate centre of pressure (CoP)
- slow (<0.5 Hz) and fast (≥0.5 Hz) components of C7 tilt from a complementary filter
- Hof inverted-pendulum (M1) and counter-rotation (M2) mechanisms and their association with C7 rotation
- reliability, association and robustness analyses (Supplementary Table S1)

## Requirements

Python 3.11 or later and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

## Data

The participant data are not included. They are available from the corresponding author on reasonable request. Place them next to the `codes` folder:

```
data/
  IMU/                  five C7 IMU CSV files (Cervical_Data…, Tandem_right…, Tandem_left…, onefoot_right…, onefoot_left…)
  Force Plate Data/     Par 1, Par 2, … each containing Trial06.csv, Trial07.csv, …
  demographics.csv      participant, age, sex, height and mass (columns: par, age_years, sex, height_cm, mass_kg)
codes/
```

Other locations can be set at the top of `codes/config.py`.

## Running

From the `codes` folder:

```
python run_all.py
```

or, in JupyterLab, `%run run_all.py`. A full run takes about 10–15 minutes.

## Outputs

- `tables/` – Table 2, Supplementary Table 1 (Parts A–H) and the intermediate CSV outputs
- `figures to submit/` – Figures 1–5 (600 dpi PNG and TIFF) and `Figures.zip`

## Files

| File | Purpose |
|---|---|
| `config.py` | Data locations (IMU, force-plate and demographics files) and output folders |
| `rt_core.py` | Shared processing: data loading, rambling–trembling decomposition, C7 tilt |
| `analysis.py` | Primary rambling–trembling and rotational analyses |
| `rotational_analysis.py` | Hof M1/M2 mechanisms and C7 rotational analyses |
| `robustness_analyses.py` | Robustness and sensitivity analyses |
| `tables.py` | Table 2 and Supplementary Table 1 |
| `setup_figure.py` | Figure 1 (experimental setup) |
| `figures.py` | Figures 2–5 |
| `run_all.py` | Runs all steps in order |

## License

MIT (see `LICENSE`).
