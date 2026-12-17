import runpy, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for step in ['analysis.py', 'robustness_analyses.py', 'tables.py', 'setup_figure.py', 'figures.py']:
    t0 = time.time(); print(f'\n{"=" * 25} {step} {"=" * 25}', flush=True)
    runpy.run_path(str(HERE / step), run_name='__main__')
    print(f'({time.time() - t0:.0f} s)', flush=True)
print('\nDone. Outputs are in the "tables" and "figures to submit" folders next to "codes".')
