"""Redraw figures whose labels were harmonized in the second BT revision (25 November 2026).

Only axis and tick labels changed: Fig. 2 uses "Model observations" and CH4-C/CO2-C/N2O-N/NH3-N endpoint names,
Fig. 4c names the independent and graph gates, and Fig. 6 uses the predictor names of Table S1 (ventilation
variables, initial C/N ratio). Data and plotting code are otherwise unchanged.
"""
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import generate_figures_1_7 as g  # noqa: E402

stem = 'Fig02_data_structure'
folder = ROOT / 'figures/current' / stem
g.FIGURE_ROOT = folder
g.setup_style()
g.make_figure_2(pd.read_csv(g.PROCESSED_ROOT / 'heterogeneous_observations.csv'))
nested = folder / 'subfigures' / stem
if nested.exists():  # save_figure nests panels by stem; keep the flat layout used in figures/current
    for item in nested.iterdir():
        shutil.move(str(item), str(folder / 'subfigures' / item.name))
    nested.rmdir()

subprocess.run([sys.executable, str(ROOT / 'scripts/figures_evidence_revision_20260912.py'), '4', '6'], check=True, cwd=ROOT)
