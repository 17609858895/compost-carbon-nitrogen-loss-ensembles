"""Graphical abstract for the Bioresource Technology revision (25 Oct 2026).

Uses the endpoint colours of the revised Fig. 1 and the ten-seed results in
tables/revision_bt_20261025/revision_numbers.json.
"""
from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from figure_style import setup_style, darken, INK, MUTED  # noqa: E402

OUT = ROOT / 'figures/current/Graphical_Abstract'
NUM = ROOT / 'tables/revision_bt_20261025/revision_numbers.json'
ENDPOINTS = ['CH4', 'CO2', 'TC', 'N2O', 'NH3', 'TN', 'GI']
LABEL = {'CH4': r'CH$_4$', 'CO2': r'CO$_2$', 'TC': 'TC', 'N2O': r'N$_2$O', 'NH3': r'NH$_3$', 'TN': 'TN', 'GI': 'GI'}
COLOR = {'TC': '#DF9E9B', 'CO2': '#FFD0E9', 'CH4': '#F6D58B', 'TN': '#99BADF', 'NH3': '#99CDCE', 'N2O': '#999ACD',
         'GI': '#D8E7CA'}
NEUTRAL, NEUTRAL_DARK, FRAME = '#EEF1F3', '#D5DBDF', '#B7C0C6'
W, H = 13.3, 5.3


def box(ax, x, y, w, h, text, fc=NEUTRAL, ec=FRAME, fs=14, ls='-', color=INK, weight='normal'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.012', fc=fc, ec=ec, lw=1.2, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=color, linespacing=1.2,
            fontweight=weight)


def arrow(ax, p, q, lw=2.5, ms=22, color=INK):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=ms, color=color, lw=lw, shrinkA=0, shrinkB=0))


def main():
    N = json.loads(NUM.read_text(encoding='utf-8'))
    sysd = {(r['design'], r['endpoint'], r['model']): r for r in N['system']}
    P = {(r['endpoint'], r['contrast']): r for r in N['paired']}
    setup_style()
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')

    # Panel 1: fragmented endpoint records.
    ax.text(0.16, 0.93, 'Fragmented composting records', ha='center', va='center', fontsize=18, fontweight='bold', color=INK)
    x0, cw, rh = 0.035, 0.034, 0.062
    rows = [['TN'], ['TC'], ['NH3', 'TN'], ['CH4', 'N2O'], ['GI'], ['CH4', 'CO2', 'N2O', 'TC', 'TN'], ENDPOINTS]
    top = 0.80
    for j, e in enumerate(ENDPOINTS):
        ax.text(x0 + j * cw + cw / 2, top + 0.02, LABEL[e], ha='center', va='bottom', fontsize=12.5, color=INK)
    for i, observed in enumerate(rows):
        y = top - (i + 1) * (rh + 0.008)
        for j, e in enumerate(ENDPOINTS):
            filled = e in observed
            ax.add_patch(Rectangle((x0 + j * cw + 0.003, y), cw - 0.006, rh, fc=COLOR[e] if filled else 'white',
                                   ec=darken(COLOR[e], 0.75) if filled else '#C9D0D4', lw=1.0))
    ax.text(0.155, 0.235, '2,114 observations', ha='center', fontsize=16, color=INK)
    ax.text(0.155, 0.165, '1,251 process configurations', ha='center', fontsize=16, color=INK)
    ax.text(0.155, 0.095, 'only 36 report all seven endpoints', ha='center', fontsize=16, color=INK, fontweight='bold')
    arrow(ax, (0.305, 0.52), (0.345, 0.52))

    # Panel 2: available-case expert ensembles and attribution.
    ax.text(0.505, 0.93, 'Available-case expert ensembles', ha='center', va='center', fontsize=18, fontweight='bold', color=INK)
    box(ax, 0.365, 0.70, 0.28, 0.11, '3 tree families × 2 feature views\ntrained on every available label', fs=14,
        fc=NEUTRAL_DARK)
    arrow(ax, (0.505, 0.70), (0.505, 0.645), lw=1.8, ms=16)
    box(ax, 0.365, 0.53, 0.13, 0.11, 'Equal\naverage', fs=14, fc='white')
    box(ax, 0.515, 0.53, 0.13, 0.11, 'Learned\nweights', fs=14)
    box(ax, 0.415, 0.385, 0.18, 0.095, 'Residual transfer\n(exploratory)', fs=13, ls=(0, (4, 3)), fc='white', color=MUTED)
    arrow(ax, (0.58, 0.53), (0.55, 0.48), lw=1.4, ms=13, color=MUTED)
    fam = P[('TN', 'Model-family diversity')]
    ax.text(0.505, 0.255, f"Model-family diversity: largest TN gain\n({fam['seeds_favouring_comparator']} of 10 repeated partitions)",
            ha='center', va='center', fontsize=14, color=INK, linespacing=1.25)
    ax.text(0.505, 0.145, 'Equal average: strongest TC model', ha='center', va='center', fontsize=14, color=INK)
    arrow(ax, (0.655, 0.52), (0.69, 0.52))

    # Panel 3: what the predictions support.
    ax.text(0.855, 0.93, 'What the predictions support', ha='center', va='center', fontsize=18, fontweight='bold', color=INK)
    bx = fig.add_axes([0.765, 0.40, 0.205, 0.42])
    full = 'CompostGATE'
    vals = [(sysd[('Configuration-blocked', e, full)]['r2_mean'], sysd[('Process-system-blocked', e, full)]['r2_mean'])
            for e in ('TC', 'TN')]
    for i, (e, (cfg, sysb)) in enumerate(zip(('TC', 'TN'), vals)):
        c = COLOR[e]
        bx.bar(i - 0.19, cfg, width=0.36, color=c, edgecolor=darken(c, 0.7), lw=1.0)
        bx.bar(i + 0.19, sysb, width=0.36, color='white', edgecolor=darken(c, 0.7), lw=1.4, hatch='///')
        bx.text(i - 0.19, cfg + 0.02, f'{cfg:.3f}', ha='center', va='bottom', fontsize=13, color=INK)
        bx.text(i + 0.19, sysb + 0.02, f'{sysb:.3f}', ha='center', va='bottom', fontsize=13, color=INK)
    bx.set_xticks([0, 1], ['TC loss', 'TN loss'], fontsize=14)
    bx.set_ylim(0, 0.95); bx.set_yticks([0, 0.4, 0.8]); bx.tick_params(labelsize=12)
    bx.set_ylabel('$R^2$ (10 seeds)', fontsize=14)
    for s in ('top', 'right'):
        bx.spines[s].set_visible(False)
    ax.add_patch(Rectangle((0.75, 0.305), 0.018, 0.035, fc=NEUTRAL_DARK, ec=MUTED, lw=1.0))
    ax.text(0.774, 0.322, 'Known process systems', va='center', fontsize=12.5, color=INK)
    ax.add_patch(Rectangle((0.75, 0.255), 0.018, 0.035, fc='white', ec=MUTED, lw=1.2, hatch='///'))
    ax.text(0.774, 0.272, 'Withheld process systems', va='center', fontsize=12.5, color=INK)
    ax.text(0.855, 0.165, 'Screening within documented systems,\nnot recipe optimization', ha='center', va='center',
            fontsize=14, color=INK, fontweight='bold', linespacing=1.25)
    ax.text(0.855, 0.06, 'Leading predictors: duration (TC), feedstock (TN)', ha='center', va='center', fontsize=12.5,
            color=MUTED)

    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / 'Graphical_Abstract_CompostGATE_revised'
    fig.savefig(stem.with_suffix('.png'), dpi=300, facecolor='white')
    fig.savefig(stem.with_suffix('.pdf'), facecolor='white')
    plt.close(fig)
    Image.open(stem.with_suffix('.png')).convert('RGB').save(stem.with_suffix('.tif'), compression='tiff_lzw', dpi=(300, 300))


if __name__ == '__main__':
    main()
