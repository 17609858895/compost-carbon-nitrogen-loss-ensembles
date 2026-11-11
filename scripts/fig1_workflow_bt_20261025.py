"""Vector drawing of Fig. 1 (workflow) for the Bioresource Technology revision.

Colour encodes endpoint identity only and is identical in panels a and c:
carbon endpoints use warm hues, nitrogen endpoints cool hues and GI green.
Predictor groups, model families and evaluation steps use neutral fills and
are identified by short text labels set in near-black for legibility.
The combined figure and one standalone file per panel are exported.
"""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Ellipse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from figure_style import setup_style, darken  # noqa: E402

OUT = ROOT / 'figures/current/Fig01_workflow'
ENDPOINTS = ['CH4', 'CO2', 'TC', 'N2O', 'NH3', 'TN', 'GI']
LABEL = {'CH4': r'CH$_4$-C', 'CO2': r'CO$_2$-C', 'TC': 'TC', 'N2O': r'N$_2$O-N', 'NH3': r'NH$_3$-N', 'TN': 'TN', 'GI': 'GI'}
# Same endpoint colours as Figs. 2-6 (TC and TN) and the residual graph of Fig. 4b.
COLOR = {'TC': '#DF9E9B', 'CO2': '#FFD0E9', 'CH4': '#F6D58B',
         'TN': '#99BADF', 'NH3': '#99CDCE', 'N2O': '#999ACD', 'GI': '#D8E7CA'}
TEXT = '#111111'        # all lettering
LINE = '#2B333A'        # arrows and graph edges
BOX = '#F1F4F6'         # ordinary step
BOX_KEY = '#DDE4E9'     # inputs and outputs of a stage
EDGE = '#7D8992'        # box outlines
PANEL_EDGE = '#A9B3BA'
FIG_W, FIG_H = 7.2, 7.5
ASPECT = FIG_W / FIG_H  # equal physical radii in x and y on the unit canvas
NL = '\n'
HEIGHTS = [0.315, 0.185, 0.290, 0.105]
GAP = 0.025


def box(ax, x, y, w, h, text=None, fc=BOX, ec=EDGE, lw=0.9, fs=8.4, ha='center', weight='normal', ls='-', r=0.010):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, linestyle=ls))
    if text is not None:
        tx = x + w / 2 if ha == 'center' else x + 0.012
        ax.text(tx, y + h / 2, text, ha=ha, va='center', fontsize=fs, color=TEXT, fontweight=weight, linespacing=1.2)


def arrow(ax, p, q, lw=1.1, ls='-', ms=9):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=ms, color=LINE, lw=lw, linestyle=ls,
                                 shrinkA=0, shrinkB=0))


def panel(ax, y0, h, letter, title):
    ax.add_patch(FancyBboxPatch((0.0, y0), 1.0, h, boxstyle='round,pad=0,rounding_size=0.012', fc='white', ec=PANEL_EDGE,
                                lw=0.9))
    ax.text(0.014, y0 + h - 0.011, letter, ha='left', va='top', fontsize=13, fontweight='bold', color=TEXT)
    ax.text(0.050, y0 + h - 0.014, title, ha='left', va='top', fontsize=10.5, color=TEXT)


def panel_a(ax, y0, h):
    panel(ax, y0, h, 'a', 'Predictors and incomplete endpoint labels')
    top = y0 + h - 0.058
    ax.text(0.020, top - 0.004, '20 common predictors', ha='left', va='top', fontsize=8.6, color=TEXT)
    groups = [('Feedstock and additives', 'codes, additive rate'),
              ('Initial mixture', 'C/N ratio, moisture'),
              ('Scale and reactor', 'method, enclosure, volume'),
              ('Operation', 'duration, turning, ventilation')]
    gh, step = 0.036, 0.043
    first = top - 0.028
    for k, (name, items) in enumerate(groups):
        yy = first - (k + 1) * step + (step - gh)
        box(ax, 0.020, yy, 0.205, gh, name, fc=BOX_KEY, fs=8.2, weight='bold')
        box(ax, 0.230, yy, 0.270, gh, items, fs=8.4, ha='left')
    yy = first - 4 * step - 0.040
    box(ax, 0.020, yy, 0.480, 0.034, 'Augmented view: + initial pH, TN, TC or GI', fc='white', fs=8.4, ls=(0, (3, 2)))
    # Endpoint availability in illustrative process configurations.
    x0, cw = 0.585, 0.056
    rows = [['TN'], ['TC'], ['NH3', 'TN'], ['CH4', 'N2O'], ['GI'], ['CH4', 'CO2', 'N2O', 'TC', 'TN'], ENDPOINTS]
    rh, rstep = 0.022, 0.0265
    ytop = top - 0.018
    for j, e in enumerate(ENDPOINTS):
        ax.text(x0 + j * cw + cw / 2, ytop + 0.004, LABEL[e], ha='center', va='bottom', fontsize=7.9, color=TEXT)
    for i, observed in enumerate(rows):
        yy = ytop - (i + 1) * rstep + (rstep - rh)
        for j, e in enumerate(ENDPOINTS):
            filled = e in observed
            ax.add_patch(Rectangle((x0 + j * cw + 0.006, yy), cw - 0.012, rh, fc=COLOR[e] if filled else 'white',
                                   ec=darken(COLOR[e], 0.70) if filled else '#B9C2C8', lw=0.8))
    ymid = ytop - len(rows) * rstep / 2
    ax.text(x0 - 0.016, ymid, 'Process configurations', ha='center', va='center', rotation=90, fontsize=8.2, color=TEXT)
    yl = ytop - len(rows) * rstep - 0.022
    ax.add_patch(Rectangle((x0 + 0.090, yl - 0.008), 0.028, 0.016, fc='#C9D0D5', ec='#7D8992', lw=0.8))
    ax.text(x0 + 0.126, yl, 'reported', ha='left', va='center', fontsize=8.2, color=TEXT)
    ax.add_patch(Rectangle((x0 + 0.225, yl - 0.008), 0.028, 0.016, fc='white', ec='#B9C2C8', lw=0.8))
    ax.text(x0 + 0.261, yl, 'missing', ha='left', va='center', fontsize=8.2, color=TEXT)


def panel_b(ax, y0, h):
    panel(ax, y0, h, 'b', 'Endpoint-specific expert ensemble')
    cy = y0 + (h - 0.040) / 2
    box(ax, 0.025, cy + 0.010, 0.150, 0.040, 'Common view', fs=8.6)
    box(ax, 0.025, cy - 0.050, 0.150, 0.040, 'Augmented view', fs=8.6)
    for k, name in enumerate(['XGBoost', 'LightGBM', 'ExtraTrees']):
        yy = cy + 0.042 - k * 0.042
        box(ax, 0.240, yy - 0.016, 0.140, 0.032, name, fs=8.6)
        for v in (cy + 0.030, cy - 0.030):
            arrow(ax, (0.175, v), (0.240, yy), lw=0.7, ms=6)
        arrow(ax, (0.380, yy), (0.445, cy), lw=0.8, ms=7)
    box(ax, 0.445, cy - 0.025, 0.120, 0.050, 'Six experts', fc=BOX_KEY, fs=8.8, weight='bold')
    box(ax, 0.625, cy + 0.010, 0.150, 0.040, 'Learned weights', fs=8.6)
    box(ax, 0.625, cy - 0.050, 0.150, 0.040, NL.join(['Equal average', '(control)']), fc='white', fs=8.2, ls=(0, (3, 2)))
    arrow(ax, (0.565, cy + 0.008), (0.625, cy + 0.030), ms=8)
    arrow(ax, (0.565, cy - 0.008), (0.625, cy - 0.030), ms=8)
    box(ax, 0.835, cy - 0.025, 0.145, 0.050, NL.join(['Routed', r'ensemble $b_t$']), fc=BOX_KEY, fs=8.6, weight='bold')
    arrow(ax, (0.775, cy + 0.030), (0.835, cy + 0.006), ms=8)


def panel_c(ax, y0, h):
    panel(ax, y0, h, 'c', 'Gated residual correction for TC and TN')
    cy = y0 + 0.150
    box(ax, 0.022, cy - 0.025, 0.105, 0.050, r'Routed $b_t$', fc=BOX_KEY, fs=8.6, weight='bold')
    box(ax, 0.165, cy - 0.030, 0.150, 0.060, NL.join(['Independent head', r'gate $g_{\mathrm{self}}$']), fs=8.4)
    arrow(ax, (0.127, cy), (0.165, cy), ms=8)
    gx, dy = 0.505, 0.070
    pos = {'TC': (gx - 0.115, cy + 0.020), 'CO2': (gx - 0.045, cy + dy), 'CH4': (gx + 0.055, cy + dy),
           'TN': (gx + 0.115, cy - 0.020), 'NH3': (gx + 0.045, cy - dy), 'N2O': (gx - 0.055, cy - dy),
           'GI': (gx - 0.140, cy - 0.062)}
    edges = [('NH3', 'TN', 0.526), ('CO2', 'TC', 0.457), ('CO2', 'N2O', 0.297), ('CO2', 'TN', 0.257), ('TC', 'TN', 0.251),
             ('CH4', 'CO2', -0.250), ('CH4', 'TN', -0.163), ('GI', 'TC', 0.199), ('CH4', 'TC', -0.158),
             ('NH3', 'TC', 0.158)]
    for a, b, wgt in edges:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        ax.plot([x1, x2], [y1, y2], color=LINE, lw=0.7 + 4.5 * abs(wgt), ls='-' if wgt > 0 else (0, (2.2, 1.6)),
                alpha=0.85, zorder=2, solid_capstyle='round')
    for e, (x, y) in pos.items():
        r = 0.036 if e in ('TC', 'TN') else 0.033
        ax.add_patch(Ellipse((x, y), 2 * r, 2 * r * ASPECT, fc=COLOR[e], ec=LINE, lw=0.8, zorder=3))
        ax.text(x, y, LABEL[e], ha='center', va='center', fontsize=8.6 if e in ('TC', 'TN') else 7.4, zorder=4, color=TEXT)
    for k, (style, name) in enumerate([('-', 'positive'), ((0, (2.2, 1.6)), 'negative')]):
        yy = cy + 0.096 - k * 0.022
        ax.add_line(Line2D([gx + 0.125, gx + 0.157], [yy, yy], color=LINE, lw=1.6, ls=style))
        ax.text(gx + 0.165, yy, name, ha='left', va='center', fontsize=8.0, color=TEXT)
    arrow(ax, (0.315, cy), (gx - 0.157, cy + 0.011), ms=8)
    box(ax, 0.690, cy - 0.030, 0.150, 0.060, NL.join(['Graph head', r'gate $g_{\mathrm{graph}}$']), fs=8.4)
    arrow(ax, (gx + 0.157, cy - 0.011), (0.690, cy), ms=8)
    box(ax, 0.878, cy - 0.025, 0.102, 0.050, NL.join(['Final', 'prediction']), fc=BOX_KEY, fs=8.6, weight='bold')
    arrow(ax, (0.840, cy), (0.878, cy), ms=8)
    ys = y0 + 0.032
    ax.plot([0.0745, 0.0745, 0.929], [cy - 0.025, ys, ys], color=LINE, lw=0.9, ls=(0, (3, 2)))
    arrow(ax, (0.929, ys), (0.929, cy - 0.025), lw=0.9, ms=8)
    ax.text(0.502, ys - 0.006, 'zero gate: preceding prediction kept', ha='center', va='top', fontsize=8.2, color=TEXT)


def panel_d(ax, y0, h):
    panel(ax, y0, h, 'd', 'Evaluation')
    items = [['Configuration-blocked', 'validation, 10 seeds'], ['Process-system-blocked', 'validation'],
             ['Matched', 'controls'], ['Conformal', 'intervals'], ['Data support and', 'balance checks']]
    w, gap = 0.180, 0.0125
    for k, lines in enumerate(items):
        box(ax, 0.020 + k * (w + gap), y0 + 0.012, w, 0.046, NL.join(lines), fs=8.0)


BUILDERS = [panel_a, panel_b, panel_c, panel_d]


def layout():
    """Bottom coordinate of each panel on the unit canvas."""
    y, bottoms = 1.0 - 0.005, []
    for hgt in HEIGHTS:
        y -= hgt
        bottoms.append(y)
        y -= GAP
    return bottoms


def save(fig, stem, folder):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f'{stem}.png', dpi=600, bbox_inches='tight', pad_inches=0.03, facecolor='white')
    fig.savefig(folder / f'{stem}.pdf', bbox_inches='tight', pad_inches=0.03, facecolor='white')
    plt.close(fig)


def main():
    setup_style()
    bottoms = layout()
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1.0); ax.axis('off')
    for y0, hgt, build in zip(bottoms, HEIGHTS, BUILDERS):
        build(ax, y0, hgt)
    for k in range(3):
        arrow(ax, (0.5, bottoms[k] + 0.001), (0.5, bottoms[k] - GAP + 0.001), lw=1.5, ms=11)
    save(fig, 'Fig01_workflow', OUT)
    # Each panel drawn on its own canvas at the same scale.
    for letter, y0, hgt, build in zip('abcd', bottoms, HEIGHTS, BUILDERS):
        pad = 0.004
        fig = plt.figure(figsize=(FIG_W, (hgt + 2 * pad) * FIG_H))
        ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(y0 - pad, y0 + hgt + pad); ax.axis('off')
        build(ax, y0, hgt)
        save(fig, f'Fig01_workflow_{letter}', OUT / 'subfigures')
    (OUT / 'subfigures' / 'README.md').write_text(
        '# Fig. 1 panels\n\nPanels a-d are drawn on standalone canvases by `scripts/fig1_workflow_bt_20261025.py` at the '
        'scale of the combined figure; they are not cropped from it.\n', encoding='utf-8')


if __name__ == '__main__':
    main()
