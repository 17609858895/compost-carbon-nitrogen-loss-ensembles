"""Vector redraw of Fig. 1 for the Bioresource Technology revision.

Colour encodes endpoint identity only and is identical in panels a and c:
carbon endpoints use warm hues, nitrogen endpoints cool hues and GI green.
Predictor groups, model families and evaluation steps use neutral fills and
are identified by text, so no colour is shared between different encodings.
"""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Ellipse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from figure_style import setup_style, darken, INK, MUTED  # noqa: E402

OUT = ROOT / 'figures/current/Fig01_workflow'
ENDPOINTS = ['CH4', 'CO2', 'TC', 'N2O', 'NH3', 'TN', 'GI']
LABEL = {'CH4': r'CH$_4$-C', 'CO2': r'CO$_2$-C', 'TC': 'TC', 'N2O': r'N$_2$O-N', 'NH3': r'NH$_3$-N', 'TN': 'TN', 'GI': 'GI'}
# Same endpoint colours as Figs. 2-6 (TC and TN) and the revised Fig. 4b graph.
COLOR = {'TC': '#DF9E9B', 'CO2': '#FFD0E9', 'CH4': '#F6D58B',
         'TN': '#99BADF', 'NH3': '#99CDCE', 'N2O': '#999ACD', 'GI': '#D8E7CA'}
NEUTRAL = '#EEF1F3'
NEUTRAL_DARK = '#D5DBDF'
FRAME = '#B7C0C6'
FIG_W, FIG_H = 7.4, 9.6
ASPECT = FIG_W / FIG_H  # equal physical radii in x and y on the unit canvas
NL = '\n'


def box(ax, x, y, w, h, text=None, fc=NEUTRAL, ec=FRAME, lw=0.8, fs=8.0, ha='center', r=0.012, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw))
    if text is not None:
        tx = x + w / 2 if ha == 'center' else x + 0.012
        ax.text(tx, y + h / 2, text, ha=ha, va='center', fontsize=fs, color=color, linespacing=1.25)


def arrow(ax, p, q, color=INK, lw=1.0, ls='-', ms=9):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=ms, color=color, lw=lw, linestyle=ls,
                                 shrinkA=0, shrinkB=0))


def panel(ax, x, y, w, h, letter, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.015', fc='white', ec=FRAME, lw=0.9))
    ax.text(x + 0.012, y + h - 0.010, letter, ha='left', va='top', fontsize=13, fontweight='bold', color=INK)
    ax.text(x + 0.045, y + h - 0.012, title, ha='left', va='top', fontsize=10.5, color=INK)


def panel_a(ax, y0, h):
    panel(ax, 0.0, y0, 1.0, h, 'a', 'Recorded process predictors and incomplete endpoint labels')
    top = y0 + h - 0.045
    groups = [('Feedstock and additives', NL.join(['Main, secondary and tertiary feedstock codes;',
                                                   'four additive codes; additive rate (% DW)'])),
              ('Initial mixture', 'Initial C/N ratio; initial moisture (%)'),
              ('Scale and reactor', 'Composting method; enclosure; volume (m$^3$)'),
              ('Operation', NL.join(['Duration (d); recorded turning variable;',
                                     'ventilation type, interval, duration, days and rate']))]
    gh = 0.047
    for k, (name, items) in enumerate(groups):
        yy = top - (k + 1) * (gh + 0.008)
        box(ax, 0.020, yy, 0.168, gh, name, fc=NEUTRAL_DARK, fs=7.3)
        box(ax, 0.193, yy, 0.322, gh, items, fc=NEUTRAL, fs=6.9, ha='left')
    yy = top - 5 * (gh + 0.008) + 0.012
    box(ax, 0.020, yy, 0.495, 0.034, 'Augmented view only: initial pH, TN, TC or GI when reported for that endpoint',
        fc='white', fs=7.0)
    ax.text(0.2675, top + 0.004, '20 common predictors define a process configuration', ha='center', va='bottom',
            fontsize=7.8, color=MUTED)
    x0, cw = 0.595, 0.052
    rows = [['TN'], ['TC'], ['NH3', 'TN'], ['CH4', 'N2O'], ['GI'], ['CH4', 'CO2', 'N2O', 'TC', 'TN'],
            ['CH4', 'N2O', 'NH3', 'TC', 'TN', 'GI'], ENDPOINTS]
    rh = 0.024
    ytop = top - 0.026
    for j, e in enumerate(ENDPOINTS):
        ax.text(x0 + j * cw + cw / 2, ytop + 0.006, LABEL[e], ha='center', va='bottom', fontsize=7.3, color=INK)
    for i, observed in enumerate(rows):
        yy = ytop - (i + 1) * (rh + 0.004)
        for j, e in enumerate(ENDPOINTS):
            filled = e in observed
            ax.add_patch(Rectangle((x0 + j * cw + 0.006, yy), cw - 0.012, rh, fc=COLOR[e] if filled else 'white',
                                   ec=darken(COLOR[e], 0.75) if filled else '#C9D0D4', lw=0.7))
        ax.text(x0 - 0.008, yy + rh / 2, f'Config. {i + 1}', ha='right', va='center', fontsize=6.6, color=MUTED)
    ax.text(x0 + 3.5 * cw, ytop - 8 * (rh + 0.004) - 0.010,
            NL.join(['Filled, endpoint reported; open, missing (illustrative rows).',
                     '972 of 1,251 configurations report one endpoint; 36 report all seven.']),
            ha='center', va='top', fontsize=6.7, color=MUTED, linespacing=1.2)


def panel_b(ax, y0, h):
    panel(ax, 0.0, y0, 1.0, h, 'b', 'Endpoint-specific expert ensemble (fitted separately for each endpoint)')
    cy = y0 + h / 2 - 0.014
    box(ax, 0.030, cy + 0.016, 0.150, 0.040, NL.join(['Common view', '(20 predictors)']), fs=7.4)
    box(ax, 0.030, cy - 0.056, 0.150, 0.040, NL.join(['Augmented view', '(+ initial state)']), fs=7.4)
    families = ['XGBoost', 'LightGBM', 'ExtraTrees']
    for k, name in enumerate(families):
        yy = cy + 0.040 - k * 0.040
        box(ax, 0.255, yy - 0.015, 0.135, 0.030, name, fc=NEUTRAL_DARK, fs=7.6)
        for v in (cy + 0.036, cy - 0.036):
            arrow(ax, (0.180, v), (0.255, yy), lw=0.55, color=MUTED, ms=5)
    box(ax, 0.440, cy - 0.034, 0.195, 0.068, NL.join(['6 experts', '(3 families × 2 views)', 'inner 3-fold OOF predictions']),
        fs=7.0)
    for k in range(3):
        arrow(ax, (0.390, cy + 0.040 - k * 0.040), (0.440, cy), lw=0.7, color=MUTED, ms=6)
    box(ax, 0.690, cy + 0.006, 0.155, 0.046, NL.join(['Learned convex weights', '(non-negative, sum to 1)']), fs=7.0)
    box(ax, 0.690, cy - 0.056, 0.155, 0.046, NL.join(['Equal average', '(matched control)']), fs=7.0, fc='white')
    arrow(ax, (0.635, cy + 0.010), (0.690, cy + 0.029), lw=0.8, ms=7)
    arrow(ax, (0.635, cy - 0.010), (0.690, cy - 0.033), lw=0.8, ms=7)
    box(ax, 0.880, cy - 0.024, 0.100, 0.048, NL.join(['Routed', r'prediction $b_t$']), fs=7.2, fc=NEUTRAL_DARK)
    arrow(ax, (0.845, cy + 0.029), (0.880, cy + 0.004), lw=0.8, ms=7)


def panel_c(ax, y0, h):
    panel(ax, 0.0, y0, 1.0, h, 'c', 'Sequential residual correction for TC and TN (exploratory transfer stage)')
    cy = y0 + 0.160
    box(ax, 0.025, cy - 0.024, 0.105, 0.048, r'Routed $b_t$', fs=7.6, fc=NEUTRAL_DARK)
    box(ax, 0.170, cy - 0.034, 0.150, 0.068,
        NL.join(['Independent head', '(own prediction only)', r'gate $g_{\mathrm{self}}\in[0,1]$']), fs=7.0)
    arrow(ax, (0.130, cy), (0.170, cy), ms=7)
    gx, gy = 0.505, cy
    pos = {'TC': (gx - 0.105, gy + 0.030), 'CO2': (gx - 0.045, gy + 0.068), 'CH4': (gx + 0.045, gy + 0.068),
           'TN': (gx + 0.105, gy - 0.030), 'NH3': (gx + 0.045, gy - 0.068), 'N2O': (gx - 0.045, gy - 0.068),
           'GI': (gx - 0.105, gy - 0.040)}
    edges = [('NH3', 'TN', 0.526), ('CO2', 'TC', 0.457), ('CO2', 'N2O', 0.297), ('CO2', 'TN', 0.257), ('TC', 'TN', 0.251),
             ('CH4', 'CO2', -0.250), ('CH4', 'TN', -0.163), ('GI', 'TC', 0.199), ('CH4', 'TC', -0.158),
             ('NH3', 'TC', 0.158)]
    for a, b, wgt in edges:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        ax.plot([x1, x2], [y1, y2], color=INK if wgt > 0 else MUTED, lw=0.6 + 4.5 * abs(wgt),
                ls='-' if wgt > 0 else (0, (2.2, 1.6)), alpha=0.75, zorder=2, solid_capstyle='round')
    for e, (x, y) in pos.items():
        r = 0.030 if e in ('TC', 'TN') else 0.027
        ax.add_patch(Ellipse((x, y), 2 * r, 2 * r * ASPECT, fc=COLOR[e], ec=INK, lw=0.6, zorder=3))
        ax.text(x, y, LABEL[e], ha='center', va='center', fontsize=7.4 if e in ('TC', 'TN') else 6.2, zorder=4, color=INK)
    ax.text(gx, gy - 0.094, 'Training-only residual graph: solid, positive; dashed, negative; width, |mean edge|',
            ha='center', va='top', fontsize=6.4, color=MUTED)
    arrow(ax, (0.320, cy), (gx - 0.140, cy), ms=7)
    box(ax, 0.690, cy - 0.034, 0.160, 0.068,
        NL.join(['Graph head', '(neighbouring endpoints)', r'gate $g_{\mathrm{graph}}\in[0,1]$']), fs=7.0)
    arrow(ax, (gx + 0.140, cy), (0.690, cy), ms=7)
    box(ax, 0.885, cy - 0.024, 0.095, 0.048, NL.join(['Full-pipeline', 'prediction']), fs=7.0, fc=NEUTRAL_DARK)
    arrow(ax, (0.850, cy), (0.885, cy), ms=7)
    ys = y0 + 0.030
    ax.plot([0.077, 0.077, 0.932], [cy - 0.024, ys, ys], color=MUTED, lw=0.8, ls=(0, (3, 2)))
    arrow(ax, (0.932, ys), (0.932, cy - 0.024), color=MUTED, lw=0.8, ms=7)
    ax.text(0.505, ys - 0.006, 'Skip path: a zero gate returns the preceding prediction exactly '
            '(inner gain < 0.25% of calibration RMSE)', ha='center', va='top', fontsize=6.7, color=MUTED)


def panel_d(ax, y0, h):
    panel(ax, 0.0, y0, 1.0, h, 'd', 'Evaluation and diagnostics')
    items = [(['Configuration-blocked', '5-fold validation', '(10 seeds)'], ['Primary performance', 'and paired contrasts']),
             (['Process-system-blocked', '5-fold validation'], ['Proxy for unseen', 'studies or systems']),
             (['Matched controls'], ['Complete-case, size-matched,', 'equal-average, multitask']),
             (['Split-conformal', 'calibration (20%)'], ['Absolute and normalized', 'scores; coverage']),
             (['Data support and', 'balance checks'], ['Novelty strata; C and N', 'balance inequalities'])]
    w, gap = 0.178, 0.0115
    for k, (head, sub) in enumerate(items):
        x = 0.020 + k * (w + gap)
        box(ax, x, y0 + 0.052, w, 0.050, NL.join(head), fc=NEUTRAL_DARK, fs=7.0)
        box(ax, x, y0 + 0.010, w, 0.038, NL.join(sub), fc='white', fs=6.6, color=MUTED)


def main():
    setup_style()
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1.0); ax.axis('off')
    heights = [0.335, 0.165, 0.290, 0.150]
    gap = 0.020
    y = 1.0 - 0.005
    tops = []
    for hgt, build in zip(heights, [panel_a, panel_b, panel_c, panel_d]):
        y -= hgt; build(ax, y, hgt); tops.append(y); y -= gap
    for k in range(3):
        arrow(ax, (0.5, tops[k] + 0.001), (0.5, tops[k] - gap + 0.001), lw=1.4, ms=10)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / 'Fig01_workflow.png', dpi=600, bbox_inches='tight', pad_inches=0.03, facecolor='white')
    fig.savefig(OUT / 'Fig01_workflow.pdf', bbox_inches='tight', pad_inches=0.03, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
