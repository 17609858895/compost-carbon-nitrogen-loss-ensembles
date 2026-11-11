"""Supplementary figures for the Bioresource Technology revision (25 Oct 2026).

Fig. S3: paired RMSE reductions of each added component in ten seeds.
Fig. S4: complete-case, size-matched and learning-curve controls.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from figure_style import setup_style, style_axis, INK, MUTED, TC_COLOR, TN_COLOR  # noqa: E402

TAB = ROOT / 'tables/revision_bt_20261025'
OUT = ROOT / 'figures/current'
CONTRASTS = [
    ('Additional predictors (feature view)', 'Feature view'),
    ('Model-family diversity', 'Model-family diversity'),
    ('Second feature view in equal ensemble', 'Second view (equal)'),
    ('Learned rather than equal weights', 'Learned weights'),
    ('Independent residual correction', 'Independent correction'),
    ('Graph residual correction', 'Graph correction'),
    ('Full pipeline vs six-expert equal average', 'Full vs equal average'),
]


def save(fig, stem):
    folder = OUT / stem
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f'{stem}.png', dpi=600, bbox_inches='tight', pad_inches=0.04, facecolor='white')
    fig.savefig(folder / f'{stem}.pdf', bbox_inches='tight', pad_inches=0.04, facecolor='white')
    plt.close(fig)


def fig_s3():
    per = pd.read_csv(TAB / 'paired_ten_seed/contrast_per_seed.csv')
    summ = pd.read_csv(TAB / 'paired_ten_seed/contrast_summary.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9), sharey=True, layout='constrained')
    for ax, e, c, letter in zip(axes, ['TC', 'TN'], [TC_COLOR, TN_COLOR], 'ab'):
        for i, (key, label) in enumerate(CONTRASTS):
            g = per[(per.endpoint == e) & (per.contrast == key)]
            s = summ[(summ.endpoint == e) & (summ.contrast == key)].iloc[0]
            ax.plot([s.pooled_p2_5, s.pooled_p97_5], [i, i], color=MUTED, lw=1.2, zorder=1)
            jitter = np.linspace(-0.16, 0.16, len(g))
            ax.scatter(g.rmse_reduction, i + jitter, s=16, color=c, edgecolors=INK, linewidths=0.3, zorder=3)
            ax.plot([g.rmse_reduction.mean()] * 2, [i - 0.28, i + 0.28], color=INK, lw=1.8, zorder=4)
        ax.axvline(0, color=INK, lw=0.8, ls='--')
        ax.set_yticks(range(len(CONTRASTS)), [label for _, label in CONTRASTS])
        ax.set_xlabel('RMSE reduction (pp)')
        ax.set_title(e, color=c if False else INK)
        style_axis(ax)
        ax.text(-0.02 if e == 'TN' else -0.62, 1.02, letter, transform=ax.transAxes, fontsize=13, fontweight='bold', va='bottom')
    axes[0].invert_yaxis()
    save(fig, 'FigS03_paired_contrasts')


def fig_s4():
    m = pd.read_csv(TAB / 'size_matched/replicate_metrics.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), layout='constrained')
    ref = m[m.seed == 20260809]
    for ax, e, c, letter in zip(axes, ['TC', 'TN'], [TC_COLOR, TN_COLOR], 'ab'):
        r = ref[(ref.endpoint == e) & (ref.design == 'Random available-case XGBoost')]
        g = r.groupby('size_label').agg(x=('train_configurations', 'mean'), y=('r2', 'mean'),
                                         lo=('r2', lambda v: v.quantile(0.05)), hi=('r2', lambda v: v.quantile(0.95))).sort_values('x')
        ax.fill_between(g.x, g.lo, g.hi, color=c, alpha=0.25, lw=0)
        ax.plot(g.x, g.y, 'o-', color=c, mec=INK, mew=0.4, ms=5, lw=1.6, label='Random available-case subsets')
        for design, marker, label in [('Complete-case XGBoost', 's', 'Complete-case XGBoost'),
                                      ('Complete-case ExtraTrees', '^', 'Complete-case ExtraTrees'),
                                      ('Complete-case training mean', 'D', 'Complete-case mean')]:
            d = ref[(ref.endpoint == e) & (ref.design == design)]
            ax.scatter(d.train_configurations.mean(), d.r2.mean(), marker=marker, s=34, facecolors='white', edgecolors=INK,
                       linewidths=0.9, zorder=4, label=label)
        ax.axhline(0, color=INK, lw=0.7, ls='--')
        ax.set_xscale('log')
        ax.set_ylim(-0.3, 0.85)
        ticks = [30, 60, 100, 200, 400]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel('Training configurations per fold (log scale)')
        ax.set_ylabel(f'{e}: out-of-fold $R^2$')
        style_axis(ax)
        ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=13, fontweight='bold', va='bottom')
    axes[1].legend(loc='upper left', fontsize=7.5, frameon=False)
    save(fig, 'FigS04_size_matched_controls')


if __name__ == '__main__':
    setup_style()
    for name in sys.argv[1:] or ['s3', 's4']:
        {'s3': fig_s3, 's4': fig_s4}[name]()
