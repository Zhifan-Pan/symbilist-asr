"""Render Figure 2 from the canonical fit, matched seed pairs, and isolated CRC calibration."""
from pathlib import Path
import os, json
os.environ.setdefault('SOURCE_DATE_EPOCH', '1795564800')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
OUT = ROOT / 'manuscript' / 'figures'


def read(name):
    return json.loads((RES / (name + '.json')).read_text())


def build_fig2_full_width():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 7.4,
        'pdf.fonttype': 42,
        'axes.labelsize': 7.5,
        'axes.titlesize': 8.1,
        'xtick.labelsize': 6.8,
        'ytick.labelsize': 6.8,
        'axes.linewidth': 0.6,
        'axes.edgecolor': '#536270',
        'text.color': '#172A39',
        'axes.labelcolor': '#273845',
        'xtick.color': '#334654',
        'ytick.color': '#334654',
    })
    navy, teal, rust, gray = '#275784', '#11756F', '#A6532D', '#687786'
    fig, axs = plt.subplots(1, 3, figsize=(7.12, 2.26), gridspec_kw={'width_ratios': [1.10, 1.16, 0.94]})
    fig.subplots_adjust(left=0.06, right=0.975, top=0.84, bottom=0.22, wspace=0.58)

    # Panel (a): Per-language FLEURS-12 WER difference (Phrase minus Whole)
    v = read('v2_fleurs_kathbath_master')['canonical_te']
    pl, whole = v['nHGB']['per_lang'], v['whole']['per_lang']
    ds = sorted([(pl[k]['WER'] - whole[k]['WER'], k.split('_')[0]) for k in sorted(pl)])
    ax, b, c = axs
    for i, (diff, lang) in enumerate(ds):
        ax.plot([diff, 0], [i, i], lw=1.35, color='#C2D5E5', zorder=2)
        ax.plot(diff, i, 'o', color=navy, markersize=3.8, zorder=3)
    ax.axvline(0, color=gray, lw=0.75)
    ax.set_yticks(range(len(ds)), [l for _, l in ds])
    ax.invert_yaxis()
    ax.set_xlim(min(d for d, _ in ds) - 0.18, 0.08)
    ax.set_xlabel('WER difference (pp)')
    ax.set_title('(a) Phrase minus Whole', loc='left', fontweight='bold')

    # Panel (b): Adaptive minus Fixed-L=3 across 3 matched seeds
    f = read('strengthening/experiments/fixed_l3/fixed_l3_scores')['summary']
    labels = ['FLEURS WER', 'FLEURS CER', 'Kathbath WER', 'Kathbath CER']
    for i, (scope, metric) in enumerate([(k, m) for k in ('te', 'kb') for m in ('macro_WER', 'macro_CER')]):
        record = f[scope][metric]['adaptive_minus_fixed_pp']
        vals = record['values']
        y = 3 - i
        b.plot([min(vals), max(vals)], [y, y], lw=1.0, color='#B4BFC7')
        for j, x in enumerate(vals):
            b.scatter(x, y + [-0.12, 0.0, 0.12][j], facecolor='white', edgecolor=teal, s=15, linewidth=0.9, zorder=3)
        b.scatter(record['mean'], y, marker='D', color=navy, s=18, zorder=4)
    b.axvline(0, color=gray, linestyle='--', lw=0.8)
    b.set_yticks(range(4), labels[::-1])
    b.tick_params(axis='y', labelsize=6.4)
    b.set_ylim(-0.5, 3.95)
    b.set_xlim(-0.18, 0.13)
    b.set_xticks([-0.15, -0.075, 0, 0.075], ['−0.15', '−0.075', '0', '+0.075'])
    b.set_xlabel('Paired difference (pp)')
    b.set_title('(b) Adaptive minus fixed', loc='left', fontweight='bold')
    b.scatter([], [], facecolor='white', edgecolor=teal, s=15, label='One seed')
    b.scatter([], [], marker='D', color=navy, s=16, label='Mean')
    b.legend(loc='upper center', bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=5.8,
             handletextpad=0.12, columnspacing=0.65, frameon=False, borderaxespad=0)

    # Panel (c): Isolated CRC calibration harm reduction vs. target alpha=6%
    cal = read('strengthening/experiments/calibration/official_summaries')
    c.axhspan(0, 6.0, color='#ECFDF5', alpha=0.85, zorder=0)
    c.axhline(6.0, color=teal, ls=':', lw=0.95, zorder=1)
    c.text(-0.21, 5.65, r'Target $\alpha{=}6\%$', fontsize=5.6, color=teal, fontweight='bold', ha='left', va='top')
    for k, label, col, marker, ls in [('FLEURS12', 'FLEURS', navy, 'o', '-'), ('Kathbath', 'Kathbath', rust, 's', '--')]:
        h = [cal[k]['raw_recording_harm_rate'] * 100, cal[k]['deployed_recording_harm_rate'] * 100]
        c.plot([0, 1], h, color=col, ls=ls, marker=marker, markersize=4, lw=1.35, label=label, zorder=3)
        for j, y in enumerate(h):
            if j == 1:
                dx, dy, ha = 5, -2.5, 'left'
            elif k == 'FLEURS12':
                dx, dy, ha = 0, 5, 'center'
            else:
                dx, dy, ha = 0, -11, 'center'
            c.annotate(f'{y:.2f}%', (j, y), xytext=(dx, dy), textcoords='offset points',
                       fontsize=6.0, color=col, ha=ha, fontweight='bold')
    c.set_xlim(-0.24, 1.44)
    c.set_ylim(0, 13.8)
    c.set_yticks([0, 4, 6, 8, 12])
    c.set_xticks([0, 1], ['Ungated', 'Gated'])
    c.set_ylabel('Recordings harmed (%)', labelpad=2)
    c.set_title('(c) Isolated CRC gating', loc='left', fontweight='bold')
    c.legend(frameon=False, fontsize=6.1, loc='upper right', ncol=1, handlelength=1.2, borderpad=0.1)

    for k in axs:
        k.spines[['top', 'right']].set_visible(False)
        k.tick_params(length=2.2, width=0.55, pad=2)
        k.set_axisbelow(True)
    ax.grid(axis='x', alpha=0.25, ls=':')
    b.grid(axis='x', alpha=0.25, ls=':')
    c.grid(axis='y', alpha=0.25, ls=':')

    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / 'mechanism_and_risk.pdf', metadata={'Creator': 'SYMBILIST results renderer'})
    plt.close(fig)


if __name__ == '__main__':
    build_fig2_full_width()
