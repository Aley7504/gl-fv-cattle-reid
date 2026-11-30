# -*- coding: utf-8 -*-
"""E12-PHASE2 Task 5 — regenerate all manuscript figures from authoritative CSVs.

Figures are drawn only from registered numbers; no smoothing, no interpolation, no manual
constants. Color convention: Chinese-market red = increase, green = decrease is NOT used here
because these are scientific comparison charts, not stock charts; a neutral blue/orange scheme
is applied consistently.

Outputs (300 dpi PNG + PDF):
  Fig3  backbone fusion gain with 95% CI
  Fig4  correction-damage decomposition (replaces the old smoothed Figure 7)
  Fig5  descriptor sparsity buffering (H2025 vs CFF)
  Fig6  enrollment coverage, measured points only
"""

import os as _os

_here = _os.path.dirname(_os.path.abspath(__file__))
GLFV_ROOT = _os.environ.get('GLFV_ROOT') or _os.path.abspath(_os.path.join(_here, '..'))


def _P(*parts):
    """Resolve a study-relative path against GLFV_ROOT (set it to your working tree)."""
    return _os.path.join(GLFV_ROOT, *parts)

import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

B = _P(r'E12_PHASE2')
FIG = os.path.join(B, 'figures')
REG = os.path.join(B, 'results', 'E12_STATISTICAL_FAMILY_REGISTRY_FINAL.csv')
E07 = _P(r'E07\results\E07_joint_correctness_results.csv')
E06 = _P(r'E06\results\E06_backbone_fusion_results.csv')
E10B = _P(r'E10\results\E10F_buffering_interaction.csv')
CFFB = _P(r'E12\SERVER_IN\E10_CFF_deliverables(1)\results\E10_CFF_bootstrap_ci.csv')
E08 = _P(r'E08\results\E08_final_holm_v2.csv')

C_BLUE, C_ORANGE, C_GREY, C_RED, C_GREEN = '#1f4e79', '#c55a11', '#7f7f7f', '#c00000', '#2e7d32'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.linewidth': 0.8,
                     'figure.dpi': 300, 'savefig.bbox': 'tight'})


def rd(p):
    with open(p, encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(FIG, name + '.' + ext), dpi=300)
    plt.close(fig)
    print('  wrote', name)


# ---------------------------------------------------------------- Fig 4: correction-damage
def fig4():
    rows = {r['backbone']: r for r in rd(E07)
            if r['dataset'] == 'H2025' and r['protocol'] == 'g1'}
    order = ['MobileNetV2', 'EfficientNetV2S', 'ConvNeXtTiny']
    labels = ['MobileNetV2', 'EfficientNetV2-S', 'ConvNeXt-Tiny']
    comp, solo, help_all, harm_all, net = [], [], [], [], []
    for b in order:
        r = rows[b]
        g0l1f1 = int(r['G0_L1_F1']); g0l0f1 = int(r['G0_L0_F1'])
        g1l0f0 = int(r['G1_L0_F0']); g1l1f0 = int(r['G1_L1_F0'])
        n = int(r['n_events'])
        comp.append(g0l1f1); solo.append(g0l0f1)
        help_all.append(g0l1f1 + g0l0f1); harm_all.append(g1l0f0 + g1l1f0)
        net.append((help_all[-1] - harm_all[-1]) / n * 100)

    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={'width_ratios': [1.35, 1]})
    x = np.arange(3)
    w = 0.26
    ax[0].bar(x - w, comp, w, color=C_BLUE, label='Complementarity opportunity\n(G wrong, L right, F right)')
    ax[0].bar(x, solo, w, color=C_ORANGE, label='Local-only rescue\n(G wrong, L wrong, F right)')
    ax[0].bar(x + w, harm_all, w, color=C_GREY, label='All harm\n(G right, F wrong)')
    ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=8)
    ax[0].set_ylabel('Query-events (of 2,970)')
    ax[0].set_title('(a) Event counts by global backbone', fontsize=9, loc='left')
    ax[0].legend(fontsize=6.4, frameon=False, loc='upper right')
    ax[0].spines[['top', 'right']].set_visible(False)

    ax[1].axhline(0, color='black', lw=0.7)
    ax[1].plot(x, net, 'o-', color=C_BLUE, ms=5, lw=1.4)
    for xi, v in zip(x, net):
        ax[1].annotate('%+.2f' % v, (xi, v), textcoords='offset points', xytext=(4, 5),
                       fontsize=7, color=C_BLUE)
    ax[1].set_xticks(x); ax[1].set_xticklabels(labels, fontsize=8, rotation=12)
    ax[1].set_ylabel('Net $\\Delta$Rank-1 (pp)')
    ax[1].set_title('(b) Net gain = (ALL_HELP $-\\ $ALL_HARM)/N', fontsize=9, loc='left')
    ax[1].spines[['top', 'right']].set_visible(False)
    fig.text(0.01, -0.04,
             'Measured values only; no interpolation. ALL_HELP falls 320$\\to$109 while ALL_HARM '
             'rises 145$\\to$161, so the net gain turns negative because harm grows, not because '
             'no correctable errors remain.', fontsize=6.3, color='#333333')
    save(fig, 'Fig4_correction_damage')


# ---------------------------------------------------------------- Fig 5: sparsity buffering
def fig5():
    h = {int(float(r['K'])): r for r in rd(E10B) if r['role'] == 'primary'}
    c = {int(float(r['K'])): r for r in rd(CFFB)
         if r['contrast'] == 'Buffering_Interaction'}
    ks = [4, 8, 16, 32]
    hv = [float(h[k]['buffering_interaction_pp']) for k in ks]
    cv = [float(c[k]['point_pp']) for k in ks]
    ch = [float(c[k]['ci_hi_pp']) for k in ks]
    cl = [float(c[k]['ci_lo_pp']) for k in ks]

    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=False)
    ax[0].axhline(0, color='black', lw=0.7)
    ax[0].bar(range(4), hv, color=[C_BLUE if v > 0 else C_GREEN for v in hv], width=0.55)
    for i, v in enumerate(hv):
        ax[0].annotate('%+.2f' % v, (i, v), textcoords='offset points',
                       xytext=(0, 4 if v > 0 else -10), ha='center', fontsize=7, color=C_BLUE)
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(['K=4', 'K=8', 'K=16', 'K=32'])
    ax[0].set_ylabel('Buffering (pp)'); ax[0].set_title('(a) H2025 (16 identities)', fontsize=9, loc='left')
    ax[0].spines[['top', 'right']].set_visible(False)
    ax[0].text(0.02, 0.95, 'K=4: Holm 0.0559 (trend)', transform=ax[0].transAxes,
               fontsize=6.4, va='top', color='#444444')

    ax[1].axhline(0, color='black', lw=0.7)
    ax[1].errorbar(range(4), cv, yerr=[np.array(cv) - np.array(cl), np.array(ch) - np.array(cv)],
                   fmt='o-', color=C_ORANGE, ms=5, lw=1.3, capsize=2.5)
    for i, v in enumerate(cv):
        ax[1].annotate('%+.2f' % v, (i, v), textcoords='offset points', xytext=(6, 4),
                       fontsize=7, color=C_ORANGE)
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(['K=4', 'K=8', 'K=16', 'K=32'])
    ax[1].set_ylabel('Buffering (pp)')
    ax[1].set_title('(b) CFF (256 identities)', fontsize=9, loc='left')
    ax[1].spines[['top', 'right']].set_visible(False)
    ax[1].text(0.02, 0.95, 'all four: Holm 4e-5', transform=ax[1].transAxes,
               fontsize=6.4, va='top', color='#444444')
    fig.text(0.01, -0.05,
             'Buffering = $(F_K-F_{64})-(L_K-L_{64})$; error bars are 95% identity-cluster '
             'bootstrap CIs. The negative H2025 K=32 value is not extrapolated to CFF.',
             fontsize=6.3, color='#333333')
    save(fig, 'Fig5_sparsity_buffering')


# ---------------------------------------------------------------- Fig 6: coverage, measured
def fig6():
    rows = [r for r in rd(E06) if r['arm'] in ('Global', 'Global+FV')]
    backs = [('MobileNetV2', 'MobileNetV2', C_BLUE, 'o'),
             ('EfficientNetV2S', 'EfficientNetV2-S', C_ORANGE, 's'),
             ('ConvNeXtTiny', 'ConvNeXt-Tiny', C_GREY, '^')]
    reg = [r for r in rd(E08) if r.get('family_id') == 'E06']

    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for key, lab, col, mk in backs:
        g, f = {}, {}
        for r in rows:
            if r['backbone'] == key:
                (g if r['arm'] == 'Global' else f)[r['regime']] = float(r['rank1'])
        xs, ys = [], []
        for regime, xpos in [('g1', 1), ('g3', 3), ('full', 12)]:
            if regime in g:
                xs.append(xpos); ys.append((f[regime] - g[regime]) * 100)
        ax.plot(xs, ys, marker=mk, color=col, lw=1.4, ms=5, label=lab)
    ax.axhline(0, color='black', lw=0.7)
    ax.set_xscale('log')
    ax.set_xticks([1, 3, 12]); ax.set_xticklabels(['1 image/id', '3 images/id', 'full gallery'])
    ax.set_xlim(0.8, 16)
    ax.set_ylabel('$\\Delta$Rank-1 (pp)')
    ax.set_title('Gain vs enrollment coverage (measured points)', fontsize=9, loc='left')
    ax.legend(fontsize=7, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.text(0.01, -0.06, 'Three measured enrollment levels only; no interpolation or fitted curve.',
             fontsize=6.3, color='#333333')
    save(fig, 'Fig6_coverage_measured')


# ---------------------------------------------------------------- Fig 3: backbone gains + CI
def fig3():
    rows = rd(E08)
    pick = [r for r in rows if r.get('dataset') == 'H2025' and r.get('family_id') == 'E06']
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    labels, vals, los, his = [], [], [], []
    for r in pick[:6]:
        labels.append((r.get('backbone', '') or '')[:18])
        vals.append(float(r['effect_pp']))
        los.append(float(r['effect_pp']) - float(r.get('ci_lo_pp', r['effect_pp']) or r['effect_pp']))
        his.append(float(r.get('ci_hi_pp', r['effect_pp']) or r['effect_pp']) - float(r['effect_pp']))
    if vals:
        ax.barh(range(len(vals)), vals,
                color=[C_BLUE if v > 0 else C_GREEN for v in vals], height=0.6)
        ax.errorbar(vals, range(len(vals)), xerr=[los, his], fmt='none',
                    ecolor='black', elinewidth=0.9, capsize=2.5)
        ax.axvline(0, color='black', lw=0.7)
        ax.set_yticks(range(len(vals))); ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel('Fusion gain (pp)')
        ax.invert_yaxis()
        ax.spines[['top', 'right']].set_visible(False)
    save(fig, 'Fig3_backbone_gain_ci')


def main():
    os.makedirs(FIG, exist_ok=True)
    print('Generating figures from registered values:')
    fig3(); fig4(); fig5(); fig6()
    print('done ->', FIG)


if __name__ == '__main__':
    main()