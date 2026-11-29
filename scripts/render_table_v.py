"""Render Table IV ablations (v2 adaptive module & matched partition controls + strict LM/depth switches)."""
import argparse
import json
from pathlib import Path
import re

ON = r'$\checkmark$'
OFF = '---'


def read(directory, stem):
    return json.loads((directory / (stem + '.json')).read_text(encoding='utf-8'))


def rates(record, macro=False):
    prefix = 'macro_' if macro else ''
    return tuple(record[prefix + metric] for metric in ('WER', 'CER'))


def digits(values, bold=False):
    if bold:
        return [r'\textbf{' + f'{v:.3f}' + '}' for v in values]
    return [f'{v:.3f}' for v in values]


def deltas(values):
    return [f'${v:+.3f}$' for v in values]


def flags(items):
    return [ON if bit else OFF for bit in items]


def row(cells):
    return ' & '.join(cells) + r'\\'


def render(directory):
    v2 = read(directory, 'v2_fleurs_kathbath_master')
    aux = read(directory, 'v2_paper_aux_stats')
    master = read(directory, 'trackA_unified_sym05_master')
    variants = read(directory, 'trackA_crc_sweep_and_extra')
    nolm = read(directory, 'solid_enhancement_checks')['E3_no_external_LM_control']
    wcn = read(directory, 'trackA_wcn_slot_lm')

    def v2_scores(key):
        return rates(v2['canonical_te'][key], macro=True) + rates(v2['canonical_kb'][key], macro=True)

    def master_scores(key):
        return (
            rates(master['FLEURS12_official_test'][key], macro=True)
            + rates(master['Kathbath_testunk'][key], macro=True)
        )

    no_ctx = (
        aux['ablation_no_context_24d_v2']['FLEURS12']['WER'],
        aux['ablation_no_context_24d_v2']['FLEURS12']['CER'],
        aux['ablation_no_context_24d_v2']['Kathbath']['WER'],
        aux['ablation_no_context_24d_v2']['Kathbath']['CER'],
    )

    # Panel (a): v2 module checkmark ablations (Omni anchor, MMS anchor, learned Pass 2, 8-dim Ctx)
    modules = [
        (r'\oursrow\SymBiList{}', (1, 1, 1, 1), v2_scores('nHGB'), True),
        ('Omni anchor', (1, 0, 0, 1), v2_scores('dir1'), False),
        ('MMS anchor', (0, 1, 0, 1), v2_scores('dir2'), False),
        ('Risk rule', (1, 1, 0, 1), v2_scores('risk'), False),
        ('No context', (1, 1, 1, 0), no_ctx, False),
    ]

    # Panel (b): matched-scorer v2 partition controls + strict-baseline Word-slot / HGB references
    wslot = sum((rates(wcn[s]['WordSlot_Hslot_matched'], macro=True) for s in ('FLEURS12', 'Kathbath')), ())
    f=read(directory, 'strengthening/experiments/fixed_l3/fixed_l3_scores')['summary']
    def mean3(key):
        return [f[ds][m][key]['mean'] for ds in ('te','kb') for m in ('macro_WER','macro_CER')]
    ext=read(directory,'fp_fleurs12_official_test')['systems']['SymBiPhrase_HGB24']
    ek=read(directory,'testunk_complete_table3')['SymBiPhrase_HGB_24d']
    partitions = [
        (r'Strict agreement ($\tau{=}1.0$)', v2_scores('Strict_tau1_matched_v2')),
        (r'Random-$Q_{\mathrm{var}}$ partition', v2_scores('Random_Qvar_matched_v2')),
        (r'Fixed-$L{=}3$ partition', v2_scores('Fixed_L3_matched_v2')),
        (r'Shifted boundaries ($\pm2$ cells)', v2_scores('Shifted2_matched_v2')),
        (r'Word-slot partition\textsuperscript{*}', wslot),
        (r'\SymBiPhrase{} HGB ranker\textsuperscript{*}', rates(ext,True)+rates(ek,True)),
    ]

    # Panel (c): list depth and external LM checkmark controls (strict-agreement controls)
    n1 = variants['nbest_width_official_test']['N1']

    def greedy(key):
        return sum((rates(n1[scope + '_' + key]) for scope in ('FLEURS12', 'Kathbath')), ())

    def no_lm(key):
        return sum((rates(nolm[scope][key]) for scope in ('FLEURS12_test', 'Kathbath_testunk')), ())

    n1_whole = greedy('Whole')
    n1_phrase = greedy('SymBiList')
    n1_diff = tuple(p - w for p, w in zip(n1_phrase, n1_whole))

    datasets = [r'\multicolumn{2}{c}{\textbf{FLEURS-12}}',
                r'\multicolumn{2}{c}{\textbf{Kathbath}}']
    metrics = [r'WER$\downarrow$', r'CER$\downarrow$'] * 2
    rule = r'\cmidrule(lr){6-7}\cmidrule(lr){8-9}'

    lines = [
        r'\begin{table}[t]',
        r'\caption{Ablation study on two-source fusion (\%). '
        r'$\checkmark$ = enabled; --- = disabled; P2 = learned Pass~2; \textsuperscript{*}strict $\tau{=}1.0$ control.}\label{tab:ablation}',
        r'\centering\footnotesize\renewcommand{\arraystretch}{0.86}\setlength{\tabcolsep}{1.2pt}',
        r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lcccccccc@{}}\toprule',
        row([r'\multicolumn{5}{@{}l}{\emph{(a) Modules (one fixed fit)}}', *datasets]),
        rule,
        row([r'\textbf{Variant}', 'Omni', 'MMS', 'P2', 'Ctx', *metrics]) + r'\midrule',
    ]
    for name, used, values, is_bold in modules:
        lines.append(row([name, *flags(used), *digits(values, bold=is_bold)]))

    lines.extend([
        r'\midrule',
        r'\multicolumn{9}{@{}l}{\emph{(b) Partition controls (one fixed fit); historical controls marked *}}\\',
    ])
    for name, values in partitions:
        lines.append(row([r'\multicolumn{5}{@{}l}{' + name + '}', *digits(values)]))

    lines.extend([r'\midrule',r'\multicolumn{9}{@{}l}{\emph{(c) Matched boundary comparison: three-fit means}}\\'])
    for name,key in [('Fixed-$L{=}3$', 'fixed'), ('Adaptive','adaptive')]:
        lines.append(row([r'\multicolumn{5}{@{}l}{'+name+'}',*digits(mean3(key))]))
    lines.extend([
        r'\midrule',
        row([r'\textbf{(d) Output\textsuperscript{*}}', 'List', r'\multicolumn{2}{c}{$n$-gram}', '1.7B', *metrics]) + r'\midrule',
        row(['Whole', '1', r'\multicolumn{2}{c}{' + ON + '}', OFF, *digits(n1_whole)]),
        row(['Phrase', '1', r'\multicolumn{2}{c}{' + ON + '}', OFF, *digits(n1_phrase)]),
        row([r'\multicolumn{5}{@{}l}{\quad\emph{$\Delta$ ($N{=}1$ Phrase vs.\ Whole)}}', *deltas(n1_diff)]),
        row(['Whole', 'Full', r'\multicolumn{2}{c}{' + OFF + '}', OFF, *digits(no_lm('Bidirectional_Whole_noLM'))]),
        row(['Phrase', 'Full', r'\multicolumn{2}{c}{' + OFF + '}', OFF, *digits(no_lm('SymBiList_noLM'))]),
        row(['Phrase', 'Full', r'\multicolumn{2}{c}{' + OFF + '}', ON, *digits(master_scores('SymBiList_1.7B_no_ngrams'))]),
        r'\bottomrule\end{tabular*}',
        r'\end{table}',
    ])
    return '\n'.join(lines) + '\n'


def update_manuscript(path, data):
    text = path.read_text(encoding='utf-8')
    if r'\input{generated/ablations}' in text:
        (path.parent/'generated'/'ablations.tex').write_text(data, encoding='utf-8')
        return
    blocks = [m for m in re.finditer(r'\\begin\{table\}.*?\\end\{table\}', text, re.S)
              if r'\label{tab:ablation}' in m.group()]
    if len(blocks) != 1:
        raise ValueError('Expected one tab:ablation table in ' + str(path))
    match = blocks[0]
    updated = text[:match.start()] + data.rstrip() + text[match.end():]
    if updated != text:
        path.write_text(updated, encoding='utf-8')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', type=Path, required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output', type=Path)
    mode.add_argument('--update-manuscript', type=Path)
    args = ap.parse_args()
    data = render(args.results)
    if args.output:
        args.output.write_text(data, encoding='utf-8')
    else:
        update_manuscript(args.update_manuscript, data)
