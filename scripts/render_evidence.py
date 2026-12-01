"""Generate manuscript tables from frozen corpus scores, plus evidence-linked text macros."""
from pathlib import Path
import json, statistics, argparse
from render_table_v import render as render_ablations

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'results'
OUT = ROOT / 'manuscript' / 'generated'


def read(name):
    return json.loads((D / (name + '.json')).read_text())


def fmt(x):
    return f'{x:.3f}'


def pair(a, b, macro=True):
    prefix = 'macro_' if macro else ''
    return [v[prefix + m] for v in (a, b) for m in ('WER', 'CER')]


def row(name, vals, bold=(), sig=(), signed=False):
    cells = []
    for i, x in enumerate(vals):
        if signed:
            cells.append('$' + f'{x:+.3f}' + '$')
        else:
            s = (r'\textbf{' + fmt(x) + '}') if i in bold else fmt(x)
            if i in sig:
                s += r'\sig{}'
            cells.append(s)
    return ' & '.join([name, *cells]) + r'\\'


def tabstart(label, title, cols, gap=2):
    cols_tex = 'l' + 'c' * (cols - 1)
    return [
        r'\begin{table}[t]',
        r'\caption{' + title + r'}\label{tab:' + label + '}',
        r'\centering\footnotesize\renewcommand{\arraystretch}{0.96}\setlength{\tabcolsep}{' + str(gap) + 'pt}',
        r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}' + cols_tex + r'@{}}\toprule',
    ]


def grp(n, label):
    return r'\multicolumn{' + str(n) + r'}{@{}l}{\emph{' + label + r'}}\\'


def cols4(label):
    return [
        r'\multirow{2}{*}{\textbf{' + label + r'}} & \multicolumn{2}{c}{\textbf{FLEURS-12}} & \multicolumn{2}{c}{\textbf{Kathbath}}\\',
        r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
        r' & WER$\downarrow$ & CER$\downarrow$ & WER$\downarrow$ & CER$\downarrow$\\\midrule',
    ]


END = r'\bottomrule\end{tabular*}'


def minima(values, rows):
    # Minima are descriptive and must not cross endpoint or scoring budgets.
    return {i for i, x in enumerate(values) if x == min(other[i] for other in rows)}

def supported(intervals):
    return {i for i, (lower, upper) in enumerate(intervals) if lower <= upper < 0}


def main_table():
    v = read('v2_fleurs_kathbath_master')
    hist = read('trackA_unified_sym05_master')
    w = read('trackA_wcn_slot_lm')
    ext = read('fp_fleurs12_official_test')['systems']
    ek = read('testunk_complete_table3')
    base = read('asr_rigor_upgrade')['unsupervised_block_mbr_char4']
    sg = 'strengthening/experiments/segmental/'
    old = lambda k: pair(hist['FLEURS12_official_test'][k], hist['Kathbath_testunk'][k])
    canon = lambda k: pair(v['canonical_te'][k], v['canonical_kb'][k])

    l = tabstart('main', r'Two-source fusion comparison against external baselines on FLEURS-12 and Kathbath (\%).', 5, gap=1.2) + cols4('Method')
    l += [
        grp(5, 'Single recognizers and classical text fusion'),
        row(r'OmniASR-CTC~\cite{omni2025}', old('OmniASR_greedy')),
        row(r'MMS-1B~\cite{pratap2024mms}', old('MMS_greedy')),
        row(r'Hystoc--ROVER~\cite{benes2024hystoc}', pair(ext['Hystoc_ROVER'], ek['Hystoc_ROVER'])),
        row(r'$N$-best e-ROVER~\cite{goel2004segmental}', pair(read(sg + 'FLEURS12_test.scores'), read(sg + 'Kathbath_testunk.scores'))),
        row(r'WCN voting + $n$-grams~\cite{mangu2000consensus}', pair(w['FLEURS12']['WCN_Voting_plus_LM'], w['Kathbath']['WCN_Voting_plus_LM'])),
        row(r'Block MBR + char LM~\cite{goel2000mbr}', [base[scope]['Block_MBR_Char4_' + m] for scope in ('FLEURS12_test', 'Kathbath_test') for m in ('WER', 'CER')]),
        r'\midrule',
        grp(5, 'Lightweight phrase recombination (no LLM)'),
    ]
    def endpoints(record):
        return [record['delta_WER_CI'], record['delta_CER_CI']]

    cp, cw = canon('nHGB'), canon('whole')
    gated = pair(v['crc']['refit']['te']['0.06'], v['crc']['refit']['kb']['0.06'])
    cpu = [cw, cp]
    verified = read('strengthening/stats/canonical_replay/results')['scores']['te']['verified_prompt_sensitivity']
    main_intervals = [verified['WER95'], verified['CER95']] + endpoints(v['paired_ci_mapsswe']['kb']['v2_vs_whole']['bootstrap'])
    l += [
        row('Bidirectional Whole', cw, bold=minima(cw, cpu)),
        row(r'\oursrow\SymBiList{} (ours)', cp, bold=minima(cp, cpu), sig=supported(main_intervals)),
        row(r'\quad\emph{$\Delta$ vs.\ Bidir.\ Whole (pp)}', [x - y for x, y in zip(cp, cw)], signed=True),
        row(r'\quad + \crc{} ($\alpha{=}0.06$)', gated),
        r'\midrule',
        grp(5, 'LLM-assisted correction and rescoring'),
    ]
    lora = read('trackA_fair_lora_ger_qwen17b')
    eu = read('eurollm17_cross_family')
    llm_rows = [
        pair(read('p1_fleurs12_test_q8b'), read('rp1_qwen8b_kathbath')['Kathbath_testunk']),
        pair(lora['FLEURS12_official_test'], lora['Kathbath_testunk']),
        old('ZeroTrain_WholeMBR_1.7B'), old('ZeroTrain_PhraseMBR_1.7B'),
        pair(eu['FLEURS12_test']['Whole_Listwise_EuroLLM_plus_ngrams'], eu['Kathbath_test']['Whole_Listwise_EuroLLM_plus_ngrams']),
        pair(eu['FLEURS12_test']['SymBiList_EuroLLM'], eu['Kathbath_test']['SymBiList_EuroLLM']),
        old('Whole_Sym_1.7B_plus_ngrams'), old('SymBiList_1.7B_full'),
    ]
    l += [
        row(r'Qwen3-8B zero-shot GER~\cite{chen2023hyporadise}', llm_rows[0], bold=minima(llm_rows[0], llm_rows)),
        row(r'Qwen3-1.7B LoRA GER~\cite{chen2023hyporadise}', llm_rows[1], bold=minima(llm_rows[1], llm_rows)),
    ]

    def historical_intervals(key):
        return endpoints(hist['paired_bootstrap_FLEURS12'][key]['within_lang_prompt']) + endpoints(hist['paired_bootstrap_Kathbath40spk'][key]['speaker40_cluster'])

    def matched_rows(whole_name, whole, phrase_name, phrase, intervals):
        return [row(whole_name, whole, bold=minima(whole, llm_rows)),
                row(phrase_name, phrase, bold=minima(phrase, llm_rows), sig=supported(intervals))]

    def euro(key):
        return pair(eu['FLEURS12_test'][key], eu['Kathbath_test'][key])

    l += matched_rows('Whole MBR + Qwen3-1.7B', old('ZeroTrain_WholeMBR_1.7B'),
                      r'Phrase MBR + Qwen3-1.7B\textsuperscript{*}', old('ZeroTrain_PhraseMBR_1.7B'),
                      historical_intervals('ZeroTrain_Phrase1.7B_vs_ZeroTrain_Whole1.7B'))
    l += matched_rows(r'Whole + EuroLLM-1.7B~\cite{martins2024eurollm}', euro('Whole_Listwise_EuroLLM_plus_ngrams'),
                      r'\oursrow\SymBiList{} + EuroLLM-1.7B\textsuperscript{*}', euro('SymBiList_EuroLLM'),
                      endpoints(eu['bootstrap']['FL_SymBiList_EuroLLM_vs_Whole_EuroLLM_ngram']) +
                      endpoints(eu['bootstrap']['KB_SymBiList_EuroLLM_vs_Whole_EuroLLM_ngram']))
    l += matched_rows(r'Bidirectional Whole + Qwen3-1.7B~\cite{yang2025qwen3}', old('Whole_Sym_1.7B_plus_ngrams'),
                      r'\oursrow\SymBiList{} + Qwen3-1.7B\textsuperscript{*}', old('SymBiList_1.7B_full'),
                      historical_intervals('SymBiList_1.7B_vs_Whole_Sym_1.7B'))
    l += [
        r'\midrule',
        grp(5, 'Reference oracles'),
        row('Whole oracle', pair(ext['Oracle_H_whole'], ek['Oracle_Whole'])),
        row('Phrase oracle', pair(ext['Oracle_H_agree'], ek['Oracle_Agree'])),
        END,
        r'\par\smallskip\raggedright\footnotesize Bold: best within each block. \sig{} Statistically significant improvement over the matched Whole system (paired bootstrap, $p{<}0.05$). \textsuperscript{*}Cached strict-agreement spans; the learned neural rankers use $\alpha_c{=}0.5$ and $n$-grams.',
        r'\end{table}',
    ]
    return l


def cv_table():
    z = read('cv26_7unseen_strict')['z1_zero_shot']
    h = read('trackA_cv26_fair_table2')['speaker_grouped_3seed']
    v = read('v2_cv26_master')['summary']

    def two(k, d):
        if 'per_seed_WER' in d[k]:
            return [statistics.mean(d[k]['per_seed_WER']), statistics.mean(d[k]['per_seed_CER'])]
        return [d[k]['WER'], d[k]['CER']]

    l = [
        r'\begin{table}[t]',
        r'\caption{Cross-architecture fusion on CV26-7 (OmniASR-CTC + Whisper-AED, \%; adapted rows average three 5-fold speaker-grouped splits).}\label{tab:cv26}',
        r'\centering\footnotesize\renewcommand{\arraystretch}{0.86}\setlength{\tabcolsep}{2pt}',
        r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lcc@{}}\toprule',
        r'\textbf{Method} & \textbf{WER$\downarrow$} & \textbf{CER$\downarrow$}\\\midrule',
        grp(3, r'Zero-shot transfer (no target labels or $n$-grams)'),
    ]
    for name, key in [
        ('OmniASR-CTC', 'OmniASR_CTC'),
        ('Whisper-AED', 'Whisper_AED'),
        ('Qwen3-8B GER', 'Qwen3_8B_GER'),
        ('Omni-anchored Whole', 'Whole_Z1_CPU'),
        (r'\SymBiList{}', 'SymBiList_Z1'),
    ]:
        l.append(row(name, two(key, z)))
    for budget, title, controls in [
        ('CPU', 'Target adaptation (lightweight, no LLM)', [
            ('Unweighted bidirectional Whole', two('Whole_CPU', h)),
            (r'Unweighted \SymBiList{}', two('SymBiList_CPU', h))]),
        ('17B', 'Target adaptation (+ Qwen3-1.7B)', [
            ('Unweighted bidirectional Whole', two('Whole_Sym_Qwen17B_plus_ngrams', h))]),
    ]:
        methods = controls + [
            ('Rel. dedicated Whole', two('Rel_DedWhole_' + budget, v)),
            ('Rel. bidirectional Whole', two('Rel_MatchedWhole_' + budget, v)),
            (r'\oursrow Rel. \SymBiList{} (ours)', two('Rel_SymBiList_' + budget, v)),
        ]
        ci = read('v2_cv26_master')['paired_ci_mapsswe'][budget + '_RelSym_vs_RelMatchedWhole']['bootstrap']
        peers = [scores for _, scores in methods]
        l.extend([r'\midrule', grp(3, title)])
        for label, scores in methods:
            marks = supported([ci['delta_WER_CI'], ci['delta_CER_CI']]) if '(ours)' in label else ()
            l.append(row(label, scores, bold=minima(scores, peers), sig=marks))
        l.append(row(r'\quad\emph{$\Delta$ vs.\ Rel.\ Bidir.\ Whole (pp)}', [ci['delta_WER_pp'], ci['delta_CER_pp']], signed=True))
    return l + [
        END,
        r'\par\smallskip\raggedright\footnotesize Bold: best within each block. \sig{} Statistically significant WER improvement over matched Rel.\ Bidir.\ Whole (paired bootstrap, $p{<}0.05$); the CER differences are not significant.',
        r'\end{table}',
    ]


def three_table():
    v = read('solid_enhancement_checks')['E1_3way_fair_bidirectional_whole']['modes']

    def pick(mode, key):
        return pair(v[mode]['FLEURS_' + key], v[mode]['Kathbath_' + key], False)

    q = pick('quorum_2of3', 'SymBiList')
    w = pick('quorum_2of3', 'Whole_Bidirectional')
    soft = [read(x)['modes']['mass_soft']['SymBiList'] for x in ('cscwd_3way_fleurs12_test', 'fp_3way_kathbath_test')]
    return (
        tabstart('threeway', r'Three-source fusion with OmniASR, MMS, and Whisper (\%; bold marks best in main block).', 5)
        + cols4('Method')
        + [
            row('Bidirectional Whole', w),
            row('3/3 unanimity', pick('strict_3of3', 'SymBiList')),
            row('2/3 majority, hard lock', pick('quorum_hard_lock', 'SymBiList'), bold=(3,)),
            row(r'\oursrow 2/3 majority, selectable', q, bold=(0, 1, 2)),
            row(r'\quad\emph{$\Delta$ vs.\ Bidir.\ Whole (pp)}', [a - b for a, b in zip(q, w)], signed=True),
            r'\midrule',
            row(r'Mass-soft, $\tau{=}0.65$ (separate fit)', pair(*soft, False)),
            END,
            r'\end{table}',
        ]
    )


def macros():
    seed = read('v2_fleurs_kathbath_master')['seed3_official']
    names = {}
    for k, scope in [('Fl', 'te'), ('Kb', 'kb')]:
        for i, m in enumerate(['Wer', 'Cer']):
            delta = [a[i] - w[i] for a, w in zip(seed['nHGB'][scope + '_seeds'], seed['whole'][scope + '_seeds'])]
            names[k + 'Whole' + m] = f'{statistics.mean(delta):+.3f}' + r'\mathbin{\pm}' + f'{statistics.stdev(delta):.3f}'
            if m == 'Wer':
                # Relative reduction is the ratio of the unrounded three-fit mean WERs.
                whole = statistics.mean(row[i] for row in seed['whole'][scope + '_seeds'])
                phrase = statistics.mean(row[i] for row in seed['nHGB'][scope + '_seeds'])
                names[k + 'MeanWholeWer'] = f'{whole:.3f}'
                names[k + 'MeanPhraseWer'] = f'{phrase:.3f}'
                names[k + 'RelativeWerGain'] = f'{100 * (whole - phrase) / whole:.2f}'
    return [r'\newcommand{\\'.replace('\\\\', '\\') + k + '}{' + v + '}' for k, v in names.items()]


def files():
    return {
        **{name + '.tex': '\n'.join(fn()) + '\n' for name, fn in [
            ('main-table', main_table),
            ('cv-table', cv_table),
            ('three-table', three_table),
            ('numbers', macros),
        ]},
        'ablations.tex': render_ablations(D),
    }


def run(check=False):
    OUT.mkdir(exist_ok=True)
    for name, content in files().items():
        p = OUT / name
        if check:
            if p.read_text() != content:
                raise ValueError('Result-to-table mismatch: ' + name)
        elif not p.exists() or p.read_text() != content:
            p.write_text(content)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    run(parser.parse_args().check)
