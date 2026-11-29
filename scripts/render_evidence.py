"""Generate manuscript tables from frozen corpus scores, plus evidence-linked text macros."""
from pathlib import Path
import json, statistics, argparse
from render_table_v import render as render_ablations
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'results'; OUT=ROOT/'manuscript'/'generated'
def read(name): return json.loads((D/(name+'.json')).read_text())
def fmt(x):return f'{x:.3f}'
def pair(a,b,macro=True):
    prefix='macro_' if macro else ''
    return [v[prefix+m] for v in (a,b) for m in ('WER','CER')]
def row(name,vals,bold=(),signed=False):
    cells=[]
    for i,x in enumerate(vals):
        if signed:cells.append('$'+f'{x:+.3f}'+'$')
        else:cells.append((r'\textbf{'+fmt(x)+'}') if i in bold else fmt(x))
    return ' & '.join([name,*cells])+r'\\'
def tabstart(label,title,cols,gap=2):
    cols_tex='l'+'c'*(cols-1)
    return [r'\begin{table}[t]',r'\caption{'+title+r'}\label{tab:'+label+'}',r'\centering\footnotesize\renewcommand{\arraystretch}{0.92}\setlength{\tabcolsep}{'+str(gap)+'pt}',r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}'+cols_tex+r'@{}}\toprule']
def grp(n,label):return r'\multicolumn{'+str(n)+r'}{@{}l}{\emph{'+label+r'}}\\'
def cols4(label):
    return [r'\multirow{2}{*}{\textbf{'+label+r'}} & \multicolumn{2}{c}{\textbf{FLEURS-12}} & \multicolumn{2}{c}{\textbf{Kathbath}}\\',r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',r' & WER$\downarrow$ & CER$\downarrow$ & WER$\downarrow$ & CER$\downarrow$\\\midrule']
END=r'\bottomrule\end{tabular*}'
def main_table():
    v=read('v2_fleurs_kathbath_master'); hist=read('trackA_unified_sym05_master'); w=read('trackA_wcn_slot_lm')
    ext=read('fp_fleurs12_official_test')['systems']; ek=read('testunk_complete_table3')
    base=read('asr_rigor_upgrade')['unsupervised_block_mbr_char4'];sg='strengthening/experiments/segmental/'
    old=lambda k:pair(hist['FLEURS12_official_test'][k],hist['Kathbath_testunk'][k])
    canon=lambda k:pair(v['canonical_te'][k],v['canonical_kb'][k])
    l=tabstart('main',r'Two-source fusion: language-macro error rates (\%).',5)+cols4('Method')
    l += [grp(5,'Recognizers and text fusion'),
        row(r'OmniASR-CTC~\cite{omni2025}',old('OmniASR_greedy')),row(r'MMS-1B~\cite{pratap2024mms}',old('MMS_greedy')),
        row(r'Hystoc--ROVER~\cite{benes2024hystoc}',pair(ext['Hystoc_ROVER'],ek['Hystoc_ROVER'])),
        row(r'$N$-best e-ROVER~\cite{goel2004segmental}',pair(read(sg+'FLEURS12_test.scores'),read(sg+'Kathbath_testunk.scores'))),
        row(r'WCN voting + $n$-grams',pair(w['FLEURS12']['WCN_Voting_plus_LM'],w['Kathbath']['WCN_Voting_plus_LM'])),
        row('Block MBR + char LM',[base[scope]['Block_MBR_Char4_'+m] for scope in ('FLEURS12_test','Kathbath_test') for m in ('WER','CER')]),
        r'\midrule',grp(5,'Matched CPU comparison (one fixed fit)')]
    cp,cw=canon('nHGB'),canon('whole')
    l += [row('Bidirectional Whole',cw),row(r'\oursrow\SymBiList{} (ours)',cp,range(4)),row(r'\quad$\Delta$ vs.\ Whole (pp)',[x-y for x,y in zip(cp,cw)],signed=True)]
    gated=pair(v['crc']['refit']['te']['0.06'],v['crc']['refit']['kb']['0.06'])
    l += [row(r'\quad + CRC (0.06), historical refit',gated),r'\midrule',grp(5,'Generative correction and archived neural rescoring')]
    lora=read('trackA_fair_lora_ger_qwen17b'); eu=read('eurollm17_cross_family')
    l += [row('Qwen3-8B zero-shot GER',pair(read('p1_fleurs12_test_q8b'),read('rp1_qwen8b_kathbath')['Kathbath_testunk'])),
          row('Qwen3-1.7B LoRA GER',pair(lora['FLEURS12_official_test'],lora['Kathbath_testunk'])),
          row('Whole MBR + Qwen3-1.7B',old('ZeroTrain_WholeMBR_1.7B')),row('Phrase MBR + Qwen3-1.7B',old('ZeroTrain_PhraseMBR_1.7B'))]
    for title,k in [('Whole + EuroLLM-1.7B','Whole_Listwise_EuroLLM_plus_ngrams'),('Strict phrase + EuroLLM-1.7B','SymBiList_EuroLLM')]:
        l.append(row(title,pair(eu['FLEURS12_test'][k],eu['Kathbath_test'][k])))
    l += [row('Bidirectional Whole + Qwen3-1.7B',old('Whole_Sym_1.7B_plus_ngrams')),row('Strict phrase + Qwen3-1.7B',old('SymBiList_1.7B_full')),r'\midrule',grp(5,'Reference oracles (strict partition)'),
        row('Whole oracle',pair(ext['Oracle_H_whole'],ek['Oracle_Whole'])),row('Phrase oracle',pair(ext['Oracle_H_agree'],ek['Oracle_Agree'])),END,
        r'\par\smallskip\raggedright\footnotesize Whole shares first-pass block scores with Phrase. The CRC row applies its threshold after a full-data refit; Fig.~\ref{fig:mechanism}c uses a separately trained and calibrated model. Neural phrase rows use cached strict boundaries.',r'\end{table}']
    return l
def cv_table():
    z=read('cv26_7unseen_strict')['z1_zero_shot']; h=read('trackA_cv26_fair_table2')['speaker_grouped_3seed'];v=read('v2_cv26_master')['summary']
    def two(k,d):return [d[k]['WER'],d[k]['CER']]
    l=tabstart('cv26',r'CV26-7: zero-shot transfer and target-adapted fusion. Adapted rows average three grouped five-fold evaluations (\%).',3)+[r'\textbf{Method} & \textbf{WER$\downarrow$} & \textbf{CER$\downarrow$}\\\midrule',grp(3,'Zero-shot transfer (no target labels or target $n$-grams)')]
    for name,key in [('OmniASR-CTC','OmniASR_CTC'),('Whisper-AED','Whisper_AED'),('Qwen3-8B GER','Qwen3_8B_GER'),('Omni-anchored Whole','Whole_Z1_CPU'),(r'\SymBiList{}','SymBiList_Z1')]:
        l.append(row(name,two(key,z)))
    l += [r'\midrule',grp(3,'Target adaptation: CPU'),row('Unweighted bidirectional Whole',two('Whole_CPU',h)),row('Unweighted phrase',two('SymBiList_CPU',h))]
    for budget,suf in [('CPU',''),('17B',' + 1.7B')]:
        if suf:l += [r'\midrule',grp(3,'Target adaptation: Qwen3-1.7B'),row('Unweighted bidirectional Whole',two('Whole_Sym_Qwen17B_plus_ngrams',h))]
        for label,key in [('Rel. dedicated Whole','Rel_DedWhole_'),('Rel. bidirectional Whole','Rel_MatchedWhole_'),(r'\oursrow Rel. \SymBiList{} (ours)','Rel_SymBiList_')]:
            l.append(row(label,two(key+budget,v),(0,) if 'ours' in label else ()))
        ci=read('v2_cv26_master')['paired_ci_mapsswe'][budget+'_RelSym_vs_RelMatchedWhole']['bootstrap']
        l.append(row(r'\quad$\Delta$ vs.\ rel. bidir. Whole (pp)',[ci['delta_WER_pp'],ci['delta_CER_pp']],signed=True))
    return l+[END,r'\end{table}']
def three_table():
    v=read('solid_enhancement_checks')['E1_3way_fair_bidirectional_whole']['modes']
    def pick(mode,key):return pair(v[mode]['FLEURS_'+key],v[mode]['Kathbath_'+key],False)
    q=pick('quorum_2of3','SymBiList'); w=pick('quorum_2of3','Whole_Bidirectional'); soft=[read(x)['modes']['mass_soft']['SymBiList'] for x in ('cscwd_3way_fleurs12_test','fp_3way_kathbath_test')]
    return tabstart('threeway',r'Three-source fusion with OmniASR, MMS and Whisper (\%). Bold compares Whole and the three discrete agreement rules.',5)+cols4('Method')+[row('Bidirectional Whole',w),row('3/3 unanimity',pick('strict_3of3','SymBiList')),row('2/3 majority, hard lock',pick('quorum_hard_lock','SymBiList'),(3,)),row(r'\oursrow 2/3 majority, selectable',q,(0,1,2)),row(r'\quad$\Delta$ vs.\ Whole (pp)',[a-b for a,b in zip(q,w)],signed=True),r'\midrule',row(r'Mass-soft, $\tau{=}0.65$ (separate fit)',pair(*soft,False)),END,r'\end{table}']
def macros():
    # Pair the three exact fits before summarizing, without rounding inputs.
    seed=read('v2_fleurs_kathbath_master')['seed3_official']
    names={}
    for k,scope in [('Fl','te'),('Kb','kb')]:
        for i,m in enumerate(['Wer','Cer']):
            delta=[a[i]-w[i] for a,w in zip(seed['nHGB'][scope+'_seeds'],seed['whole'][scope+'_seeds'])]
            names[k+'Whole'+m]=f'{statistics.mean(delta):+.3f}'+r'\mathbin{\pm}'+f'{statistics.stdev(delta):.3f}'
    return [r'\newcommand{\\'.replace('\\\\','\\')+k+'}{'+v+'}' for k,v in names.items()]
def files():
    return {**{name+'.tex':'\n'.join(fn())+'\n' for name,fn in [('main-table',main_table),('cv-table',cv_table),('three-table',three_table),('numbers',macros)]},'ablations.tex':render_ablations(D)}
def run(check=False):
    OUT.mkdir(exist_ok=True)
    for name,content in files().items():
        p=OUT/name
        if check:
            if p.read_text()!=content: raise ValueError('Result-to-table mismatch: '+name)
        elif not p.exists() or p.read_text()!=content:p.write_text(content)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');run(parser.parse_args().check)
