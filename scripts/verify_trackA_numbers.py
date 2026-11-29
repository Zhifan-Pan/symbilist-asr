"""Verify the paper's regenerated tables and selected scientific statements against their bound inputs."""
from pathlib import Path
import hashlib
from render_evidence import read,run as tables,ROOT
t=(ROOT/'manuscript/main.tex').read_text()
def has(s):
    assert s in t, 'Missing expected manuscript statement: '+str(s)
def ci(x):return '['+','.join(f'{y:+.3f}' if y>=0 else f'{y:.3f}' for y in x)+']'
def main():
    tables(check=True)
    for n in ('main-table','cv-table','three-table','ablations','numbers'):
        has(r'\input{generated/'+n+'}')
    k='strengthening/'
    v=read('v2_fleurs_kathbath_master')
    for s in ('te','kb'):
        a,w=v['seed3_official']['nHGB'][s+'_seeds'],v['seed3_official']['whole'][s+'_seeds']
        assert len(a)==len(w)==3 and all(x[i]<y[i] for x,y in zip(a,w) for i in [0,1])
    f=read(k+'experiments/fixed_l3/fixed_l3_scores')['summary']
    for ds in f:
        for m in f[ds]:
            x=f[ds][m]['adaptive_minus_fixed_pp'];has(f"{x['mean']:+.3f}"+r'\pm'+f"{x['sample_sd']:.3f}")
    a=read(k+'experiments/calibration/official_summaries')
    for obj in a.values():
        for key in ('raw_recording_harm_rate','deployed_recording_harm_rate'):has(f'{100*obj[key]:.2f}'+r'\%')
        has(f"{obj['metrics']['deployed']['macro_WER']-obj['metrics']['phrase']['macro_WER']:.3f}")
        counts=obj['recording_counts']
        for word in ('harms','repairs'):
            has(f"{counts['raw_'+word]-counts[word]:,}")
        has(f"{counts['true_gate_deferrals']:,}");has(f"{counts['changed_raw']:,}")
    has(f"{read(k+'experiments/calibration/CALIBRATION_SEAL')['lambda_hat']:.5f}")
    for ds,obj in read(k+'stats/segmental_contrasts').items():
        out=obj['inference'];has(ci(out['WER97.5_Bonf2']));has(f"{abs(out['WER_delta']):.3f}")
    whole=read(k+'stats/canonical_replay/results')['scores'];p=whole['te']['verified_prompt_sensitivity']
    for m in ('WER','CER'):has(ci(p[m+'95']));has(f"{p[m+'_delta']:.3f}")
    for obj in whole.values():
        assert obj['original_global_SDI_and_denominators_exact'] and obj['original_per_language_wE_cE_exact_from_full_precision_rates_and_frozen_denominators']
    guard=read(k+'experiments/split_guard/results')['conditional_intervals']['all']
    for m in ('WER','CER'):has(ci(guard['macro_'+m+'_delta_CI95']))
    for kcv in ('CPU','17B'):
        out=read('v2_cv26_master')['paired_ci_mapsswe'][kcv+'_RelSym_vs_RelMatchedWhole']['bootstrap']
        has(ci(out['delta_WER_CI'])); assert out['delta_CER_CI'][0]<0<out['delta_CER_CI'][1]
    qual=read(k+'qualification')
    assert not qual['official_readout_this_revision'] and qual['prior_uid_overlap']==qual['recordings']==qual['prior_exact_audio_bytes_sha256_overlap']
    has(f"{qual['recordings']:,}"); assert 'MAPSSWE' not in t and 'split-conformal without refitting' not in t
    d=v['canonical_te'];counts=[d[method]['counts'] for method in ('nHGB','whole')]
    for key in ('wS','wI','wD'):has(format(abs(counts[0][key]-counts[1][key]),','))
    expected='eb46477e30eff5f316c74c198093f497fb7aea2e610e9eb7794820a74d85aad1'
    assert hashlib.sha256((ROOT/'manuscript/figures/symbilist_overview.pdf').read_bytes()).hexdigest()==expected
    print('Verified generated tables, bound intervals, central contrasts, exposure limits and Pixso PDF identity.')
if __name__=='__main__':main()
