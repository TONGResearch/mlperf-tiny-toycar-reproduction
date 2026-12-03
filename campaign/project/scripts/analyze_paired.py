"""Exploratory paired, class-stratified recording bootstrap and figures."""
import argparse
import csv
import json
import os
from pathlib import Path
import time

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run-id',required=True)
args=parser.parse_args()
if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):
    raise ValueError('Unsafe run ID.')
root=Path(__file__).resolve().parents[1]
run=root/'runs'/args.run_id
metadata=json.loads((run/'metadata.json').read_text())
evaluation_protocol=json.loads((run/'protocol.json').read_text())
assert metadata['status']=='completed' and metadata['n_failed']==0
os.environ['MPLCONFIGDIR']=str(root/'cache/matplotlib')
import numpy as np
from sklearn.metrics import roc_auc_score
from streaming_core import atomic_json,sha256_file
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
protocol_path=root/'environment/protocol-paired-analysis-v1.json'
protocol=json.loads(protocol_path.read_text())
if (run/'bootstrap_differences.csv').exists():
    raise ValueError('Analysis output exists; preserve it.')
atomic_json(run/'analysis_protocol.json',{**protocol,'analysis_script_sha256':sha256_file(__file__),
    'source_protocol_sha256':sha256_file(protocol_path)})
rows=list(csv.DictReader((run/'predictions.csv').open()))
assert len(rows)==14754 and all(x['status']=='ok' for x in rows)
conditions=['original','extra_awgn_20db','extra_awgn_10db']
variants=['fp32','int8']
ids=['01','02','03','04']
data=[]
for machine in ids:
    part=[x for x in rows if x['machine_id']==machine]
    keys=sorted({x['recording_id'] for x in part})
    mapping={(x['model_variant'],x['condition'],x['recording_id']):x for x in part}
    assert len(mapping)==len(part)==len(keys)*6
    labels=np.array([int(mapping['fp32','original',key]['label']) for key in keys])
    for variant in variants:
        for condition in conditions:
            assert all(int(mapping[variant,condition,key]['label'])==labels[i] and
                mapping[variant,condition,key]['source_sha256']==mapping['fp32','original',key]['source_sha256'] for i,key in enumerate(keys))
    scores=np.array([[[float(mapping[v,c,key]['anomaly_score']) for key in keys]
                       for c in conditions] for v in variants])
    data.append((labels,scores))


def auc_pauc(labels,scores):
    order=np.argsort(-scores,kind='stable')
    sorted_scores=scores[order]
    distinct=np.r_[np.flatnonzero(np.diff(sorted_scores)),len(scores)-1]
    tp=np.cumsum(labels[order])[distinct]
    fp=1+distinct-tp
    tpr=np.r_[0.,tp/labels.sum()]
    fpr=np.r_[0.,fp/(len(labels)-labels.sum())]
    auc=np.trapz(tpr,fpr)
    stop=np.searchsorted(fpr,.1,side='right')
    end=np.interp(.1,fpr[stop-1:stop+1],tpr[stop-1:stop+1])
    partial=np.trapz(np.r_[tpr[:stop],end],np.r_[fpr[:stop],.1])
    return np.array([auc,.5*(1+(partial-.005)/.095)])


# Cross-check the vector metric against sklearn, including synthetic tied
# scores. Synthetic cases are validation fixtures, never reported as results.
check=np.random.default_rng(71)
for _ in range(100):
    y=np.r_[np.zeros(19,dtype=int),np.ones(17,dtype=int)]
    s=check.integers(0,10,len(y)).astype(float)
    np.testing.assert_allclose(auc_pauc(y,s),[roc_auc_score(y,s),roc_auc_score(y,s,max_fpr=.1)],atol=1e-12,rtol=0)
point=np.empty((5,2,3,2))
for machine,(y,scores) in enumerate(data):
    for v in range(2):
        for c in range(3):
            point[machine,v,c]=auc_pauc(y,scores[v,c])
            np.testing.assert_allclose(point[machine,v,c],[roc_auc_score(y,scores[v,c]),roc_auc_score(y,scores[v,c],max_fpr=.1)],atol=1e-12,rtol=0)
point[4]=point[:4].mean(axis=0)
n=protocol['bootstrap_replicates']
rng=np.random.default_rng(protocol['bootstrap_seed'])
boot=np.empty((n,5,2,3,2))
started=time.perf_counter()
for repeat in range(n):
    for machine,(y,scores) in enumerate(data):
        negative=np.flatnonzero(y==0);positive=np.flatnonzero(y==1)
        index=np.r_[rng.choice(negative,len(negative),replace=True),rng.choice(positive,len(positive),replace=True)]
        for v in range(2):
            for c in range(3):
                boot[repeat,machine,v,c]=auc_pauc(y[index],scores[v,c,index])
    boot[repeat,4]=boot[repeat,:4].mean(axis=0)
    if (repeat+1)%250==0: print(json.dumps({'bootstrap_completed':repeat+1}),flush=True)
contrasts=[]


def contrast(name,condition,observed,resampled):
    bounds=np.percentile(resampled,[2.5,97.5],axis=0)
    for i,machine in enumerate(ids+['macro']):
        for metric,key in enumerate(['roc_auc','standardized_pauc_0_1']):
            contrasts.append(dict(contrast=name,condition=condition,machine_id=machine,metric=key,
                estimate=float(observed[i,metric]),ci95_low=float(bounds[0,i,metric]),
                ci95_high=float(bounds[1,i,metric]),n_bootstrap=n))


for c,condition in enumerate(conditions):
    contrast('int8_minus_fp32',condition,point[:,1,c]-point[:,0,c],boot[:,:,1,c]-boot[:,:,0,c])
for v,variant in enumerate(variants):
    for c in (1,2):
        contrast(f'{variant}_noise_minus_original',conditions[c],point[:,v,c]-point[:,v,0],boot[:,:,v,c]-boot[:,:,v,0])
for c in (1,2):
    contrast('noise_change_int8_minus_fp32',conditions[c],
        (point[:,1,c]-point[:,1,0])-(point[:,0,c]-point[:,0,0]),
        (boot[:,:,1,c]-boot[:,:,1,0])-(boot[:,:,0,c]-boot[:,:,0,0]))
with (run/'bootstrap_differences.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(contrasts[0]));writer.writeheader();writer.writerows(contrasts)
absolute=[]
for i,machine in enumerate(ids+['macro']):
    for v,variant in enumerate(variants):
        for c,condition in enumerate(conditions):
            bounds=np.percentile(boot[:,i,v,c],[2.5,97.5],axis=0)
            absolute.append({'machine_id':machine,'model_variant':variant,'condition':condition,
                             'roc_auc':float(point[i,v,c,0]),'standardized_pauc_0_1':float(point[i,v,c,1]),
                             'ci95_auc':bounds[:,0].tolist(),'ci95_standardized_pauc':bounds[:,1].tolist()})
atomic_json(run/'absolute_metrics_with_ci.json',absolute)
saturation=[]
for machine in ids+['all_recordings']:
    for condition in conditions:
        part=[x for x in rows if x['model_variant']=='int8' and x['condition']==condition and
              (machine=='all_recordings' or x['machine_id']==machine)]
        total=sum(int(x['input_elements']) for x in part)
        metric='input_outside_grid' if 'input_outside_grid' in part[0] else 'input_clipped'
        clipped=sum(int(x[metric]) for x in part)
        boundary=sum(int(x['input_at_boundary']) for x in part)
        saturation.append({'machine_id':machine,'condition':condition,'n_input_elements':total,
                           'range_metric':metric,'n_outside_or_legacy_clipped':clipped,'outside_or_legacy_clipped_fraction':clipped/total,
                           'boundary_fraction':boundary/total})
atomic_json(run/'input_saturation.json',saturation)
noise=list(csv.DictReader((run/'noise_audit.csv').open()))
noise_summary=[]
for condition in conditions:
    part=[x for x in noise if x['condition']==condition]
    snr=[float(x['achieved_snr_db']) for x in part if x['achieved_snr_db']]
    noise_summary.append({'condition':condition,'n_recordings':len(part),
        'n_silent_unchanged':sum(x['silent_unchanged']=='True' for x in part),
        'achieved_snr_min_db':min(snr) if snr else None,'achieved_snr_max_db':max(snr) if snr else None,
        'max_waveform_peak_abs':max(float(x['peak_abs']) for x in part),
        'n_waveforms_outside_pcm_unit_range':sum(float(x['fraction_outside_pcm_unit_range'])>0 for x in part),
        'mean_fraction_outside_pcm_unit_range':float(np.mean([float(x['fraction_outside_pcm_unit_range']) for x in part])),
        'clipping_applied':False})
atomic_json(run/'noise_summary.json',noise_summary)
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(16,5.2))
colors=['#146b9b','#d27027']
for metric,ax in enumerate(axes[:2]):
    for v,variant in enumerate(variants):
        values=point[4,v,:,metric]
        bounds=np.percentile(boot[:,4,v,:,metric],[2.5,97.5],axis=0)
        ax.errorbar(np.arange(3)+(v-.5)*.05,values,yerr=np.maximum(0,np.vstack([values-bounds[0],bounds[1]-values])),
                    marker='o',color=colors[v],label=variant.upper(),capsize=4,lw=2)
    ax.set_xticks(range(3),['Original','Extra 20 dB','Extra 10 dB'])
    ax.set_ylabel(['Macro ROC AUC','Macro standardized pAUC @ 0.1'][metric])
    ax.set_ylim(.45,1.0);ax.grid(axis='y',alpha=.2);ax.axhline(.5,color='#999999',ls=':',lw=1)
axes[0].legend()
ax=axes[2]
part=[next(x for x in contrasts if x['contrast']=='int8_minus_fp32' and x['machine_id']=='macro' and
           x['metric']=='roc_auc' and x['condition']==condition) for condition in conditions]
estimate=np.array([x['estimate'] for x in part]);lo=np.array([x['ci95_low'] for x in part]);hi=np.array([x['ci95_high'] for x in part])
ax.errorbar(range(3),estimate,yerr=np.maximum(0,np.vstack([estimate-lo,hi-estimate])),fmt='o',color='#633f87',capsize=5)
ax.set_xticks(range(3),['Original','Extra 20 dB','Extra 10 dB']);ax.axhline(0,color='#999999',ls='--',lw=1)
ax.set_ylabel('Macro AUC difference: INT8 minus FP32');ax.grid(axis='y',alpha=.2)
fig.suptitle('ToyCar paired deployment graphs: original and extra Gaussian noise',fontsize=16)
gate_note='strict Keras float gate '+('passed' if evaluation_protocol['original_keras_strict_gate_passed'] else 'failed')
fig.text(.5,.015,'Exploratory | 1 training seed, 1 noise seed | paired recording bootstrap, 95% CIs | '+gate_note,ha='center',fontsize=10)
fig.tight_layout(rect=[0,.055,1,.93]);fig.savefig(run/'paired_noise_results.png',dpi=180);fig.savefig(run/'paired_noise_results.svg');plt.close(fig)
atomic_json(run/'analysis_summary.json',{'status':'completed','n_bootstrap':n,
    'macro_int8_minus_fp32':[x for x in contrasts if x['machine_id']=='macro' and x['contrast']=='int8_minus_fp32'],
    'runtime_seconds':time.perf_counter()-started,'metric_crosscheck':'passed_100_tied_fixtures_and_all_observed_IDs',
    'strict_gate_failure_preserved':True})
print(json.dumps([x for x in contrasts if x['machine_id']=='macro' and x['contrast']=='int8_minus_fp32'],indent=2))
