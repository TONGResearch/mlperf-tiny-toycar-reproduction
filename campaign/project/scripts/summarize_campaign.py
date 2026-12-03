"""Validate and summarize the frozen three-seed Mac-only campaign."""
import argparse,csv,json,math,os
from pathlib import Path
import time
import numpy as np
from streaming_core import atomic_json,sha256_file
from metrics_core import auc_and_standardized_pauc

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run-id',required=True)
args=parser.parse_args()
if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):raise ValueError('Unsafe run ID.')
root=Path(__file__).resolve().parents[1]
run=root/'runs'/args.run_id;run.mkdir(parents=True,exist_ok=False)
spec=json.loads((root/'environment/protocol-followup-statistics-v1.json').read_text())
atomic_json(run/'analysis_protocol.json',{**spec,'script_sha256':sha256_file(__file__)})
seeds=spec['training_seeds'];noise_seeds=spec['noise_seeds'];calibration_seeds=spec['calibration_seeds']
conditions=spec['main_conditions'];variants=['fp32','int8'];ids=['01','02','03','04'];cohorts=ids+['macro']
manifest=json.loads((root/'data/development_test_manifest.json').read_text())
test={Path(x['file_path']).name:x for x in manifest}
keys={machine:sorted(k for k,x in test.items() if x['machine_id']==machine) for machine in ids}
positions={key:(ids.index(machine),i) for machine in ids for i,key in enumerate(keys[machine])}
labels=[np.array([int(test[k]['label']) for k in keys[machine]]) for machine in ids]
scores=[np.full((3,2,7,len(keys[machine])),np.nan) for machine in ids]
catalog=[];seen=set();total=0;waveforms={};fixed_calibration={};metric_checks=[]


def record_run(name,kind):
    path=root/'runs'/name
    metadata=json.loads((path/'metadata.json').read_text())
    assert metadata['status']=='completed' and metadata['n_failed']==0
    protocol=json.loads((path/'protocol.json').read_text())
    assert protocol['integer_interface_protocol']=='runtime_quantize_v2'
    payload=list(csv.DictReader((path/'predictions.csv').open()))
    assert len(payload)==metadata.get('expected_predictions',len(payload))
    catalog.append({'run_id':name,'kind':kind,'n_predictions':len(payload),
                    'predictions_sha256':sha256_file(path/'predictions.csv'),
                    'protocol_sha256':sha256_file(path/'protocol.json'),
                    'model_sha256':protocol['model_sha256']})
    return path,protocol,payload


for ti,seed in enumerate(seeds):
    training=f'20261125_mac-a_full_train_s{seed}_'+('03' if seed==17 else '01')
    progress=json.loads((root/'runs'/training/'progress.json').read_text())
    assert progress['status']=='completed' and progress['epochs_completed']==100
    assert [x['epoch'] for x in progress['history']]==list(range(1,101))
    assert progress['history'][-1]['optimizer_iterations']==241200
    assert sha256_file(root/'runs'/training/progress['model_file'])==progress['model_sha256']
    for ni,noise in enumerate(noise_seeds):
        revision='02' if seed==17 else '01'
        name=f'20261125_mac-a_paired_noise_s{seed}_{revision}' if ni==0 else f'20261125_mac-a_paired_noise_s{seed}_n{noise}_{revision}'
        path,protocol,payload=record_run(name,'main')
        assert protocol['noise_seed']==noise and protocol['source_model_sha256']==progress['model_sha256']
        assert protocol['integer_interface_protocol']=='runtime_quantize_v2'
        for row in payload:
            identity=row['recording_id'];truth=test[identity]
            assert int(row['train_seed'])==seed and row['status']=='ok'
            assert row['source_sha256']==truth['sha256'] and int(row['label'])==truth['label']
            mi,ri=positions[identity];v=variants.index(row['model_variant']);condition=row['condition']
            k=0 if condition=='original' else 1+ni*2+(0 if condition=='extra_awgn_20db' else 1)
            if condition=='original':assert ni==0
            else:assert condition in conditions[1:]
            key=(ti,v,k,identity);assert key not in seen;seen.add(key)
            value=float(row['anomaly_score']);assert math.isfinite(value)
            scores[mi][ti,v,k,ri]=value;total+=1
        for row in csv.DictReader((path/'noise_audit.csv').open()):
            k=(0 if row['condition']=='original' else noise,row['condition'],row['recording_id'])
            digest=row['waveform_float32_sha256']
            if k in waveforms:assert waveforms[k]==digest
            else:waveforms[k]=digest
        metric_checks.append((seed,noise,json.loads((path/'metrics.json').read_text())))
    for calibration in calibration_seeds:
        conversion=f'20261125_mac-a_paired_conversion_s{seed}_01' if calibration==calibration_seeds[0] else f'20261125_mac-a_paired_conversion_s{seed}_c{calibration}_01'
        path=root/'runs'/conversion
        digest=sha256_file(path/'calibration_manifest.json')
        if calibration in fixed_calibration:assert fixed_calibration[calibration]==digest
        else:fixed_calibration[calibration]=digest
assert total==spec['required_main_predictions'] and all(np.isfinite(x).all() for x in scores)
for condition in conditions[1:]:
    for identity in test:
        assert len({waveforms[n,condition,identity] for n in noise_seeds})==3, 'Duplicated noise realizations.'


def auc_pauc(y,s):
    order=np.argsort(-s,kind='stable');distinct=np.r_[np.flatnonzero(np.diff(s[order])),len(s)-1]
    tp=np.cumsum(y[order])[distinct];fp=1+distinct-tp
    tpr=np.r_[0.,tp/y.sum()];fpr=np.r_[0.,fp/(len(y)-y.sum())]
    stop=np.searchsorted(fpr,.1,side='right')
    end=np.interp(.1,fpr[stop-1:stop+1],tpr[stop-1:stop+1])
    partial=np.trapz(np.r_[tpr[:stop],end],np.r_[fpr[:stop],.1])
    return np.array([np.trapz(tpr,fpr),.5*(1+(partial-.005)/.095)])


point=np.empty((3,2,7,5,2))
for mi,(y,s) in enumerate(zip(labels,scores)):
    for ti in range(3):
        for v in range(2):
            for k in range(7):
                value=auc_pauc(y,s[ti,v,k]);point[ti,v,k,mi]=value
                np.testing.assert_allclose(value,auc_and_standardized_pauc(y.tolist(),s[ti,v,k].tolist()),atol=1e-12,rtol=0)
point[:,:,:,4]=point[:,:,:,:4].mean(axis=3)
for seed,noise,metrics in metric_checks:
    ti=seeds.index(seed);ni=noise_seeds.index(noise)
    for row in metrics:
        k=0 if row['condition']=='original' else 1+ni*2+conditions[1:].index(row['condition'])
        np.testing.assert_allclose(point[ti,variants.index(row['model_variant']),k,cohorts.index(row['machine_id'])],
            [row['roc_auc'],row['standardized_pauc_0_1']],atol=1e-12,rtol=0)


def collapse(array):
    # array is [training, variant, unique_condition, cohort, metric]. The
    # original condition has one observation, not three independent copies.
    return np.stack([array[:,:,0],array[:,:,[1,3,5]].mean(axis=2),array[:,:,[2,4,6]].mean(axis=2)],axis=2)


per_seed=collapse(point);mean=per_seed.mean(axis=0);sd=per_seed.std(axis=0,ddof=1)
detail=[];aggregate=[]
for ti,seed in enumerate(seeds):
    for v,variant in enumerate(variants):
        for ci,condition in enumerate(conditions):
            for mi,machine in enumerate(cohorts):
                detail.append(dict(training_seed=seed,model_variant=variant,condition=condition,machine_id=machine,
                    roc_auc=float(per_seed[ti,v,ci,mi,0]),standardized_pauc_0_1=float(per_seed[ti,v,ci,mi,1]),
                    n_noise_seeds=1 if ci==0 else 3))
for v,variant in enumerate(variants):
    for ci,condition in enumerate(conditions):
        for mi,machine in enumerate(cohorts):
            aggregate.append(dict(model_variant=variant,condition=condition,machine_id=machine,
                mean_roc_auc=float(mean[v,ci,mi,0]),sd_across_training_seeds_roc_auc=float(sd[v,ci,mi,0]),
                mean_standardized_pauc_0_1=float(mean[v,ci,mi,1]),sd_across_training_seeds_pauc=float(sd[v,ci,mi,1]),n_training_seeds=3))


def write_csv(name,rows):
    with (run/name).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


write_csv('per_training_seed.csv',detail);write_csv('aggregate_metrics.csv',aggregate)
atomic_json(run/'aggregate_metrics.json',aggregate)
raw=[]
for ti,seed in enumerate(seeds):
    for v,variant in enumerate(variants):
        for k in range(7):
            for mi,machine in enumerate(cohorts):
                raw.append(dict(training_seed=seed,model_variant=variant,condition='original' if k==0 else conditions[1+(k-1)%2],
                    noise_seed='' if k==0 else noise_seeds[(k-1)//2],machine_id=machine,
                    roc_auc=float(point[ti,v,k,mi,0]),standardized_pauc_0_1=float(point[ti,v,k,mi,1])))
write_csv('all_seed_condition_metrics.csv',raw)
# Original-condition calibration sensitivity; the preselected main calibration
# remains unchanged irrespective of these results.
calibration_rows=[]
for ti,seed in enumerate(seeds):
    for calibration in calibration_seeds:
        if calibration==calibration_seeds[0]:
            values=point[ti,1,0]
        else:
            revision='02' if seed==17 else '01'
            name=f'20261125_mac-a_calibration_sensitivity_s{seed}_c{calibration}_{revision}'
            path,protocol,payload=record_run(name,'calibration_sensitivity')
            assert len(payload)==2459 and len({x['recording_id'] for x in payload})==2459
            grouped={machine:[] for machine in ids}
            for row in payload:
                truth=test[row['recording_id']]
                assert row['model_variant']=='int8' and row['condition']=='original' and int(row['train_seed'])==seed
                assert row['source_sha256']==truth['sha256'] and int(row['label'])==truth['label']
                grouped[truth['machine_id']].append((int(row['label']),float(row['anomaly_score'])))
            values=[]
            for machine in ids:
                y,s=zip(*grouped[machine]);values.append(auc_pauc(np.array(y),np.array(s)))
            values=np.array(values+[np.mean(values,axis=0)])
            total+=len(payload)
        for mi,machine in enumerate(cohorts):
            calibration_rows.append(dict(training_seed=seed,calibration_seed=calibration,machine_id=machine,
                int8_roc_auc=float(values[mi,0]),int8_standardized_pauc_0_1=float(values[mi,1]),
                main_preselected_calibration=calibration==calibration_seeds[0]))
assert total==spec['total_predictions']
write_csv('calibration_sensitivity.csv',calibration_rows)
atomic_json(run/'campaign_index.json',{'runs':catalog,'main_predictions':103278,'calibration_sensitivity_predictions':14754,
    'total_predictions':total,'shared_waveform_hashes_verified_across_training_seeds':True,
    'same_fixed_calibration_samples_across_training_seeds':True,'calibration_manifest_sha256':fixed_calibration})
# Disclose the engineering revision's metric impact without reusing its old
# predictions in the final estimator.
revision_rows=[]
for item in catalog:
    if '_s17_' not in item['run_id']:continue
    new_name=item['run_id'];old_name=new_name.rsplit('_',1)[0]+'_01'
    old_metrics=json.loads((root/'runs'/old_name/'metrics.json').read_text())
    new_metrics=json.loads((root/'runs'/new_name/'metrics.json').read_text())
    for value in new_metrics:
        old=next(x for x in old_metrics if all(x[k]==value[k] for k in ['model_variant','condition','machine_id']))
        revision_rows.append(dict(new_run=new_name,old_run=old_name,model_variant=value['model_variant'],
            condition=value['condition'],machine_id=value['machine_id'],
            auc_native_minus_initial=value['roc_auc']-old['roc_auc'],
            pauc_native_minus_initial=value['standardized_pauc_0_1']-old['standardized_pauc_0_1']))
write_csv('integer_interface_revision_comparison.csv',revision_rows)
# Conditional recording bootstrap over every fixed model and perturbation.
n=spec['conditional_bootstrap']['n'];rng=np.random.default_rng(spec['conditional_bootstrap']['seed'])
boot=np.empty((n,2,3,5,2));started=time.perf_counter()
for repeat in range(n):
    sampled=np.empty_like(point)
    for mi,(y,s) in enumerate(zip(labels,scores)):
        negative=np.flatnonzero(y==0);positive=np.flatnonzero(y==1)
        index=np.r_[rng.choice(negative,len(negative),replace=True),rng.choice(positive,len(positive),replace=True)]
        ys=y[index]
        for ti in range(3):
            for v in range(2):
                for k in range(7):sampled[ti,v,k,mi]=auc_pauc(ys,s[ti,v,k,index])
    sampled[:,:,:,4]=sampled[:,:,:,:4].mean(axis=3)
    boot[repeat]=collapse(sampled).mean(axis=0)
    if (repeat+1)%100==0:print(json.dumps({'bootstrap_completed':repeat+1}),flush=True)
contrasts=[]


def contrast(name,condition,observed,resampled):
    bounds=np.percentile(resampled,[2.5,97.5],axis=0)
    for mi,machine in enumerate(cohorts):
        for m,metric in enumerate(['roc_auc','standardized_pauc_0_1']):
            contrasts.append(dict(contrast=name,condition=condition,machine_id=machine,metric=metric,
                estimate=float(observed[mi,m]),conditional_ci95_low=float(bounds[0,mi,m]),
                conditional_ci95_high=float(bounds[1,mi,m]),n_recording_bootstrap=n))


for ci,condition in enumerate(conditions):contrast('int8_minus_fp32',condition,mean[1,ci]-mean[0,ci],boot[:,1,ci]-boot[:,0,ci])
for v,variant in enumerate(variants):
    for ci in (1,2):contrast(variant+'_noise_minus_original',conditions[ci],mean[v,ci]-mean[v,0],boot[:,v,ci]-boot[:,v,0])
for ci in (1,2):contrast('noise_change_int8_minus_fp32',conditions[ci],
    (mean[1,ci]-mean[1,0])-(mean[0,ci]-mean[0,0]),(boot[:,1,ci]-boot[:,1,0])-(boot[:,0,ci]-boot[:,0,0]))
write_csv('paired_conditional_intervals.csv',contrasts)
os.environ['MPLCONFIGDIR']=str(root/'cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
colors=['#176d97','#d37529']
fig,axes=plt.subplots(1,3,figsize=(16,5.3))
for m,ax in enumerate(axes[:2]):
    for v,variant in enumerate(variants):
        for ti in range(3):ax.plot(range(3),per_seed[ti,v,:,4,m],color=colors[v],alpha=.22,lw=1)
        ax.errorbar(np.arange(3)+(v-.5)*.05,mean[v,:,4,m],yerr=sd[v,:,4,m],marker='o',color=colors[v],lw=2,capsize=4,label=variant.upper())
    lower=min(.45,float(per_seed[:,:,:,4,m].min())-.03,float((mean[:,:,4,m]-sd[:,:,4,m]).min())-.03)
    upper=max(1.,float((mean[:,:,4,m]+sd[:,:,4,m]).max())+.03)
    ax.set_xticks(range(3),['Original','Extra 20 dB','Extra 10 dB']);ax.set_ylim(max(0.,lower),upper)
    ax.set_ylabel(['Macro ROC AUC','Macro standardized pAUC @ 0.1'][m]);ax.grid(axis='y',alpha=.2);ax.axhline(.5,color='#999999',ls=':',lw=1)
axes[0].legend()
part=[next(x for x in contrasts if x['contrast']=='int8_minus_fp32' and x['condition']==c and x['machine_id']=='macro' and x['metric']=='roc_auc') for c in conditions]
values=np.array([x['estimate'] for x in part]);low=np.array([x['conditional_ci95_low'] for x in part]);high=np.array([x['conditional_ci95_high'] for x in part])
axes[2].errorbar(range(3),values,yerr=np.maximum(0,np.vstack([values-low,high-values])),fmt='o',color='#663c89',capsize=4)
axes[2].set_xticks(range(3),['Original','Extra 20 dB','Extra 10 dB']);axes[2].set_ylabel('INT8 minus FP32 macro AUC');axes[2].axhline(0,color='#999999',ls='--');axes[2].grid(axis='y',alpha=.2)
fig.suptitle('ToyCar: three training seeds and three added-noise realizations',fontsize=16)
fig.text(.5,.015,'Left/middle: mean +/- training-seed SD; thin lines: individual seeds | right: conditional paired recording-bootstrap 95% CIs',ha='center',fontsize=10)
fig.tight_layout(rect=[0,.055,1,.93]);fig.savefig(run/'campaign_results.png',dpi=180);fig.savefig(run/'campaign_results.svg');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11,4.7))
for m,metric in enumerate(['int8_roc_auc','int8_standardized_pauc_0_1']):
    for ci,calibration in enumerate(calibration_seeds):
        values=[next(x[metric] for x in calibration_rows if x['training_seed']==s and x['calibration_seed']==calibration and x['machine_id']=='macro') for s in seeds]
        axes[m].scatter(np.arange(3)+(ci-1)*.11,values,label=f'Calibration {ci+1}',s=45)
    axes[m].plot(range(3),point[:,0,0,4,m],marker='s',ls='--',color='#176d97',label='Paired FP32')
    axes[m].set_xticks(range(3),[f'Train seed {s}' for s in seeds]);axes[m].set_ylabel(['Original macro ROC AUC','Original macro standardized pAUC'][m]);axes[m].grid(axis='y',alpha=.2)
axes[0].legend(fontsize=9);fig.suptitle('Calibration-sample sensitivity: no best sample selected')
fig.tight_layout();fig.savefig(run/'calibration_sensitivity.png',dpi=180);plt.close(fig)
atomic_json(run/'summary.json',{'status':'completed','n_training_seeds':3,'n_noise_seeds':3,'n_calibration_seeds':3,
    'n_predictions':total,'n_failed':0,'macro_metrics':[x for x in aggregate if x['machine_id']=='macro'],
    'conditional_intervals':[x for x in contrasts if x['machine_id']=='macro' and x['contrast']=='int8_minus_fp32'],
    'bootstrap_seconds':time.perf_counter()-started,'all_sources_and_pairs_validated':True,
    'scope':'compatibility reproduction plus exploratory controlled perturbations; numerical-history limitations retained'})
print(json.dumps({'status':'completed','predictions':total,'macro_metrics':[x for x in aggregate if x['machine_id']=='macro']},indent=2))
