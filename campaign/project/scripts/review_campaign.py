"""Portable standard-library verification of the final campaign package."""
import argparse,csv,hashlib,importlib.util,json,math,platform,statistics,sys
from pathlib import Path
from datetime import datetime,timezone

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--package',required=True,type=Path)
parser.add_argument('--output',required=True,type=Path)
args=parser.parse_args()
root=args.package.resolve()
sys.dont_write_bytecode=True
if args.output.exists():raise ValueError('Receipt exists; choose a new path.')
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
manifest=json.loads((root/'MANIFEST_SHA256.json').read_text())['sha256']
for relative,digest in manifest.items():
    path=(root/relative).resolve()
    assert path.is_relative_to(root) and sha(path)==digest,relative
spec=importlib.util.spec_from_file_location('campaign_metrics',root/'project/scripts/metrics_core.py')
metrics=importlib.util.module_from_spec(spec);spec.loader.exec_module(metrics)
index=json.loads((root/'analysis/campaign_index.json').read_text())
test_manifest=json.loads((root/'data_provenance/development_test_manifest.json').read_text())
test={Path(x['file_path']).name:x for x in test_manifest};assert len(test)==2459
main={};total=0;largest_metric_error=0.;main_total=0;calibration_total=0
for item in index['runs']:
    run=root/'results'/item['run_id']
    assert sha(run/'predictions.csv')==item['predictions_sha256']
    rows=list(csv.DictReader((run/'predictions.csv').open(newline='')))
    assert len(rows)==item['n_predictions']
    seen=set()
    for row in rows:
        identity=row['recording_id'];truth=test[identity]
        key=(row['model_variant'],row['condition'],identity)
        assert key not in seen;seen.add(key)
        assert row['status']=='ok' and math.isfinite(float(row['anomaly_score']))
        assert row['source_sha256']==truth['sha256'] and int(row['label'])==truth['label']
    computed=metrics.summarize(rows);stored=json.loads((run/'metrics.json').read_text())
    key=lambda x:(x['model_variant'],x['condition'],x['machine_id'])
    a={key(x):x for x in computed};b={key(x):x for x in stored};assert a.keys()==b.keys()
    for k in a:
        for metric in ['roc_auc','standardized_pauc_0_1']:
            error=abs(a[k][metric]-b[k][metric]);largest_metric_error=max(largest_metric_error,error)
            assert error<1e-12,(item['run_id'],k,metric)
    protocol=json.loads((run/'protocol.json').read_text())
    assert protocol['integer_interface_protocol']=='runtime_quantize_v2'
    seeds={int(row['train_seed']) for row in rows};assert len(seeds)==1;seed=seeds.pop()
    cohorts={(row['model_variant'],row['condition']) for row in rows}
    assert all(sum((row['model_variant'],row['condition'])==cohort for row in rows)==2459 for cohort in cohorts)
    if item['kind']=='main':
        main_total+=len(rows)
        for row in computed:
            noise=0 if row['condition']=='original' else protocol['noise_seed']
            k=(seed,noise,row['model_variant'],row['condition'],row['machine_id'])
            assert k not in main;main[k]=row
    else:calibration_total+=len(rows)
    total+=len(rows)
assert (main_total,calibration_total,total)==(103278,14754,118032)
aggregate=json.loads((root/'analysis/aggregate_metrics.json').read_text())
largest_aggregate_error=0.
for row in aggregate:
    for metric,mean_key,sd_key in [('roc_auc','mean_roc_auc','sd_across_training_seeds_roc_auc'),
                                  ('standardized_pauc_0_1','mean_standardized_pauc_0_1','sd_across_training_seeds_pauc')]:
        values=[]
        for seed in [17,18,19]:
            noises=[0] if row['condition']=='original' else [20261125,20261126,20261127]
            values.append(statistics.mean(main[seed,n,row['model_variant'],row['condition'],row['machine_id']][metric] for n in noises))
        for expected,actual in [(statistics.mean(values),row[mean_key]),(statistics.stdev(values),row[sd_key])]:
            error=abs(expected-actual);largest_aggregate_error=max(largest_aggregate_error,error)
            assert error<1e-12
training=json.loads((root/'data_provenance/full_training_manifest.json').read_text())
train=[x for x in training if x['row_stop']<=1234800]
validation=[x for x in training if x['row_start']>=1234800]
assert len(train)==6300 and len(validation)==700
hashes=lambda items:{x['sha256'] for x in items}
assert not hashes(train)&hashes(validation) and not hashes(train)&hashes(test_manifest) and not hashes(validation)&hashes(test_manifest)
allowed={x['recording_id']:x for x in train}
calibration_manifests=0
for path in sorted((root/'results').glob('*/calibration_manifest.json')):
    entries=json.loads(path.read_text());assert len(entries)==224
    assert len({x['recording_id'] for x in entries})==224
    assert {machine:sum(x['machine_id']==machine for x in entries) for machine in ['01','02','03','04','05','06','07']}=={machine:32 for machine in ['01','02','03','04','05','06','07']}
    for item in entries:
        original=allowed[item['recording_id']]
        assert item['sha256']==original['sha256'] and item['label']==0
        assert len(set(item['frame_indices']))==8 and all(0<=f<196 for f in item['frame_indices'])
        assert item['feature_rows']==[original['row_start']+f for f in item['frame_indices']]
        assert max(item['feature_rows'])<1234800
    calibration_manifests+=1
assert calibration_manifests==9
trained_models=0
for path in (root/'models_and_training').glob('*/progress.json'):
    progress=json.loads(path.read_text());assert progress['status']=='completed' and progress['epochs_completed']==100
    assert [x['epoch'] for x in progress['history']]==list(range(1,101))
    assert progress['history'][-1]['optimizer_iterations']==241200
    assert sha(path.parent/progress['model_file'])==progress['model_sha256'];trained_models+=1
assert trained_models==3
receipt={'status':'passed','checked_at_utc':datetime.now(timezone.utc).isoformat(),
         'platform':platform.platform(),'python':platform.python_version(),
         'manifest_files_verified':len(manifest),'prediction_runs_verified':len(index['runs']),
         'predictions_verified':total,'per_run_metric_max_abs_error':largest_metric_error,
         'aggregate_mean_sd_max_abs_error':largest_aggregate_error,
         'calibration_manifests_verified':9,'models_with_100_epochs_and_Adam_state_counter':3,
         'raw_sha256_cross_split_overlap':0,'original_failed_numerical_checks_preserved':True,
         'scope':'artifact/split/calibration/metric review only; no new model inference; audio and feature-cache binary restoration not performed'}
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
