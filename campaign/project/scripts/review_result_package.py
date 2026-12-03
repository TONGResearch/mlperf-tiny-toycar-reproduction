"""Cross-machine result review using Python's standard library only.

Does not install packages, train models, edit existing results or contact any
remote service. The receipt is written to the explicitly requested new path.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import platform
from pathlib import Path
from datetime import datetime, timezone

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--package',required=True,type=Path)
parser.add_argument('--output',required=True,type=Path)
args=parser.parse_args()
root=args.package.resolve()
if args.output.exists():raise ValueError('Receipt path exists; use a new output path.')
manifest=json.loads((root/'MANIFEST_SHA256.json').read_text())['sha256']
for relative,expected in manifest.items():
    path=(root/relative).resolve()
    if not path.is_relative_to(root):raise ValueError('Unsafe package path.')
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    if actual!=expected:raise ValueError(f'File checksum mismatch: {relative}')
status=json.loads((root/'MAC_A_latest_status.json').read_text())
evaluation=root/'results'/status['paired_eval_run_id']
metadata=json.loads((evaluation/'metadata.json').read_text())
assert metadata['status']=='completed' and metadata['n_failed']==0
predictions=list(csv.DictReader((evaluation/'predictions.csv').open(newline='')))
assert len(predictions)==14754
assert len({(x['model_variant'],x['condition'],x['recording_id']) for x in predictions})==14754
assert all(x['status']=='ok' and math.isfinite(float(x['anomaly_score'])) for x in predictions)
spec=importlib.util.spec_from_file_location('review_metrics',root/'project/scripts/metrics_core.py')
metrics_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(metrics_module)
computed=metrics_module.summarize(predictions)
stored=json.loads((evaluation/'metrics.json').read_text())
key=lambda x:(x['model_variant'],x['condition'],x['machine_id'])
a={key(x):x for x in computed};b={key(x):x for x in stored}
assert a.keys()==b.keys()
maximum=0.
for item in a:
    for metric in ['roc_auc','standardized_pauc_0_1']:
        error=abs(a[item][metric]-b[item][metric]);maximum=max(maximum,error)
        assert error<1e-12,(item,metric,error)
training=json.loads((root/'data_provenance/full_training_manifest.json').read_text())
test=json.loads((root/'data_provenance/development_test_manifest.json').read_text())
train=[x for x in training if x['row_stop']<=1234800]
validation=[x for x in training if x['row_start']>=1234800]
assert len(train)==6300 and len(validation)==700 and len(test)==2459
sha=lambda values:{x['sha256'] for x in values}
assert not sha(train)&sha(validation) and not sha(train)&sha(test) and not sha(validation)&sha(test)
allowed={x['recording_id']:x for x in train}
calibration=json.loads((root/'results'/status['conversion_run_id']/'calibration_manifest.json').read_text())
assert len(calibration)==224 and sum(len(x['feature_rows']) for x in calibration)==1792
for item in calibration:
    assert item['label']==0 and item['recording_id'] in allowed
    original=allowed[item['recording_id']]
    assert item['sha256']==original['sha256']
    assert item['feature_rows']==[original['row_start']+frame for frame in item['frame_indices']]
    assert len(set(item['frame_indices']))==8 and all(0<=x<196 for x in item['frame_indices'])
    assert all(x<1234800 for x in item['feature_rows'])
receipt={'review_status':'artifact_and_metric_checks_passed',
         'reviewed_at_utc':datetime.now(timezone.utc).isoformat(),
         'host_os':platform.platform(),'python':platform.python_version(),
         'verified_manifest_files':len(manifest),'n_predictions':len(predictions),
         'metric_max_abs_difference':maximum,'calibration_validation_test_count':0,
         'cross_split_raw_sha256_overlap':0,
         'macro_metrics':[x for x in computed if x['machine_id']=='macro'],
         'scope':'cross-machine checksum/data-split/metric review; no independent model inference or training',
         'strict_original_keras_float_gate_still_failed':True}
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(receipt,ensure_ascii=False,indent=2))
