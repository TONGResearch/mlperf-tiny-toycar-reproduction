"""Evaluate only the fixed final epoch-100 model, with no test-based selection."""
import argparse
import csv
import importlib.metadata
import importlib.util
import json
import math
import os
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from metrics_core import summarize

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--training-run-id',required=True)
parser.add_argument('--run-id',required=True)
args=parser.parse_args()
if any(Path(value).name!=value or value in ('.','..') for value in [args.run_id,args.training_run_id]):
    raise ValueError('Unsafe run ID.')
root=Path(__file__).resolve().parents[1]
training=root/'runs'/args.training_run_id
trained=json.loads((training/'progress.json').read_text())
configuration=json.loads((training/'configuration.json').read_text())
if trained['status']!='completed' or trained['epochs_completed']!=100:
    raise ValueError('Only completed final epoch-100 training may be evaluated.')
run=root/'runs'/args.run_id;run.mkdir(parents=True,exist_ok=False)
os.environ.update(TF_USE_LEGACY_KERAS='1',TF_CPP_MIN_LOG_LEVEL='2',TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',MPLCONFIGDIR=str(root/'cache/matplotlib'),NUMBA_CACHE_DIR=str(root/'cache/numba'))
os.chdir(run)
import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score
from streaming_core import sha256_file,atomic_json
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
model_path=training/trained['model_file']
if sha256_file(model_path)!=trained['model_sha256']: raise ValueError('Trained model checksum mismatch.')
model=tf.keras.models.load_model(str(model_path),compile=False)
source=root/'upstream_tiny/benchmark/training/anomaly_detection/common.py'
spec=importlib.util.spec_from_file_location('fixed_common',source)
common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
manifest=json.loads((root/'data/development_test_manifest.json').read_text())
assert len(manifest)==2459 and all(x['split']=='test' and x['archive_checksum_verified'] for x in manifest)
metadata={'scope':'complete_retrained_development_evaluation','status':'running','n_planned':2459,
          'n_failed':0,'run_id':args.run_id,'training_run_id':args.training_run_id,
          'training_protocol':configuration['protocol_id'],'seed':configuration['seed'],
          'model_sha256':trained['model_sha256'],'test_manifest_sha256':sha256_file(root/'data/development_test_manifest.json'),
          'model_selection':'fixed_final_epoch_100_no_test_selection','threads':1,
          'upstream_commit':configuration['upstream_commit'],'training_fingerprints':configuration['fingerprints'],
          'environment':{p:importlib.metadata.version(p) for p in ['tensorflow','tf-keras','numpy','librosa','scikit-learn']},
          'started_at':datetime.now(ZoneInfo('Asia/Kuala_Lumpur')).isoformat()}
atomic_json(run/'metadata.json',metadata)
rows=[];started=time.perf_counter()
fields=['run_id','model_variant','train_seed','condition','machine_id','recording_id','source_sha256','label','anomaly_score','status','error']
with (run/'predictions.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
    for index,item in enumerate(manifest):
        path=root/item['file_path']
        row=dict(run_id=args.run_id,model_variant='keras_retrained',train_seed=configuration['seed'],condition='original',machine_id=item['machine_id'],recording_id=path.name,source_sha256=item['sha256'],label=str(item['label']),anomaly_score='',status='error',error='')
        try:
            if sha256_file(path)!=item['sha256']: raise ValueError('Audio checksum mismatch.')
            x=common.file_to_vector_array(str(path),n_mels=128,frames=5,n_fft=1024,hop_length=512,power=2.0)
            if x.shape!=(196,640) or not np.isfinite(x).all(): raise ValueError('Invalid features.')
            y=model(x.astype(np.float32),training=False).numpy()
            if y.shape!=x.shape or not np.isfinite(y).all(): raise ValueError('Invalid reconstruction.')
            score=float(np.mean(np.mean(np.square(x-y),axis=1)))
            if not math.isfinite(score): raise ValueError('Nonfinite score.')
            row.update(anomaly_score=score,status='ok')
        except Exception as error:
            row['error']=repr(error);metadata['n_failed']+=1
        writer.writerow(row);rows.append(row)
        if (index+1)%250==0 or index==2458:
            stream.flush();print(json.dumps({'processed':index+1,'failed':metadata['n_failed']}),flush=True)
metadata.update(status='failed' if metadata['n_failed'] else 'predictions_complete',elapsed_seconds=time.perf_counter()-started)
atomic_json(run/'metadata.json',metadata)
if metadata['n_failed']: raise SystemExit('Evaluation failed; no metrics reported.')
metrics=summarize(rows)
for row in metrics:
    if row['machine_id']=='macro': continue
    selected=[r for r in rows if r['machine_id']==row['machine_id']]
    labels=[int(r['label']) for r in selected];scores=[float(r['anomaly_score']) for r in selected]
    assert abs(row['roc_auc']-roc_auc_score(labels,scores))<1e-12
    assert abs(row['standardized_pauc_0_1']-roc_auc_score(labels,scores,max_fpr=.1))<1e-12
atomic_json(run/'metrics.json',metrics)
with (run/'metrics.csv').open('w',newline='') as stream:
    columns=list(dict.fromkeys(k for row in metrics for k in row))
    writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(metrics)
metadata.update(status='completed',metric_crosscheck='passed',ended_at=datetime.now(ZoneInfo('Asia/Kuala_Lumpur')).isoformat())
atomic_json(run/'metadata.json',metadata)
print(json.dumps(metrics,indent=2),flush=True)
