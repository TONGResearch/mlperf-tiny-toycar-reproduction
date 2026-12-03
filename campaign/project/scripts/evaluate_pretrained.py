"""Complete development evaluation of the official pretrained Keras model.

Uses fixed upstream feature code in a documented compatibility environment.
Reports reference-log differences; does not tune using the test split.
"""
import argparse
import collections
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from metrics_core import summarize


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',required=True)
    args=parser.parse_args()
    if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):
        raise ValueError('Unsafe run ID.')
    root=Path(__file__).resolve().parents[1]
    source=root/'upstream_tiny/benchmark/training/anomaly_detection'
    commit=subprocess.check_output(['git','-C',str(root/'upstream_tiny'),'rev-parse','HEAD'],text=True).strip()
    if commit!='4addd0fa08d216e20637637874e084895f289da4':
        raise ValueError('Unexpected upstream commit.')
    if subprocess.check_output(['git','-C',str(root/'upstream_tiny'),'status','--porcelain'],text=True).strip():
        raise ValueError('Upstream has local changes.')
    run=root/'runs'/args.run_id
    run.mkdir(parents=True,exist_ok=False)
    os.environ.update(TF_USE_LEGACY_KERAS='1',TF_CPP_MIN_LOG_LEVEL='2',
                      TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',
                      MPLCONFIGDIR=str(root/'cache/matplotlib'),NUMBA_CACHE_DIR=str(root/'cache/numba'))
    os.chdir(run)
    import numpy as np
    import tensorflow as tf
    from sklearn.metrics import roc_auc_score
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    specification=importlib.util.spec_from_file_location('fixed_common',source/'common.py')
    common=importlib.util.module_from_spec(specification);specification.loader.exec_module(common)
    manifest_path=root/'data/development_test_manifest.json'
    manifest=json.loads(manifest_path.read_text())
    counts=collections.Counter((x['machine_id'],x['label']) for x in manifest)
    expected={(m,label):(264 if m=='01' else 265) if label else 350
              for m in ['01','02','03','04'] for label in [0,1]}
    if counts!=expected or len(manifest)!=2459:
        raise ValueError('Unexpected development split.')
    if len({x['file_path'] for x in manifest})!=2459:
        raise ValueError('Duplicate manifest entries.')
    if any(x['split']!='test' or not x['archive_checksum_verified'] for x in manifest):
        raise ValueError('Unverified archive or unexpected split.')
    model_path=root/'models/ad01.h5'
    verified_models=json.loads((root/'models/manifest.json').read_text())
    verified=next(x for x in verified_models if x['name']=='ad01.h5')
    if sha(model_path)!=verified['sha256']:
        raise ValueError('Model checksum mismatch.')
    official_model=source/'trained_models/ToyCar/baseline_tf23/model/model_ToyCar.hdf5'
    if sha(official_model)!=sha(model_path):
        raise ValueError('Pretrained model differs from the supplied reference-log model.')
    model=tf.keras.models.load_model(str(model_path),compile=False)
    reference={}
    for machine in ['01','02','03','04']:
        p=source/f'trained_models/ToyCar/baseline_tf23/result/anomaly_score_ToyCar_id_{machine}.csv'
        with p.open(newline='') as stream:
            reference.update({(machine,name):float(score) for name,score in csv.reader(stream)})
    if len(reference)!=2459:
        raise ValueError('Reference prediction count differs.')
    config={'run_id':args.run_id,'scope':'complete_development_pretrained_evaluation',
            'upstream_commit':commit,'source_checkout':'sparse_anomaly_detection_and_evaluation_datasets',
            'source_common_sha256':sha(source/'common.py'),'script_sha256':sha(Path(__file__)),
            'manifest_sha256':sha(manifest_path),'model_sha256':sha(model_path),
            'started_at':datetime.now(ZoneInfo('Asia/Kuala_Lumpur')).isoformat(),
            'environment':{p:importlib.metadata.version(p) for p in ['tensorflow','tf-keras','numpy','librosa','scikit-learn']},
            'threads':1,'device':'Apple M2 CPU','training_performed':False,
            'compatibility_migration':True,'original_dependency_environment_recreated':False,
            'n_planned':2459,'n_failed':0,'features_expected_shape':[196,640]}
    (run/'metadata.json').write_text(json.dumps(config,indent=2)+'\n')
    rows=[];differences=[]
    start=time.perf_counter()
    fields=['run_id','model_variant','condition','machine_id','recording_id','source_sha256',
            'label','anomaly_score','status','error']
    with (run/'predictions.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for index,item in enumerate(manifest):
            path=root/item['file_path']
            row=dict(run_id=args.run_id,model_variant='keras_pretrained',condition='original',
                     machine_id=item['machine_id'],recording_id=path.name,source_sha256=item['sha256'],
                     label=str(item['label']),anomaly_score='',status='error',error='')
            try:
                if sha(path)!=item['sha256']:
                    raise ValueError('Audio checksum mismatch.')
                data=common.file_to_vector_array(str(path),n_mels=128,frames=5,n_fft=1024,hop_length=512,power=2.0)
                if data.shape!=(196,640) or not np.isfinite(data).all():
                    raise ValueError(f'Unexpected/nonfinite features {data.shape}.')
                pred=model(data.astype(np.float32),training=False).numpy()
                if pred.shape!=data.shape or not np.isfinite(pred).all():
                    raise ValueError('Invalid reconstruction.')
                score=float(np.mean(np.mean(np.square(data-pred),axis=1)))
                if not math.isfinite(score):
                    raise ValueError('Nonfinite score.')
                row.update(anomaly_score=score,status='ok')
                ref=reference[(item['machine_id'],path.name)]
                differences.append(dict(machine_id=item['machine_id'],recording_id=path.name,
                                        score=score,reference_score=ref,absolute_difference=abs(score-ref)))
            except Exception as error:
                row['error']=repr(error);config['n_failed']+=1
            writer.writerow(row);rows.append(row)
            if (index+1)%100==0 or index==len(manifest)-1:
                stream.flush()
                print(json.dumps({'processed':index+1,'total':2459,'failed':config['n_failed'],
                                  'elapsed_seconds':time.perf_counter()-start}),flush=True)
    config.update(ended_at=datetime.now(ZoneInfo('Asia/Kuala_Lumpur')).isoformat(),
                  elapsed_seconds=time.perf_counter()-start,status='failed' if config['n_failed'] else 'predictions_complete_metrics_pending')
    (run/'metadata.json').write_text(json.dumps(config,indent=2)+'\n')
    if config['n_failed']:
        raise SystemExit('Failed predictions: no benchmark metrics generated.')
    result=summarize(rows)
    reference_rows=[dict(row,anomaly_score=reference[(row['machine_id'],row['recording_id'])]) for row in rows]
    reference_metrics=summarize(reference_rows)
    for value,ref in zip(result,reference_metrics):
        if value['machine_id']!='macro':
            selected=[r for r in rows if r['machine_id']==value['machine_id']]
            labels=[int(r['label']) for r in selected];scores=[float(r['anomaly_score']) for r in selected]
            assert abs(value['roc_auc']-roc_auc_score(labels,scores))<1e-12
            assert abs(value['standardized_pauc_0_1']-roc_auc_score(labels,scores,max_fpr=.1))<1e-12
        value.update(reference_roc_auc=ref['roc_auc'],reference_standardized_pauc_0_1=ref['standardized_pauc_0_1'],
                     roc_auc_delta=value['roc_auc']-ref['roc_auc'],
                     standardized_pauc_delta=value['standardized_pauc_0_1']-ref['standardized_pauc_0_1'])
    (run/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    with (run/'metrics.csv').open('w',newline='') as stream:
        columns=list(dict.fromkeys(k for row in result for k in row))
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(result)
    with (run/'reference_score_differences.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(differences[0]));writer.writeheader();writer.writerows(differences)
    diagnostic={'n_recordings':2459,'max_absolute_score_difference':max(x['absolute_difference'] for x in differences),
                'mean_absolute_score_difference':sum(x['absolute_difference'] for x in differences)/2459,
                'metric_independent_sklearn_check':'passed',
                'reference_log_kind':'official_predictions_for_the_identical_pretrained_H5_model'}
    (run/'comparison.json').write_text(json.dumps(diagnostic,indent=2)+'\n')
    config['status']='completed'
    config['metric_crosscheck']='passed'
    (run/'metadata.json').write_text(json.dumps(config,indent=2)+'\n')
    print(json.dumps({'metrics':result,'comparison':diagnostic},indent=2),flush=True)


if __name__=='__main__':
    main()
