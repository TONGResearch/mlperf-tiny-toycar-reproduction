"""Small, fail-closed evaluation of the provided Keras model on real ToyCar audio.

This checks the migrated environment, not a completed baseline reproduction.
No performance metric is inferred from the tiny smoke subset.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--upstream', required=True, type=Path, help='Directory containing common.py and keras_model.py')
    parser.add_argument('--model', required=True, type=Path, help='Official pretrained .h5/.hdf5 file')
    parser.add_argument('--run-id', required=True)
    args = parser.parse_args()
    root, upstream, model_path = args.root.resolve(), args.upstream.resolve(), args.model.resolve()
    if Path(args.run_id).name != args.run_id or args.run_id in ('.','..'):
        raise ValueError('run-id must be one safe directory name.')
    run = root/'runs'/args.run_id
    run.mkdir(parents=True, exist_ok=False)
    os.environ['TF_USE_LEGACY_KERAS'] = '1'
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    os.environ['TF_NUM_INTRAOP_THREADS'] = '1'
    os.environ['TF_NUM_INTEROP_THREADS'] = '1'
    os.environ['MPLCONFIGDIR'] = str(root/'cache/matplotlib')
    os.environ['NUMBA_CACHE_DIR'] = str(root/'cache/numba')
    os.chdir(run)
    import numpy as np
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    specification = importlib.util.spec_from_file_location('reference_common', upstream/'common.py')
    reference = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(reference)
    model = tf.keras.models.load_model(str(model_path), compile=False)
    manifest = json.loads((root/'data/smoke_manifest.json').read_text())
    if not manifest:
        raise ValueError('No smoke audio manifest.')
    versions = {name: importlib.metadata.version(name) for name in
                ['tensorflow','tf-keras','numpy','librosa','scikit-learn','scipy','soundfile']}
    metadata = {'run_id':args.run_id,'scope':'smoke_only_not_complete_evaluation',
                'started_at':datetime.now(ZoneInfo('Asia/Kuala_Lumpur')).isoformat(),
                'model_path':str(model_path),'model_sha256':digest(model_path),
                'source_common_sha256':digest(upstream/'common.py'),
                'audio_manifest_sha256':digest(root/'data/smoke_manifest.json'),
                'environment':versions,'devices':[str(x) for x in tf.config.list_physical_devices()],
                'threads':1,'training_performed':False,
                'compatibility_note':'Modern librosa and TF legacy-Keras; equivalence to original dependencies remains to be verified.',
                'n_planned':len(manifest),'n_failed':0,'features':[]}
    fields=['run_id','model_variant','condition','machine_id','recording_id','source_sha256','label','anomaly_score','status','error']
    predictions=[]
    for item in manifest:
        audio=root/item['file_path']
        row=dict(run_id=args.run_id,model_variant='keras_pretrained',condition='original',
                 machine_id=item['machine_id'],recording_id=audio.name,source_sha256=item['sha256'],
                 label=item['label'],anomaly_score='',status='error',error='')
        try:
            if digest(audio)!=item['sha256']:
                raise ValueError('Audio SHA256 mismatch.')
            features=reference.file_to_vector_array(str(audio),n_mels=128,frames=5,n_fft=1024,hop_length=512,power=2.0)
            if features.shape!=(196,640) or not np.isfinite(features).all():
                raise ValueError(f'Unexpected/non-finite feature array {features.shape}.')
            inputs=features.astype(np.float32)
            reconstructed=model(inputs,training=False).numpy()
            repeated=model(inputs,training=False).numpy()
            if reconstructed.shape!=features.shape or not np.isfinite(reconstructed).all():
                raise ValueError('Invalid reconstruction.')
            if not np.array_equal(reconstructed,repeated):
                raise ValueError('Repeated inference differs in this smoke check.')
            score=float(np.mean(np.mean(np.square(features-reconstructed),axis=1)))
            if not np.isfinite(score):
                raise ValueError('Non-finite recording score.')
            row.update(anomaly_score=score,status='ok')
            metadata['features'].append({'recording_id':audio.name,'shape':list(features.shape),
                                         'dtype':str(features.dtype),'min':float(features.min()),
                                         'max':float(features.max()),'score':score})
        except Exception as error:
            row['error']=repr(error)
            metadata['n_failed']+=1
        predictions.append(row)
        print(json.dumps(row),flush=True)
    with (run/'predictions.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(predictions)
    metadata['ended_at']=datetime.now(ZoneInfo('Asia/Kuala_Lumpur')).isoformat()
    metadata['status']='failed' if metadata['n_failed'] else 'smoke_passed'
    (run/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    if metadata['n_failed']:
        raise SystemExit(f"Smoke failed: {metadata['n_failed']} of {len(manifest)} recordings.")


if __name__=='__main__':
    main()
