"""Resource/gradient pilot: 64 normal development recordings, two epochs.

Explicitly not full reference training. No test set is evaluated or selected on.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import resource
import subprocess
import sys
import time
import zipfile
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run-id',required=True)
args=parser.parse_args()
if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..'):
    raise ValueError('Unsafe run ID.')
root=Path(__file__).resolve().parents[1]
archive_metadata=json.loads((root/'data/development_archive_manifest.json').read_text())
assert archive_metadata['official_md5_verified']
run=root/'runs'/args.run_id
run.mkdir(parents=True,exist_ok=False)
source=root/'upstream_tiny/benchmark/training/anomaly_detection'
os.environ.update(TF_USE_LEGACY_KERAS='1',TF_CPP_MIN_LOG_LEVEL='2',
                  TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',
                  MPLCONFIGDIR=str(root/'cache/matplotlib'),NUMBA_CACHE_DIR=str(root/'cache/numba'))
os.chdir(run)
import numpy as np
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.keras.utils.set_random_seed(17)
from legacy_seed_compat import install_legacy_seed_compat
seed_compatibility=install_legacy_seed_compat()
random.seed(17);np.random.seed(17)
tf.config.experimental.enable_op_determinism()
sys.path.insert(0,str(source))
import common
import keras_model
started=time.perf_counter()
selected=[];features=[]
with zipfile.ZipFile(root/'data/dev_data_ToyCar.zip') as z:
    names=z.namelist()
    for machine_id in ('01','02','03','04'):
        candidates=sorted(n for n in names if n.startswith(f'ToyCar/train/normal_id_{machine_id}_') and n.endswith('.wav'))[:16]
        assert len(candidates)==16
        for name in candidates:
            payload=z.read(name)
            path=root/'data/pilot_train'/Path(name).name
            path.parent.mkdir(exist_ok=True)
            if path.exists() and path.read_bytes()!=payload:
                raise ValueError('Different existing pilot audio.')
            path.write_bytes(payload)
            feature=common.file_to_vector_array(str(path),n_mels=128,frames=5,n_fft=1024,hop_length=512,power=2.0)
            assert feature.shape==(196,640) and np.isfinite(feature).all()
            features.append(feature)
            selected.append({'file':path.relative_to(root).as_posix(),'source_record':'3678171',
                             'archive_member':name,'split':'train','label':0,
                             'sha256':hashlib.sha256(payload).hexdigest()})
data=np.concatenate(features,axis=0)
del features
assert data.dtype==np.float64
model=keras_model.get_model(640)
initial_kernel=model.layers[1].get_weights()[0].copy()
model.compile(optimizer='adam',loss='mean_squared_error')
history=model.fit(data,data,epochs=2,batch_size=512,shuffle=True,validation_split=.1,verbose=2)
if any(not math.isfinite(v) for values in history.history.values() for v in values):
    raise ValueError('Nonfinite pilot loss.')
final_kernel=model.layers[1].get_weights()[0]
assert not np.array_equal(initial_kernel,final_kernel)
model_path=run/'pilot_from_scratch.h5'
model.save(str(model_path))
prediction=model(data[:8].astype(np.float32),training=False).numpy()
restored=tf.keras.models.load_model(str(model_path),compile=False)
assert np.array_equal(prediction,restored(data[:8].astype(np.float32),training=False).numpy())
peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
peak_bytes=peak if sys.platform=='darwin' else peak*1024
result={'run_id':args.run_id,'scope':'resource_and_gradient_pilot_not_full_reference_training',
        'python312_legacy_seed_compatibility':seed_compatibility,
        'upstream_commit':subprocess.check_output(['git','-C',str(root/'upstream_tiny'),'rev-parse','HEAD'],text=True).strip(),
        'model_definition_sha256':hashlib.sha256((source/'keras_model.py').read_bytes()).hexdigest(),
        'feature_source_sha256':hashlib.sha256((source/'common.py').read_bytes()).hexdigest(),
        'environment_lock_sha256':hashlib.sha256((root/'environment/mac-compat-lock.txt').read_bytes()).hexdigest(),
        'seed':17,'n_normal_training_recordings':64,'n_test_recordings_used':0,'epochs':2,
        'batch_size':512,'shuffle':True,'validation_split':.1,
        'validation_protocol':'reference_array_split_not_explicit_recording_groups',
        'data_shape':list(data.shape),'data_dtype':str(data.dtype),'feature_array_bytes':data.nbytes,
        'process_lifetime_peak_rss_bytes':peak_bytes,'process_lifetime_peak_rss_scope':'includes_framework_import_and_feature_preparation',
        'elapsed_seconds':time.perf_counter()-started,'history':history.history,
        'initial_dense_kernel_sha256':hashlib.sha256(initial_kernel.tobytes()).hexdigest(),
        'trained_dense_kernel_sha256':hashlib.sha256(final_kernel.tobytes()).hexdigest(),
        'model_sha256':hashlib.sha256(model_path.read_bytes()).hexdigest(),
        'restored_prediction_identical':True,'status':'pilot_passed',
        'full_training_complete':False,'test_metrics_generated':False,
        'deviations_from_full_reference':['64 development normal recordings instead of combined full training data','2 epochs instead of 100','documented modern compatibility environment']}
(run/'training_manifest.json').write_text(json.dumps(selected,indent=2)+'\n')
(run/'pilot_results.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
