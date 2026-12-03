"""Full ToyCar training, disk-backed batches and resumable native Adam state.

Preserves reference model/loss/batch/epoch count and final-array validation
split. Documents compatibility, FP32 storage and PCG64 batch-order changes.
"""
import argparse
import gc
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run-id',required=True)
parser.add_argument('--seed',type=int,default=17)
parser.add_argument('--epochs',type=int,default=100)
parser.add_argument('--resume',action='store_true')
parser.add_argument('--from-run-id')
parser.add_argument('--resident-cache',action='store_true')
parser.add_argument('--compact-cache',action='store_true')
args=parser.parse_args()
if args.compact_cache and not args.resident_cache: raise ValueError('Compact cache requires resident cache.')
if args.resume and args.from_run_id: raise ValueError('Choose resume or continuation, not both.')
if args.from_run_id and (Path(args.from_run_id).name!=args.from_run_id or args.from_run_id in ('.','..')):
    raise ValueError('Unsafe source run ID.')
if Path(args.run_id).name!=args.run_id or args.run_id in ('.','..') or args.epochs!=100:
    raise ValueError('Use a safe run ID and the fixed 100-epoch full protocol.')
root=Path(__file__).resolve().parents[1]
run=root/'runs'/args.run_id
os.environ.update(TF_USE_LEGACY_KERAS='1',TF_CPP_MIN_LOG_LEVEL='2',
                  TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='1',
                  MPLCONFIGDIR=str(root/'cache/matplotlib'),NUMBA_CACHE_DIR=str(root/'cache/numba'))
import numpy as np
import tensorflow as tf
from streaming_core import atomic_json,sha256_file,make_dataset,epoch_indices,ensure_optimizer_state
from legacy_seed_compat import install_legacy_seed_compat
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.keras.utils.set_random_seed(args.seed)
seed_compat=install_legacy_seed_compat()
tf.config.experimental.enable_op_determinism()
validation_path=root/'runs/20261125_mac-a_stream_validation_03/validation_results.json'
validation=json.loads(validation_path.read_text())
if validation['status']!='passed' or validation['streaming_core_sha256']!=sha256_file(root/'scripts/streaming_core.py'):
    raise ValueError('Current streaming core has not passed numerical/resume validation.')
if args.resident_cache:
    resident_gate='20261125_mac-a_resident_validation_02' if args.compact_cache else '20261125_mac-a_resident_validation_01'
    resident_validation=json.loads((root/'runs'/resident_gate/'validation_results.json').read_text())
    if resident_validation['status']!='passed' or resident_validation['resident_core_sha256']!=sha256_file(root/'scripts/resident_core.py'):
        raise ValueError('Resident loader has not passed fit and checkpoint validation.')
cache_metadata_path=root/'data/features/toycar_train_fp32.json'
cache_metadata=json.loads(cache_metadata_path.read_text())
cache_path=root/cache_metadata['cache_file']
if cache_metadata['status']!='complete' or cache_metadata['n_recordings']!=7000 or sha256_file(cache_path)!=cache_metadata['cache_sha256']:
    raise ValueError('Training cache is incomplete or corrupt.')
features=np.load(cache_path,mmap_mode='r')
if features.shape!=(1372000,640) or features.dtype!=np.float32:
    raise ValueError('Unexpected full-training feature cache.')
split=int(len(features)*.9)
source=root/'upstream_tiny/benchmark/training/anomaly_detection'
upstream_commit=subprocess.check_output(['git','-C',str(root/'upstream_tiny'),'rev-parse','HEAD'],text=True).strip()
if upstream_commit!='4addd0fa08d216e20637637874e084895f289da4': raise ValueError('Wrong upstream commit.')
sys.path.insert(0,str(source))
import keras_model
fingerprints={name:sha256_file(root/'scripts'/name) for name in ['train_full_streamed.py','streaming_core.py','legacy_seed_compat.py']}
fingerprints['environment_lock']=sha256_file(root/'environment/mac-compat-lock.txt')
fingerprints['keras_model.py']=sha256_file(source/'keras_model.py')
fingerprints['common.py']=sha256_file(source/'common.py')
if args.resident_cache: fingerprints['resident_core.py']=sha256_file(root/'scripts/resident_core.py')
model=keras_model.get_model(640)
model.compile(optimizer='adam',loss='mean_squared_error')
ensure_optimizer_state(model)
checkpoint=tf.train.Checkpoint(model=model,optimizer=model.optimizer)
_=checkpoint.save_counter
if args.resume:
    config=json.loads((run/'configuration.json').read_text())
    if config['fingerprints']!=fingerprints or config['seed']!=args.seed or config['cache_sha256']!=cache_metadata['cache_sha256'] or config.get('resident_cache',False)!=args.resident_cache or config.get('compact_cache',False)!=args.compact_cache:
        raise ValueError('Resume code/environment/data/seed mismatch.')
    progress=json.loads((run/'progress.json').read_text())
    if progress['status']=='completed': raise SystemExit('This run is already complete.')
    completed=progress['epochs_completed'];history=progress['history']
    if completed:
        checkpoint.restore(str(run/progress['checkpoint_prefix'])).assert_consumed()
    elif progress.get('checkpoint_prefix'):
        raise ValueError('Unexpected initialized checkpoint state.')
else:
    run.mkdir(parents=True,exist_ok=False)
    completed=0;history=[]
    config={'run_id':args.run_id,'protocol_id':'toycar_full_streamed_tf216_v1',
            'scope':'full_reference_data_training_with_documented_compatibility_migration',
            'started_at':datetime.now(ZoneInfo('Asia/Kuala_Lumpur')).isoformat(),
            'seed':args.seed,'epochs':100,'batch_size':512,'optimizer_class':str(type(model.optimizer)),
            'loss':'mean_squared_error','threads':2,'inter_op_threads':1,'host':'Apple M2 CPU / 8GiB Mac',
            'n_normal_recordings':7000,'train_rows':split,'validation_rows':len(features)-split,
            'n_test_recordings_used_during_training':0,'validation_split':.1,
            'validation_protocol':'same_final_10_percent_of_sorted_concatenated_array_as_reference',
            'final_model_policy':'fixed_epoch_100_no_test_selection_or_early_stopping',
            'cache_sha256':cache_metadata['cache_sha256'],'cache_metadata_sha256':sha256_file(cache_metadata_path),
            'upstream_commit':upstream_commit,'code_commit_at_start':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
            'fingerprints':fingerprints,'seed_compatibility':seed_compat,
            'streaming_validation_sha256':sha256_file(validation_path),
            'deviations':['TF2.16 legacy-Keras / modern librosa compatibility environment',
                          'float32 disk cache instead of float64 in-memory array; controlled updates verified identical',
                          'PCG64 SeedSequence([seed,epoch0]) permutation instead of TensorLikeDataAdapter RNG',
                          'one fit call per epoch, optimizer retained; native resume tested',
                          'explicit two-thread CPU configuration']}
    config['resident_cache']=args.resident_cache
    config['compact_cache']=args.compact_cache
    if args.resident_cache:
        config['protocol_id']='toycar_full_training_resident_v2'
        config['deviations'].append('one verified FP32 resource cache in RAM; resource-gather batches replace mmap callbacks; numerical fit/resume equivalence validated')
    if args.compact_cache:
        config['protocol_id']='toycar_full_training_compact_v3'
        config['deviations'].append('lossless storage of 200 Mel frames per recording; identical 5-frame feature vectors reconstructed at batch gathering')
    initial_progress={'status':'initialized','epochs_completed':0,'history':[]}
    if args.from_run_id:
        origin=root/'runs'/args.from_run_id
        previous_config=json.loads((origin/'configuration.json').read_text())
        previous_progress=json.loads((origin/'progress.json').read_text())
        for key in ['seed','epochs','batch_size','loss','train_rows','validation_rows','cache_sha256','optimizer_class','upstream_commit']:
            if previous_config[key]!=config[key]: raise ValueError(f'Continuation changes training parameter {key}.')
        for name in ['streaming_core.py','legacy_seed_compat.py','environment_lock','keras_model.py','common.py']:
            if previous_config['fingerprints'][name]!=fingerprints[name]: raise ValueError(f'Continuation changes numerical source {name}.')
        completed=previous_progress['epochs_completed']
        if not 0<completed<100: raise ValueError('Source must have a partial completed checkpoint.')
        old_prefix=origin/previous_progress['checkpoint_prefix']
        checkpoint.restore(str(old_prefix)).assert_consumed()
        if int(model.optimizer.iterations.numpy())!=previous_progress['history'][-1]['optimizer_iterations']:
            raise ValueError('Restored optimizer iteration count differs.')
        history=[dict(x,origin_run=x.get('origin_run',args.from_run_id)) for x in previous_progress['history']]
        config['continuation_from']={'run_id':args.from_run_id,'completed_epochs':completed,
                                     'configuration_sha256':sha256_file(origin/'configuration.json'),
                                     'checkpoint_index_sha256':sha256_file(Path(str(old_prefix)+'.index')),
                                     'optimizer_state_restored':True,'reason':'IO optimization only; no sample/order/model/optimizer change'}
        initial_progress={'status':'restored','epochs_completed':completed,'history':history,
                          'checkpoint_prefix':os.path.relpath(old_prefix,run)}
    atomic_json(run/'configuration.json',config)
    atomic_json(run/'progress.json',initial_progress)
manager=tf.train.CheckpointManager(checkpoint,str(run/'checkpoints'),max_to_keep=2)
validation_indices=np.arange(split,len(features),dtype=np.int64)
dataset_builder=make_dataset
if args.resident_cache:
    from resident_core import ResidentFeatures,make_resident_dataset
    print('RESIDENT_CACHE_LOADING',flush=True)
    features=ResidentFeatures(features,compact=args.compact_cache)
    dataset_builder=make_resident_dataset
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes=peak if sys.platform=='darwin' else peak*1024
    print('RESIDENT_CACHE_READY '+json.dumps({'all_values_verified':True,'process_peak_rss_bytes':peak_bytes}),flush=True)
    if peak_bytes>6*1024**3: raise RuntimeError('Resident cache exceeds the memory guard; checkpoint preserved.')
validation_dataset=dataset_builder(features,validation_indices,512)
os.chdir(run)
wall_start=time.perf_counter()
for epoch0 in range(completed,100):
    started=time.perf_counter()
    order=epoch_indices(split,args.seed,epoch0)
    order_hash=hashlib.sha256(order.tobytes()).hexdigest()
    dataset=dataset_builder(features,order,512)
    output=model.fit(dataset,validation_data=validation_dataset,epochs=epoch0+1,
                     initial_epoch=epoch0,shuffle=False,verbose=2)
    loss=float(output.history['loss'][0]);val_loss=float(output.history['val_loss'][0])
    if not math.isfinite(loss) or not math.isfinite(val_loss):
        raise RuntimeError('Nonfinite loss; last completed checkpoint is preserved.')
    prefix=manager.save(checkpoint_number=epoch0+1)
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes=peak if sys.platform=='darwin' else peak*1024
    record={'epoch':epoch0+1,'loss':loss,'val_loss':val_loss,
            'seconds':time.perf_counter()-started,'optimizer_iterations':int(model.optimizer.iterations.numpy()),
            'row_permutation_sha256':order_hash,'process_lifetime_peak_rss_bytes':peak_bytes,
            'checkpoint_prefix':Path(prefix).relative_to(run).as_posix()}
    history.append(record)
    progress={'status':'training','epochs_completed':epoch0+1,'epochs_target':100,
              'updated_at':datetime.now(ZoneInfo('Asia/Kuala_Lumpur')).isoformat(),
              'checkpoint_prefix':record['checkpoint_prefix'],'history':history}
    atomic_json(run/'progress.json',progress)
    print('EPOCH_RECORD '+json.dumps(record),flush=True)
    del order,dataset,output;gc.collect()
    if peak_bytes>6*1024**3:
        raise RuntimeError('Memory guard exceeded 6 GiB process RSS; checkpoint saved for review.')
model_file=run/'trained_from_scratch.h5'
model.save(str(model_file))
progress.update(status='completed',model_file=model_file.name,model_sha256=sha256_file(model_file),
                ended_at=datetime.now(ZoneInfo('Asia/Kuala_Lumpur')).isoformat(),
                training_session_seconds=time.perf_counter()-wall_start)
atomic_json(run/'progress.json',progress)
print('FULL_TRAINING_COMPLETED '+json.dumps({k:v for k,v in progress.items() if k!='history'}),flush=True)
