"""Verify identical fit updates from an array and the resident resource cache."""
import argparse,hashlib,json,os,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--run-id',required=True);parser.add_argument('--compact',action='store_true');args=parser.parse_args()
run=root/'runs'/args.run_id;run.mkdir(parents=True,exist_ok=False)
os.environ.update(TF_USE_LEGACY_KERAS='1',TF_CPP_MIN_LOG_LEVEL='2',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='1')
os.chdir(run)
import numpy as np
import tensorflow as tf
from streaming_core import epoch_indices,optimizer_values,ensure_optimizer_state,atomic_json
from resident_core import ResidentFeatures,make_resident_dataset
from legacy_seed_compat import install_legacy_seed_compat
tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(1)
tf.keras.utils.set_random_seed(17);install_legacy_seed_compat();tf.config.experimental.enable_op_determinism()
sys.path.insert(0,str(root/'upstream_tiny/benchmark/training/anomaly_detection'))
import keras_model
source=np.load(root/'runs/20261125_mac-a_stream_validation_03/validation_features.npy',mmap_mode='r')
resident=ResidentFeatures(source,chunk_rows=512,compact=args.compact)
split=int(len(source)*.9);order=epoch_indices(split,17,0);validation=np.arange(split,len(source),dtype=np.int64)
a=keras_model.get_model(640);b=keras_model.get_model(640);b.set_weights(a.get_weights())
for model in [a,b]: model.compile(optimizer='adam',loss='mean_squared_error')
a.fit(np.asarray(source[order]),np.asarray(source[order]),batch_size=512,shuffle=False,epochs=1,verbose=2,
      validation_data=(np.asarray(source[validation]),np.asarray(source[validation])))
b.fit(make_resident_dataset(resident,order),validation_data=make_resident_dataset(resident,validation),epochs=1,verbose=2)
max_diff=max(float(np.max(np.abs(x-y))) for x,y in zip(a.get_weights(),b.get_weights()))
assert all(np.array_equal(x,y) for x,y in zip(a.get_weights(),b.get_weights()))
assert all(np.array_equal(x,y) for x,y in zip(optimizer_values(a),optimizer_values(b)))
ckpt=tf.train.Checkpoint(model=b,optimizer=b.optimizer);prefix=ckpt.save(str(run/'checkpoint'))
assert not any(shape==list(source.shape) for _,shape in tf.train.list_variables(prefix))
assert not any(shape==list(resident.storage_shape) for _,shape in tf.train.list_variables(prefix))
c=keras_model.get_model(640);c.compile(optimizer='adam',loss='mean_squared_error');ensure_optimizer_state(c)
restored=tf.train.Checkpoint(model=c,optimizer=c.optimizer);_=restored.save_counter
restored.restore(prefix).assert_consumed()
batch=np.asarray(source[order[:512]])
b.train_on_batch(batch,batch);c.train_on_batch(batch,batch)
assert all(np.array_equal(x,y) for x,y in zip(b.get_weights(),c.get_weights()))
assert all(np.array_equal(x,y) for x,y in zip(optimizer_values(b),optimizer_values(c)))
result={'status':'passed','scope':'controlled_normal_training_only',
        'compact_window_representation':args.compact,
        'resident_core_sha256':hashlib.sha256((root/'scripts/resident_core.py').read_bytes()).hexdigest(),
        'all_copied_values_verified':True,'fit_weight_maximum_difference':max_diff,
        'fit_optimizer_states_identical':True,'native_resume_next_update_identical':True,
        'feature_cache_excluded_from_checkpoint':True,'threads':2,'n_test_recordings_used':0}
atomic_json(run/'validation_results.json',result);print(json.dumps(result,indent=2),flush=True)
