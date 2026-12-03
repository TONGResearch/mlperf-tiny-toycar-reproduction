"""Real-training-side checks of FP32 mmap input, updates and Adam resume."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run-id',required=True)
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
run=root/'runs'/args.run_id;run.mkdir(parents=True,exist_ok=False)
os.environ.update(TF_USE_LEGACY_KERAS='1',TF_CPP_MIN_LOG_LEVEL='2',TF_NUM_INTRAOP_THREADS='2',TF_NUM_INTEROP_THREADS='1',MPLCONFIGDIR=str(root/'cache/matplotlib'),NUMBA_CACHE_DIR=str(root/'cache/numba'))
os.chdir(run)
import numpy as np
import tensorflow as tf
from streaming_core import make_dataset,epoch_indices,optimizer_values,atomic_json,ensure_optimizer_state
from legacy_seed_compat import install_legacy_seed_compat
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(1)
tf.keras.utils.set_random_seed(17);install_legacy_seed_compat()
tf.config.experimental.enable_op_determinism()
source=root/'upstream_tiny/benchmark/training/anomaly_detection'
sys.path.insert(0,str(source))
import common,keras_model
manifest=json.loads((root/'runs/20261125_mac-a_training_pilot_02/training_manifest.json').read_text())
arrays=[]
for item in manifest:
    assert item['split']=='train' and item['label']==0
    path=root/item['file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256']
    arrays.append(common.file_to_vector_array(str(path),n_mels=128,frames=5,n_fft=1024,hop_length=512,power=2.0))
original=np.concatenate(arrays,axis=0);del arrays
assert original.dtype==np.float64
cache=np.lib.format.open_memmap(run/'validation_features.npy',mode='w+',dtype=np.float32,shape=original.shape)
cache[:]=original.astype(np.float32);cache.flush()
assert np.array_equal(cache,original.astype(np.float32))
boundary=int(len(original)*.9)
order=epoch_indices(boundary,17,0)
assert len(np.unique(order))==boundary and order.max()<boundary
assert np.array_equal(order,epoch_indices(boundary,17,0))
assert not np.array_equal(order,epoch_indices(boundary,17,1))
a=keras_model.get_model(640);b=keras_model.get_model(640)
b.set_weights(a.get_weights())
for model in [a,b]: model.compile(optimizer='adam',loss='mean_squared_error')
batch_sizes=[];maximum_weight_difference=0.;maximum_loss_difference=0.
for number,(x,y) in enumerate(make_dataset(cache,order,512,advise_every=2)):
    selected=order[number*512:(number+1)*512]
    assert np.array_equal(x.numpy(),original[selected].astype(np.float32))
    loss_a=float(a.train_on_batch(original[selected],original[selected]))
    loss_b=float(b.train_on_batch(x,y))
    maximum_loss_difference=max(maximum_loss_difference,abs(loss_a-loss_b))
    for wa,wb in zip(a.get_weights(),b.get_weights()):
        maximum_weight_difference=max(maximum_weight_difference,float(np.max(np.abs(wa-wb))))
        assert np.array_equal(wa,wb)
    for va,vb in zip(optimizer_values(a),optimizer_values(b)): assert np.array_equal(va,vb)
    batch_sizes.append(len(x))
assert sum(batch_sizes)==boundary and batch_sizes[-1]==boundary%512
checkpoint=tf.train.Checkpoint(model=b,optimizer=b.optimizer)
prefix=checkpoint.save(str(run/'checkpoint'))
c=keras_model.get_model(640);c.compile(optimizer='adam',loss='mean_squared_error')
ensure_optimizer_state(c)
restored=tf.train.Checkpoint(model=c,optimizer=c.optimizer)
_=restored.save_counter
restored.restore(prefix).assert_consumed()
for vb,vc in zip(optimizer_values(b),optimizer_values(c)): assert np.array_equal(vb,vc)
next_batch=cache[order[:512]]
b.train_on_batch(next_batch,next_batch);c.train_on_batch(next_batch,next_batch)
assert all(np.array_equal(wb,wc) for wb,wc in zip(b.get_weights(),c.get_weights()))
assert all(np.array_equal(vb,vc) for vb,vc in zip(optimizer_values(b),optimizer_values(c)))
result={'status':'passed','scope':'64_normal_training_recordings_only_no_test_data',
        'streaming_core_sha256':hashlib.sha256((root/'scripts/streaming_core.py').read_bytes()).hexdigest(),
        'page_residency_hint_exercised_every_batches':2,
        'feature_shape':list(cache.shape),'source_dtype':'float64','cache_dtype':'float32',
        'float32_input_roundtrip_identical':True,'controlled_batches':len(batch_sizes),
        'last_batch_size':batch_sizes[-1],'maximum_weight_difference':maximum_weight_difference,
        'maximum_loss_difference':maximum_loss_difference,'optimizer_state_equal':True,
        'native_checkpoint_restore_and_next_update_identical':True,
        'threads':2,'shuffle_protocol':'PCG64 SeedSequence([seed,epoch0]); differs from upstream TensorLikeDataAdapter RNG',
        'n_test_recordings_used':0}
atomic_json(run/'validation_results.json',result)
print(json.dumps(result,indent=2),flush=True)
