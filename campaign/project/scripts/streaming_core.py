"""Bounded-batch training helpers for the pinned compatibility environment."""
import hashlib
import json
import mmap
import os
from pathlib import Path
import numpy as np


def sha256_file(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk:=stream.read(8*1024*1024): digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w') as stream:
        json.dump(value,stream,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    temporary.replace(path)


def epoch_indices(n_rows,seed,epoch_zero_based):
    generator=np.random.default_rng(np.random.SeedSequence([seed,epoch_zero_based]))
    return generator.permutation(n_rows).astype(np.int64)


def make_dataset(feature_store,indices,batch_size=512,advise_every=64):
    import tensorflow as tf
    indices=np.asarray(indices,dtype=np.int64)
    if len(indices)==0 or indices.min()<0 or indices.max()>=len(feature_store):
        raise ValueError('Invalid feature row indices.')
    if feature_store.dtype!=np.float32 or feature_store.ndim!=2 or feature_store.shape[1]!=640:
        raise ValueError('Expected float32 (N,640) cache.')

    counter=[0]
    def read_batch(values):
        batch=np.ascontiguousarray(feature_store[values],dtype=np.float32)
        if not np.isfinite(batch).all(): raise ValueError('Nonfinite training batch.')
        counter[0]+=1
        if advise_every and counter[0]%advise_every==0 and hasattr(feature_store,'_mmap') and hasattr(feature_store._mmap,'madvise'):
            try: feature_store._mmap.madvise(mmap.MADV_DONTNEED)
            except OSError: pass
        return batch,batch

    def load(values):
        x,y=tf.numpy_function(read_batch,[values],[tf.float32,tf.float32])
        x.set_shape([None,640]);y.set_shape([None,640])
        return x,y

    dataset=tf.data.Dataset.from_tensor_slices(indices).batch(batch_size,drop_remainder=False)
    options=tf.data.Options()
    options.experimental_deterministic=True
    options.threading.private_threadpool_size=1
    options.threading.max_intra_op_parallelism=1
    return dataset.map(load,num_parallel_calls=1).with_options(options).prefetch(1)


def optimizer_values(model):
    values=model.optimizer.variables
    return [v.numpy() for v in (values() if callable(values) else values)]


def ensure_optimizer_state(model):
    """Allocate slots before native restore, including pinned legacy Adam."""
    if callable(getattr(model.optimizer,'build',None)):
        model.optimizer.build(model.trainable_variables)
    elif callable(getattr(model.optimizer,'_create_all_weights',None)):
        model.optimizer._create_all_weights(model.trainable_variables)
    else:
        raise RuntimeError('Unsupported optimizer state initialization API.')
