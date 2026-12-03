"""One FP32 TensorFlow resource cache; no duplicate full x/y arrays.

Populate sequentially in bounded chunks, verify every copied value, then expose
only indexed reads to the model. The cache is outside the model/checkpoint.
"""
import gc
import mmap
import uuid
import numpy as np


class ResidentFeatures:
    def __init__(self,source,chunk_rows=8192,compact=False):
        import tensorflow as tf
        if source.dtype!=np.float32 or source.ndim!=2 or source.shape[1]!=640:
            raise ValueError('Expected FP32 (N,640) features.')
        self.shape=source.shape
        self.compact=compact
        if compact:
            if len(source)%196: raise ValueError('Expected complete 196-window recordings.')
            storage_shape=(len(source)//196*200,128)
        else: storage_shape=source.shape
        self.storage_shape=storage_shape
        self.handle=tf.raw_ops.VarHandleOp(dtype=tf.float32,shape=storage_shape,
                                          shared_name='feature_cache_'+uuid.uuid4().hex)
        temporary=tf.raw_ops.Empty(shape=list(storage_shape),dtype=tf.float32,init=False)
        tf.raw_ops.AssignVariableOp(resource=self.handle,value=temporary)
        del temporary;gc.collect()
        if compact: chunk_rows=196*64
        for start in range(0,len(source),chunk_rows):
            stop=min(start+chunk_rows,len(source))
            chunk=np.ascontiguousarray(source[start:stop],dtype=np.float32)
            if not np.isfinite(chunk).all(): raise ValueError('Invalid cache input.')
            if compact:
                recordings=chunk.reshape(-1,196,5,128)
                base=np.empty((len(recordings),200,128),dtype=np.float32)
                base[:,:5]=recordings[:,0]
                base[:,5:]=recordings[:,1:,4]
                offsets=np.arange(196)[:,None]+np.arange(5)[None,:]
                if not np.array_equal(base[:,offsets,:].reshape(chunk.shape),chunk):
                    raise ValueError('Overlapping frames are not losslessly reconstructible.')
                chunk=base.reshape(-1,128)
                storage_start=start//196*200;storage_stop=storage_start+len(chunk);columns=128
            else: storage_start,storage_stop,columns=start,stop,640
            tf.raw_ops.ResourceStridedSliceAssign(ref=self.handle,begin=[storage_start,0],end=[storage_stop,columns],strides=[1,1],value=chunk)
            check=tf.raw_ops.ResourceGather(resource=self.handle,indices=np.arange(storage_start,storage_stop,dtype=np.int64),dtype=tf.float32).numpy()
            if not np.array_equal(check,chunk): raise ValueError('Resident cache copy mismatch.')
            del check,chunk
            if hasattr(source,'_mmap') and hasattr(source._mmap,'madvise'):
                try: source._mmap.madvise(mmap.MADV_DONTNEED)
                except OSError: pass
        self.ready=True


def make_resident_dataset(features,indices,batch_size=512):
    import tensorflow as tf
    indices=np.asarray(indices,dtype=np.int64)
    if not features.ready or len(indices)==0 or indices.min()<0 or indices.max()>=features.shape[0]:
        raise ValueError('Invalid resident cache indices.')
    def load(values):
        if features.compact:
            starts=(values//196)*200+values%196
            selected=starts[:,None]+tf.range(5,dtype=tf.int64)[None,:]
            batch=tf.raw_ops.ResourceGather(resource=features.handle,indices=selected,dtype=tf.float32)
            batch=tf.reshape(batch,[-1,640])
        else:
            batch=tf.raw_ops.ResourceGather(resource=features.handle,indices=values,dtype=tf.float32)
        batch.set_shape([None,640]);return batch,batch
    options=tf.data.Options();options.experimental_deterministic=True
    options.threading.private_threadpool_size=1;options.threading.max_intra_op_parallelism=1
    return tf.data.Dataset.from_tensor_slices(indices).batch(batch_size,drop_remainder=False).map(load,num_parallel_calls=1).with_options(options).prefetch(1)
