"""Distinguish folding algebra from FP32 roundoff on the fixed training probe."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path

root=Path(__file__).resolve().parents[1]
run=root/'runs/20261125_mac-a_folding_precision_01'
run.mkdir(parents=True,exist_ok=False)
os.environ.update(TF_USE_LEGACY_KERAS='1',TF_CPP_MIN_LOG_LEVEL='2',
                  TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',
                  MPLCONFIGDIR=str(root/'cache/matplotlib'),NUMBA_CACHE_DIR=str(root/'cache/numba'))
os.chdir(run)
import numpy as np
import tensorflow as tf
source=root/'upstream_tiny/benchmark/training/anomaly_detection/common.py'
spec=importlib.util.spec_from_file_location('fixed_common',source)
common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
probe=json.loads((root/'data/conversion_probe_manifest.json').read_text())[0]
path=root/probe['file_path']
assert probe['split']=='train' and hashlib.sha256(path.read_bytes()).hexdigest()==probe['sha256']
data=common.file_to_vector_array(str(path),n_mels=128,frames=5,n_fft=1024,hop_length=512,power=2.0)
model=tf.keras.models.load_model(str(root/'models/ad01.h5'),compile=False)
inputs=data.astype(np.float32)
original=model(inputs,training=False).numpy()


def forward(dtype,folded):
    h=inputs.astype(dtype);skip=False;conditioning=[]
    for index,layer in enumerate(model.layers):
        if skip:
            skip=False;continue
        if isinstance(layer,tf.keras.layers.InputLayer):
            continue
        if isinstance(layer,tf.keras.layers.Dense):
            kernel,bias=[x.astype(dtype) for x in layer.get_weights()]
            if folded and index+1<len(model.layers) and isinstance(model.layers[index+1],tf.keras.layers.BatchNormalization):
                bn=model.layers[index+1]
                gamma,beta,mean,variance=[x.astype(dtype) for x in bn.get_weights()]
                scale=gamma/np.sqrt(variance+dtype(bn.epsilon))
                h=h@(kernel*scale)+beta+(bias-mean)*scale
                conditioning.append({'layer':layer.name,'minimum_variance':float(variance.min()),
                                     'maximum_abs_bn_scale':float(np.max(np.abs(scale)))})
                skip=True
            else:
                h=h@kernel+bias
        elif isinstance(layer,tf.keras.layers.BatchNormalization):
            gamma,beta,mean,variance=[x.astype(dtype) for x in layer.get_weights()]
            h=(h-mean)*(gamma/np.sqrt(variance+dtype(layer.epsilon)))+beta
        elif isinstance(layer,tf.keras.layers.Activation):
            assert layer.get_config()['activation']=='relu'
            h=np.maximum(h,dtype(0))
        else:
            raise ValueError(type(layer))
    return h,conditioning


unfold64,_=forward(np.float64,False)
fold64,conditioning=forward(np.float64,True)
unfold32,_=forward(np.float32,False)
fold32,_=forward(np.float32,True)
results={'scope':'training_side_precision_diagnostic','probe':probe,'bn_conditioning':conditioning,
         'float64_algebra_max_abs_difference':float(np.max(np.abs(unfold64-fold64))),
         'float32_numpy_algebra_max_abs_difference':float(np.max(np.abs(unfold32-fold32))),
         'keras_fp32_vs_float64_max_abs_difference':float(np.max(np.abs(original-unfold64))),
         'keras_fp32_vs_float64_mean_abs_difference':float(np.mean(np.abs(original-unfold64))),
         'float64_recording_score':float(np.mean(np.square(data-unfold64))),
         'keras_recording_score':float(np.mean(np.square(data-original))),
         'previous_strict_fp32_gate':'failed_preserved_not_relaxed',
         'float64_fold_algebra_check_passed':bool(np.allclose(unfold64,fold64,atol=1e-8,rtol=1e-10))}
(run/'precision_diagnostics.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results,indent=2),flush=True)
if not results['float64_fold_algebra_check_passed']:
    raise SystemExit('Float64 algebra still differs; investigate implementation.')
