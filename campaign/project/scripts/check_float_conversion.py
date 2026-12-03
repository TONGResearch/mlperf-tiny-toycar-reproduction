"""Training-side numerical diagnostic of the upstream Dense/BN folding."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run-id',required=True)
arguments=parser.parse_args()
if Path(arguments.run_id).name!=arguments.run_id or arguments.run_id in ('.','..'):
    raise ValueError('Unsafe run ID.')
RUN=ROOT/'runs'/arguments.run_id
RUN.mkdir(parents=True,exist_ok=False)
os.environ.update(TF_USE_LEGACY_KERAS='1',TF_CPP_MIN_LOG_LEVEL='2',
                  TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',
                  MPLCONFIGDIR=str(ROOT/'cache/matplotlib'),NUMBA_CACHE_DIR=str(ROOT/'cache/numba'))
os.chdir(RUN)
import numpy as np
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
source=ROOT/'upstream_tiny/benchmark/training/anomaly_detection/common.py'
spec=importlib.util.spec_from_file_location('reference_common',source)
common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
manifest_path=ROOT/'data/conversion_probe_manifest.json'
manifest=json.loads(manifest_path.read_text())
assert len(manifest)==1 and manifest[0]['split']=='train'
audio=ROOT/manifest[0]['file_path']
assert hashlib.sha256(audio.read_bytes()).hexdigest()==manifest[0]['sha256']
data=common.file_to_vector_array(str(audio),n_mels=128,frames=5,n_fft=1024,hop_length=512,power=2.0)
assert data.shape==(196,640) and np.isfinite(data).all()
inputs=data.astype(np.float32)
model=tf.keras.models.load_model(str(ROOT/'models/ad01.h5'),compile=False)
original=model(inputs,training=False).numpy()


def fold(corrected):
    initial=tf.keras.Input(shape=(640,),dtype=tf.float32)
    h=initial;skip=False;biases=[]
    for index,layer in enumerate(model.layers):
        if skip:
            skip=False;continue
        if isinstance(layer,tf.keras.layers.InputLayer):
            continue
        if isinstance(layer,tf.keras.layers.Dense):
            weights=layer.get_weights()
            if index+1<len(model.layers) and isinstance(model.layers[index+1],tf.keras.layers.BatchNormalization):
                kernel,bias=weights
                gamma,beta,mean,variance=model.layers[index+1].get_weights()
                epsilon=model.layers[index+1].epsilon
                multiplier=gamma/np.sqrt(variance+epsilon)
                folded_bias=beta+(bias-mean)*multiplier if corrected else beta-mean*multiplier
                weights=[kernel*multiplier,folded_bias]
                biases.append({'layer':layer.name,'max_abs_dense_bias':float(np.max(np.abs(bias)))})
                skip=True
            new_layer=tf.keras.layers.Dense.from_config(layer.get_config())
            h=new_layer(h);new_layer.set_weights(weights)
        elif isinstance(layer,tf.keras.layers.Activation):
            h=tf.keras.layers.Activation.from_config(layer.get_config())(h)
        else:
            raise ValueError(f'Unsupported layer for this linear reference graph: {type(layer)}')
    return tf.keras.Model(initial,h),biases


def compare(output):
    assert output.shape==original.shape and np.isfinite(output).all()
    return {'max_absolute_output_error':float(np.max(np.abs(output-original))),
            'mean_absolute_output_error':float(np.mean(np.abs(output-original))),
            'recording_score':float(np.mean(np.square(data-output)))}


def tflite_predict(path):
    interpreter=tf.lite.Interpreter(model_path=str(path),num_threads=1)
    interpreter.allocate_tensors()
    incoming=interpreter.get_input_details()[0]
    outgoing=interpreter.get_output_details()[0]
    if incoming['dtype']!=np.float32 or outgoing['dtype']!=np.float32:
        raise ValueError('This diagnostic accepts FP32 I/O only.')
    result=np.empty_like(inputs)
    for index in range(len(inputs)):
        interpreter.set_tensor(incoming['index'],inputs[index:index+1]);interpreter.invoke()
        result[index:index+1]=interpreter.get_tensor(outgoing['index'])
    return result


upstream,biases=fold(False)
corrected,_=fold(True)
result={'scope':'one_normal_training_recording_numerical_diagnostic_not_detection_evaluation',
        'probe':manifest[0],'probe_manifest_sha256':hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        'original_recording_score':float(np.mean(np.square(data-original))),
        'dense_biases':biases,'upstream_folded_float':compare(upstream(inputs,training=False).numpy()),
        'corrected_folded_float':compare(corrected(inputs,training=False).numpy()),
        'provided_fp32_tflite':compare(tflite_predict(ROOT/'models/ad01_fp32.tflite')),
        'original_reference_code_modified':False}
# The bound is fixed before interpreting conversion results; this is an
# engineering FP32 check on training-side inputs, not a benchmark rule.
result['corrected_float_tolerance']={'atol':1e-4,'rtol':1e-5}
result['corrected_folded_float_passed']=bool(np.allclose(original,corrected(inputs,training=False).numpy(),atol=1e-4,rtol=1e-5))
try:
    converter=tf.lite.TFLiteConverter.from_keras_model(corrected)
    converted=converter.convert()
    output=RUN/'corrected_fp32.tflite'
    output.write_bytes(converted)
    prediction=tflite_predict(output)
    result['corrected_fp32_tflite']=compare(prediction)
    result['corrected_fp32_tflite_sha256']=hashlib.sha256(converted).hexdigest()
    result['corrected_fp32_tflite_passed']=bool(np.allclose(original,prediction,atol=1e-4,rtol=1e-5))
except Exception as error:
    result['corrected_conversion_error']=repr(error)
(RUN/'diagnostics.json').write_text(json.dumps(result,indent=2)+'\n')
(RUN/'probe_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(result,indent=2),flush=True)
if not result['corrected_folded_float_passed'] or not result.get('corrected_fp32_tflite_passed'):
    raise SystemExit('Float consistency gate failed; inspect diagnostics before continuing.')
