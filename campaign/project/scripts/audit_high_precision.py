"""Compare corrected FP32 deployment with the original architecture in FP64.

Retains failed Keras-FP32 comparison gates. The reference change is explicitly
training-diagnostic-informed; numeric task/output limits remain unchanged.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import time

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--float-run-id',required=True)
parser.add_argument('--run-id',required=True)
args=parser.parse_args()
if any(Path(v).name!=v or v in ('.','..') for v in vars(args).values()):raise ValueError('Unsafe run ID.')
root=Path(__file__).resolve().parents[1]
source=root/'runs'/args.float_run_id
source_protocol=json.loads((source/'protocol.json').read_text())
training=root/'runs'/source_protocol['training_run_id']
trained=json.loads((training/'progress.json').read_text())
run=root/'runs'/args.run_id;run.mkdir(parents=True,exist_ok=False)
os.environ.update(TF_USE_LEGACY_KERAS='1',TF_CPP_MIN_LOG_LEVEL='2',TF_NUM_INTRAOP_THREADS='1',
                  TF_NUM_INTEROP_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                  MPLCONFIGDIR=str(root/'cache/matplotlib'))
import numpy as np
import tensorflow as tf
from paired_core import LiteRunner
from streaming_core import atomic_json,sha256_file
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
assert sha256_file(training/trained['model_file'])==trained['model_sha256']==source_protocol['model_sha256']
model=tf.keras.models.load_model(str(training/trained['model_file']),compile=False)
meta=json.loads((root/'data/features/toycar_train_fp32.json').read_text())
manifest=json.loads((root/'data/full_training_manifest.json').read_text())
assert len(manifest)==7000 and all(x['label']==0 for x in manifest)
limits={'max_absolute_recording_score_error':1e-3,'max_relative_recording_score_error':1e-4,
        'max_relative_output_l2_error':1e-5,'max_float64_algebra_error':1e-8}
protocol={'reference':'original_Keras_architecture_Float64_arithmetic_on_exact_trained_FP32_weights_and_exact_model_inputs',
          'comparison':'corrected_fp32_tflite_default_XNNPACK_one_thread',
          'reference_selection':'after_17_training_diagnostics_show_Keras_FP32_batch196_itself_exceeds_output_L2_guard_against_FP64',
          'not_original_preregistration':True,'old_failed_gates_preserved':True,
          'task_and_output_numeric_limits':'unchanged_from_training_informed_qualification',
          'limits':limits,'n_train':6300,'n_validation':700,'n_test':0,
          'no_weight_data_or_model_selection':True,'model_sha256':trained['model_sha256'],
          'source_float_run':args.float_run_id,'script_sha256':sha256_file(__file__)}
atomic_json(run/'protocol.json',protocol)
assert sha256_file(root/meta['cache_file'])==meta['cache_sha256']
cache=np.load(root/meta['cache_file'],mmap_mode='r')
runner=LiteRunner(source/'corrected_fp32_fold.tflite',False)
# Precompute both FP64 representations from identical FP32 weights. No
# coefficients are fitted and no trained model file is modified.
unfolded=[];folded=[];skip=False
for index,layer in enumerate(model.layers):
    if isinstance(layer,tf.keras.layers.InputLayer):continue
    if isinstance(layer,tf.keras.layers.Dense):
        k,b=[x.astype(np.float64) for x in layer.get_weights()]
        unfolded.append(('dense',k,b))
        if index+1<len(model.layers) and isinstance(model.layers[index+1],tf.keras.layers.BatchNormalization):
            bn=model.layers[index+1];g,be,m,v=[x.astype(np.float64) for x in bn.get_weights()]
            scale=g/np.sqrt(v+bn.epsilon)
            folded.append(('dense',k*scale,be+(b-m)*scale))
        else:folded.append(('dense',k,b))
    elif isinstance(layer,tf.keras.layers.BatchNormalization):
        g,b,m,v=[x.astype(np.float64) for x in layer.get_weights()]
        unfolded.append(('bn',m,g/np.sqrt(v+layer.epsilon),b))
    elif isinstance(layer,tf.keras.layers.Activation):
        assert layer.get_config()['activation']=='relu'
        unfolded.append(('relu',));folded.append(('relu',))
    else:raise ValueError(type(layer))


def forward(x,layers):
    h=x.astype(np.float64)
    for layer in layers:
        if layer[0]=='dense':h=h@layer[1]+layer[2]
        elif layer[0]=='bn':h=(h-layer[1])*layer[2]+layer[3]
        else:h=np.maximum(h,0)
    return h


maxima={split:dict(algebra_max_abs=0.,absolute_score_error=0.,relative_score_error=0.,relative_output_l2_error=0.,max_abs_output_error=0.) for split in ['train','validation']}
failed=[];started=time.perf_counter()
fields=['recording_id','machine_id','split','fp64_score','fp32_tflite_score','algebra_max_abs','absolute_score_error','relative_score_error','relative_output_l2_error','max_abs_output_error','passed']
with (run/'per_recording.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
    for index,item in enumerate(manifest):
        x=np.array(cache[item['row_start']:item['row_stop']])
        ref=forward(x,unfolded);fold=forward(x,folded)
        out,_=runner.predict(x)
        assert np.isfinite(ref).all() and np.isfinite(fold).all()
        a=float(np.mean((x.astype(np.float64)-ref)**2));b=float(np.mean((x.astype(np.float64)-out)**2))
        algebra=float(np.max(np.abs(ref-fold)))
        absolute=abs(a-b);relative=absolute/max(a,np.finfo(float).tiny)
        l2=float(np.linalg.norm(out.astype(np.float64)-ref)/np.linalg.norm(ref))
        passed=algebra<=1e-8 and absolute<=1e-3 and relative<=1e-4 and l2<=1e-5
        split='train' if item['row_stop']<=meta['train_row_stop'] else 'validation'
        row=dict(recording_id=item['recording_id'],machine_id=item['machine_id'],split=split,
                 fp64_score=a,fp32_tflite_score=b,algebra_max_abs=algebra,absolute_score_error=absolute,
                 relative_score_error=relative,relative_output_l2_error=l2,
                 max_abs_output_error=float(np.max(np.abs(out.astype(np.float64)-ref))),passed=passed)
        writer.writerow(row)
        for key in maxima[split]:maxima[split][key]=max(maxima[split][key],row[key])
        if not passed:failed.append({'recording_id':item['recording_id'],'split':split})
        if (index+1)%100==0:
            stream.flush();progress={'processed':index+1,'failed':len(failed),'elapsed_seconds':time.perf_counter()-started,'maxima':maxima}
            atomic_json(run/'progress.json',progress);print(json.dumps({'processed':index+1,'failed':len(failed)}),flush=True)
result={'status':'completed','high_precision_qualification_passed':not failed,'failed_recordings':failed,
        'n_train':6300,'n_validation':700,'n_test':0,'limits':limits,'maxima':maxima,
        'original_strict_FP32_gate':'historical_result_preserved_not_relabelled',
        'reference_change':'training-diagnostic-informed; reported explicitly',
        'model_sha256':trained['model_sha256'],'elapsed_seconds':time.perf_counter()-started}
atomic_json(run/'summary.json',result);print(json.dumps(result,indent=2),flush=True)
if failed:raise SystemExit('FP64-reference qualification failed; preserve outcome.')
