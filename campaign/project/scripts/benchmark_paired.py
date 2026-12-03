"""One-thread Mac CPU runtime timings; not MCU, energy or full-pipeline speed."""
import argparse
import json
import os
from pathlib import Path
import time

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--conversion-run-id',required=True)
parser.add_argument('--output-suffix',default='')
args=parser.parse_args()
if Path(args.conversion_run_id).name!=args.conversion_run_id or args.conversion_run_id in ('.','..'):
    raise ValueError('Unsafe run ID.')
root=Path(__file__).resolve().parents[1]
run=root/'runs'/args.conversion_run_id
if args.output_suffix and (Path(args.output_suffix).name!=args.output_suffix or args.output_suffix in ('.','..')):raise ValueError('Unsafe output suffix.')
suffix='_'+args.output_suffix if args.output_suffix else ''
result_path=run/f'runtime_benchmark{suffix}.json'
if result_path.exists():raise ValueError('Timing results already exist.')
os.environ.update(TF_USE_LEGACY_KERAS='1',TF_CPP_MIN_LOG_LEVEL='2',
                  TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',MPLCONFIGDIR=str(root/'cache/matplotlib'))
import numpy as np
import tensorflow as tf
from paired_core import LiteRunner,quantize_int8
from streaming_core import atomic_json,sha256_file
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
summary=json.loads((run/'summary.json').read_text())
calibration=json.loads((run/'calibration_manifest.json').read_text())
cache=np.load(root/'data/features/toycar_train_fp32.npy',mmap_mode='r')
indices=[row for item in calibration for row in item['feature_rows']]
features=np.array(cache[indices],dtype=np.float32)
runners={v:LiteRunner(run/f'paired_{v}.tflite',integer=v=='int8') for v in ['fp32','int8']}
prepared={'fp32':features,'int8':quantize_int8(features,*runners['int8'].input['quantization'])[0]}
settings={'scope':'Mac_CPU_TFLite_runtime_only','threads':1,'batch_size':1,
          'warmup_per_variant':200,'measured_per_variant':5000,'blocks':10,'calls_per_block':500,
          'order':'alternate_first_variant_each_block','timer':'perf_counter_ns',
          'timed_operations':'set_tensor + invoke + get_tensor',
          'excluded':'feature extraction, external quantization, dequantization and score calculation',
          'delegate':'default_XNNPACK_when_available','script_sha256':sha256_file(__file__)}
settings['external_preprocessing']='native_TFLite_QUANTIZE_v2; excluded from timing'
atomic_json(run/f'runtime_benchmark_protocol{suffix}.json',settings)


def invoke(variant,index):
    runner=runners[variant]
    x=prepared[variant][index%len(features):index%len(features)+1]
    runner.interpreter.set_tensor(runner.input['index'],x)
    runner.interpreter.invoke()
    runner.interpreter.get_tensor(runner.output['index'])


for v in runners:
    assert sha256_file(run/f'paired_{v}.tflite')==summary[f'{v}_sha256']
    for i in range(200):invoke(v,i)
samples={v:[] for v in runners}
for block in range(10):
    for variant in (['fp32','int8'] if block%2==0 else ['int8','fp32']):
        for i in range(500):
            start=time.perf_counter_ns();invoke(variant,block*500+i)
            samples[variant].append(time.perf_counter_ns()-start)
result={'settings':settings,'variants':{}}
for variant,values in samples.items():
    microseconds=np.array(values)/1000.
    result['variants'][variant]={'n':len(values),'median_microseconds':float(np.median(microseconds)),
        'p95_microseconds':float(np.percentile(microseconds,95)),
        'operations':[x['op_name'] for x in runners[variant].interpreter._get_ops_details()]}
atomic_json(result_path,result)
atomic_json(run/f'runtime_timing_samples_ns{suffix}.json',samples)
print(json.dumps(result,indent=2))
