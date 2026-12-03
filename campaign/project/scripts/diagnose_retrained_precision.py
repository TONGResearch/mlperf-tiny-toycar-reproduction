"""High-precision and execution-order diagnosis on frozen training probes."""
import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--float-run-id', required=True)
parser.add_argument('--run-id', required=True)
parser.add_argument('--audit-run-id')
args = parser.parse_args()
if any(Path(v).name != v or v in ('.', '..') for v in vars(args).values() if v is not None):
    raise ValueError('Unsafe run ID.')
root = Path(__file__).resolve().parents[1]
source_run = root / 'runs' / args.float_run_id
protocol = json.loads((source_run / 'protocol.json').read_text())
probes = json.loads((source_run / 'probe_manifest.json').read_text())
if args.audit_run_id:
    audit=json.loads((root/'runs'/args.audit_run_id/'summary.json').read_text())
    assert audit['model_sha256']==protocol['model_sha256']
    extra=set(audit['failed_recordings'])-{x['recording_id'] for x in probes}
    probes += [x for x in json.loads((root/'data/full_training_manifest.json').read_text()) if x['recording_id'] in extra]
run = root / 'runs' / args.run_id
run.mkdir(parents=True, exist_ok=False)
os.environ.update(TF_USE_LEGACY_KERAS='1', TF_CPP_MIN_LOG_LEVEL='2',
                  TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1')
import numpy as np
import tensorflow as tf
from streaming_core import sha256_file, atomic_json
atomic_json(run/'probe_manifest.json',probes)
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
training = root / 'runs' / protocol['training_run_id']
trained = json.loads((training / 'progress.json').read_text())
model_path = training / trained['model_file']
assert sha256_file(model_path) == protocol['model_sha256']
model = tf.keras.models.load_model(str(model_path), compile=False)
cache = np.load(root / 'data/features/toycar_train_fp32.npy', mmap_mode='r')
interpreter = tf.lite.Interpreter(model_path=str(source_run / 'corrected_fp32_fold.tflite'), num_threads=1)
interpreter.allocate_tensors()
incoming, outgoing = interpreter.get_input_details()[0], interpreter.get_output_details()[0]


def forward64(inputs, folded):
    h = inputs.astype(np.float64)
    skip = False
    for index, layer in enumerate(model.layers):
        if skip:
            skip = False
            continue
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        if isinstance(layer, tf.keras.layers.Dense):
            kernel, bias = [v.astype(np.float64) for v in layer.get_weights()]
            if folded and index+1 < len(model.layers) and isinstance(
                    model.layers[index+1], tf.keras.layers.BatchNormalization):
                bn = model.layers[index+1]
                gamma, beta, mean, variance = [v.astype(np.float64) for v in bn.get_weights()]
                scale = gamma/np.sqrt(variance+bn.epsilon)
                h = h @ (kernel*scale) + (beta+(bias-mean)*scale)
                skip = True
            else:
                h = h @ kernel + bias
        elif isinstance(layer, tf.keras.layers.BatchNormalization):
            gamma, beta, mean, variance = [v.astype(np.float64) for v in layer.get_weights()]
            h = (h-mean)*(gamma/np.sqrt(variance+layer.epsilon))+beta
        elif isinstance(layer, tf.keras.layers.Activation):
            assert layer.get_config()['activation'] == 'relu'
            h = np.maximum(h, 0)
        else:
            raise ValueError(type(layer))
    return h


def error(reference, output, x):
    difference = output.astype(np.float64)-reference
    ref_score = np.mean(np.square(x.astype(np.float64)-reference))
    score = np.mean(np.square(x.astype(np.float64)-output))
    return {'max_abs_error': float(np.max(np.abs(difference))),
            'output_rmse': float(np.sqrt(np.mean(difference*difference))),
            'relative_output_l2_error': float(np.linalg.norm(difference)/np.linalg.norm(reference)),
            'score_abs_error': float(abs(score-ref_score)),
            'score_relative_error': float(abs(score-ref_score)/ref_score)}


conditioning = []
for layer in model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        gamma, beta, mean, variance = layer.get_weights()
        conditioning.append({'layer': layer.name, 'minimum_variance': float(variance.min()),
                             'maximum_abs_scale': float(np.max(np.abs(gamma/np.sqrt(variance+layer.epsilon))))})
rows = []
for item in probes:
    assert item['row_stop'] <= 1234800 and item['label'] == 0
    x = np.array(cache[item['row_start']:item['row_stop']])
    reference = forward64(x, False)
    folded64 = forward64(x, True)
    record_batch = model(x, training=False).numpy()
    # Using tf.function avoids thousands of eager per-layer dispatches. It
    # retains original layers and uses the same single-row input as TFLite.
    @tf.function(input_signature=[tf.TensorSpec([1,640],tf.float32)], autograph=False)
    def one_row(value):
        return model(value, training=False)
    single_batch = np.concatenate([one_row(x[i:i+1]).numpy() for i in range(len(x))])
    lite = np.empty_like(x)
    for index in range(len(x)):
        interpreter.set_tensor(incoming['index'], x[index:index+1])
        interpreter.invoke()
        lite[index:index+1] = interpreter.get_tensor(outgoing['index'])
    variants = {'float64_fold_algebra': error(reference, folded64, x),
                'keras_fp32_record_batch': error(reference, record_batch, x),
                'keras_fp32_single_row_graph': error(reference, single_batch, x),
                'corrected_fp32_tflite': error(reference, lite, x),
                'keras_single_vs_record_batch': error(record_batch, single_batch, x)}
    rows.append({'recording_id': item['recording_id'], 'variants': variants})
    print(json.dumps({'processed': len(rows)}), flush=True)
atomic_json(run / 'per_recording.json', rows)
summary = {name: {metric: max(row['variants'][name][metric] for row in rows)
                  for metric in rows[0]['variants'][name]}
           for name in rows[0]['variants']}
result = {'scope': 'training_only_high_precision_diagnostic', 'n_probes': len(rows),
          'strict_float_gate_remains_failed': not json.loads((source_run/'summary.json').read_text())['strict_corrected_fp32_gate_passed'], 'int8_performed': False,
          'source_float_run': args.float_run_id, 'model_sha256': protocol['model_sha256'],
          'script_sha256': sha256_file(__file__), 'bn_conditioning': conditioning,
          'variants': summary,
          'float64_algebra_passed': all(row['variants']['float64_fold_algebra']['max_abs_error'] < 1e-8 for row in rows)}
atomic_json(run / 'summary.json', result)
print(json.dumps(result, indent=2), flush=True)
if not result['float64_algebra_passed']:
    raise SystemExit('Float64 algebra failure.')
