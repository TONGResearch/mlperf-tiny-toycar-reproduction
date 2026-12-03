"""Training-only strict float gate for a completed final-epoch model.

The original pretrained diagnostic remains separate. No detection metrics,
test inputs, calibration or INT8 conversion are used here.
"""
import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import zipfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--training-run-id', required=True)
parser.add_argument('--run-id', required=True)
args = parser.parse_args()
if any(Path(v).name != v or v in ('.', '..') for v in vars(args).values()):
    raise ValueError('Unsafe run ID.')
root = Path(__file__).resolve().parents[1]
training = root / 'runs' / args.training_run_id
progress = json.loads((training / 'progress.json').read_text())
if progress['status'] != 'completed' or progress['epochs_completed'] != 100:
    raise ValueError('A completed final epoch-100 model is required.')
run = root / 'runs' / args.run_id
run.mkdir(parents=True, exist_ok=False)
os.environ.update(TF_USE_LEGACY_KERAS='1', TF_CPP_MIN_LOG_LEVEL='2',
                  TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1',
                  MPLCONFIGDIR=str(root / 'cache/matplotlib'),
                  NUMBA_CACHE_DIR=str(root / 'cache/numba'))
os.chdir(run)
import numpy as np
import tensorflow as tf
from streaming_core import atomic_json, sha256_file

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
model_path = training / progress['model_file']
assert sha256_file(model_path) == progress['model_sha256']
cache_meta_path = root / 'data/features/toycar_train_fp32.json'
cache_meta = json.loads(cache_meta_path.read_text())
manifest_path = root / 'data/full_training_manifest.json'
assert sha256_file(manifest_path) == cache_meta['training_manifest_sha256']
manifest = json.loads(manifest_path.read_text())
allowed = [x for x in manifest if x['row_stop'] <= cache_meta['train_row_stop']]
assert len(allowed) == 6300 and all(x['label'] == 0 for x in allowed)
selected = []
for machine_id in sorted({x['machine_id'] for x in allowed}):
    group = [x for x in allowed if x['machine_id'] == machine_id]
    selected.extend([group[0], group[len(group)//2]])
assert len(selected) == 14
protocol = {
    'scope': 'normal_training_only_float_diagnostic',
    'training_run_id': args.training_run_id,
    'model_sha256': progress['model_sha256'],
    'probe_rule': 'first_and_midpoint_training_recording_in_each_of_seven_IDs',
    'strict_elementwise_bound': {'atol': 1e-4, 'rtol': 1e-5},
    'bound_origin': 'unchanged_from_pretrained_diagnostic',
    'test_or_validation_inputs_used': 0,
    'quantization_performed': False,
    'variants': ['upstream_omits_bias', 'corrected_fp32_fold',
                 'corrected_float64_coefficients_cast_fp32', 'direct_keras_converter'],
    'gate_definition': 'every element of every selected recording passes',
    'fingerprints': {'script': sha256_file(__file__),
                     'manifest': sha256_file(manifest_path),
                     'cache_metadata': sha256_file(cache_meta_path)},
}
atomic_json(run / 'protocol.json', protocol)
atomic_json(run / 'probe_manifest.json', selected)
cache_path = root / cache_meta['cache_file']
assert sha256_file(cache_path) == cache_meta['cache_sha256']
cache = np.load(cache_path, mmap_mode='r')
spec = importlib.util.spec_from_file_location(
    'fixed_common', root / 'upstream_tiny/benchmark/training/anomaly_detection/common.py')
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)
model = tf.keras.models.load_model(str(model_path), compile=False)


def fold(corrected, coefficient_dtype):
    h = initial = tf.keras.Input(shape=(640,), dtype=tf.float32)
    skip = False
    for index, layer in enumerate(model.layers):
        if skip:
            skip = False
            continue
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        if isinstance(layer, tf.keras.layers.Dense):
            weights = layer.get_weights()
            if index + 1 < len(model.layers) and isinstance(
                    model.layers[index+1], tf.keras.layers.BatchNormalization):
                kernel, bias = [v.astype(coefficient_dtype) for v in weights]
                bn = model.layers[index+1]
                gamma, beta, mean, variance = [v.astype(coefficient_dtype) for v in bn.get_weights()]
                scale = gamma / np.sqrt(variance + coefficient_dtype(bn.epsilon))
                folded_bias = beta + (bias-mean)*scale if corrected else beta-mean*scale
                weights = [(kernel*scale).astype(np.float32), folded_bias.astype(np.float32)]
                skip = True
            new = tf.keras.layers.Dense.from_config(copy.deepcopy(layer.get_config()))
            h = new(h)
            new.set_weights(weights)
        elif isinstance(layer, tf.keras.layers.Activation):
            h = tf.keras.layers.Activation.from_config(copy.deepcopy(layer.get_config()))(h)
        else:
            raise ValueError(f'Unsupported layer: {type(layer)}')
    return tf.keras.Model(initial, h)


models = {'upstream_omits_bias': fold(False, np.float32),
          'corrected_fp32_fold': fold(True, np.float32),
          'corrected_float64_coefficients_cast_fp32': fold(True, np.float64)}
interpreters = {}
conversion_errors = {}
for name, candidate in {**models, 'direct_keras_converter': model}.items():
    try:
        converted = tf.lite.TFLiteConverter.from_keras_model(candidate).convert()
        path = run / (name + '.tflite')
        path.write_bytes(converted)
        interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=1)
        interpreter.allocate_tensors()
        incoming, outgoing = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
        assert incoming['dtype'] == outgoing['dtype'] == np.float32
        assert incoming['shape'].tolist() == [1, 640]
        interpreters[name] = interpreter
    except Exception as error:
        conversion_errors[name] = repr(error)


def lite(interpreter, inputs):
    incoming, outgoing = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    outputs = np.empty_like(inputs)
    for index in range(len(inputs)):
        interpreter.set_tensor(incoming['index'], inputs[index:index+1])
        interpreter.invoke()
        outputs[index:index+1] = interpreter.get_tensor(outgoing['index'])
    return outputs


def compare(reference, candidate, features):
    assert reference.shape == candidate.shape and np.isfinite(candidate).all()
    absolute = np.abs(candidate.astype(np.float64)-reference)
    bound = 1e-4 + 1e-5*np.abs(reference.astype(np.float64))
    return {'max_abs_error': float(absolute.max()),
            'mean_abs_error': float(absolute.mean()),
            'elements_outside_bound': int(np.count_nonzero(absolute > bound)),
            'strict_pass': bool(np.all(absolute <= bound)),
            'recording_score': float(np.mean(np.mean(np.square(features-candidate), axis=1))),
            'recording_score_abs_difference': float(abs(
                np.mean(np.mean(np.square(features-candidate), axis=1)) -
                np.mean(np.mean(np.square(features-reference), axis=1))))}


rows = []
with tempfile.TemporaryDirectory(dir=run) as temporary:
    for item in selected:
        with zipfile.ZipFile(root / 'data' / item['archive']) as archive:
            raw = archive.read(item['archive_member'])
        audio = Path(temporary) / item['recording_id']
        audio.write_bytes(raw)
        assert sha256_file(audio) == item['sha256']
        features = common.file_to_vector_array(str(audio), n_mels=128, frames=5,
                                               n_fft=1024, hop_length=512, power=2.0)
        inputs = features.astype(np.float32)
        assert np.array_equal(inputs, cache[item['row_start']:item['row_stop']])
        reference = model(inputs, training=False).numpy()
        variants = {name: compare(reference, candidate(inputs, training=False).numpy(), features)
                    for name, candidate in models.items()}
        variants.update({name+'_tflite': compare(reference, lite(interpreter, inputs), features)
                         for name, interpreter in interpreters.items()})
        row = {'recording_id': item['recording_id'], 'machine_id': item['machine_id'],
               'keras_score': float(np.mean(np.mean(np.square(features-reference), axis=1))),
               'variants': variants}
        rows.append(row)
        atomic_json(run / 'per_recording_diagnostics.json', rows)
        print(json.dumps({'processed': len(rows), 'recording_id': item['recording_id']}), flush=True)
summary = {}
for name in rows[0]['variants']:
    results = [row['variants'][name] for row in rows]
    summary[name] = {'strict_pass': all(x['strict_pass'] for x in results),
                     'max_abs_error': max(x['max_abs_error'] for x in results),
                     'elements_outside_bound': sum(x['elements_outside_bound'] for x in results),
                     'max_recording_score_abs_difference': max(x['recording_score_abs_difference'] for x in results)}
result = {'status': 'completed', 'n_training_probes': len(rows),
          'conversion_errors': conversion_errors, 'variants': summary,
          'tflite_sha256': {name: sha256_file(run / (name+'.tflite')) for name in interpreters},
          'strict_corrected_fp32_gate_passed': bool(
              summary['corrected_fp32_fold']['strict_pass'] and
              summary.get('corrected_fp32_fold_tflite', {}).get('strict_pass', False)),
          'historical_pretrained_strict_failure_preserved': True,
          'original_model_unchanged': sha256_file(model_path) == progress['model_sha256']}
atomic_json(run / 'summary.json', result)
print(json.dumps(result, indent=2), flush=True)
if not result['strict_corrected_fp32_gate_passed']:
    raise SystemExit('Strict float gate failed; INT8 remains blocked pending diagnosis.')
