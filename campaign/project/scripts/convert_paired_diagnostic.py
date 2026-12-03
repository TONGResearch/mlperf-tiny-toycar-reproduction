"""Build an exploratory FP32/INT8 pair from one audited folded float graph.

Failed original-Keras equivalence gates are explicitly retained. This pair
supports deployment-graph quantization analysis, not a claim that the complete
original-Keras-to-INT8 difference is caused only by quantization.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--float-run-id', required=True)
parser.add_argument('--score-audit-run-id', required=True)
parser.add_argument('--run-id', required=True)
parser.add_argument('--calibration-seed', type=int, default=17202611)
args = parser.parse_args()
if any(Path(v).name != v or v in ('.', '..') for v in [args.run_id,args.float_run_id,args.score_audit_run_id]):
    raise ValueError('Unsafe run ID.')
root = Path(__file__).resolve().parents[1]
source = root / 'runs' / args.float_run_id
audit = root / 'runs' / args.score_audit_run_id
float_result = json.loads((source / 'summary.json').read_text())
float_protocol = json.loads((source / 'protocol.json').read_text())
audit_result = json.loads((audit / 'summary.json').read_text())
assert audit_result['status'] == 'completed' and audit_result['n_recordings'] == 6300
run = root / 'runs' / args.run_id
run.mkdir(parents=True, exist_ok=False)
os.environ.update(TF_USE_LEGACY_KERAS='1', TF_CPP_MIN_LOG_LEVEL='2',
                  TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1',
                  MPLCONFIGDIR=str(root/'cache/matplotlib'))
import numpy as np
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as schema
from streaming_core import atomic_json, sha256_file
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
source_path = source / 'corrected_fp32_fold.tflite'
assert sha256_file(source_path) == float_result['tflite_sha256']['corrected_fp32_fold'] == audit_result['fp32_tflite_sha256']
meta = json.loads((root / 'data/features/toycar_train_fp32.json').read_text())
manifest_path = root / 'data/full_training_manifest.json'
assert sha256_file(manifest_path) == meta['training_manifest_sha256']
allowed = [x for x in json.loads(manifest_path.read_text()) if x['row_stop'] <= meta['train_row_stop']]
assert len(allowed) == 6300 and all(x['label'] == 0 for x in allowed)
seed = args.calibration_seed
rng = np.random.default_rng(seed)
calibration = []
for machine in sorted({x['machine_id'] for x in allowed}):
    group = [x for x in allowed if x['machine_id'] == machine]
    for index in sorted(rng.choice(len(group), size=32, replace=False).tolist()):
        item = group[index]
        frames = sorted(rng.choice(196, size=8, replace=False).tolist())
        calibration.append({**item, 'frame_indices': frames,
                            'feature_rows': [item['row_start']+frame for frame in frames]})
assert len(calibration) == 224
protocol = {'protocol_id': 'folded_graph_exploratory_int8_v1',
            'scope': 'exploratory_same_folded_graph_FP32_INT8_pair',
            'strict_original_keras_gate_passed': float_result['strict_corrected_fp32_gate_passed'],
            'original_keras_task_qualification_passed': audit_result['score_qualification_passed'],
            'failed_checks_not_relabelled': True,
            'analysis_boundary': 'INT8 minus paired FP32; original Keras minus FP32 is reported separately',
            'source_float_run': args.float_run_id, 'score_audit_run': args.score_audit_run_id,
            'training_run_id': float_protocol['training_run_id'],
            'source_fp32_sha256': sha256_file(source_path),
            'model_sha256': float_protocol['model_sha256'],
            'calibration_seed': seed, 'sampling_rng': 'NumPy_PCG64',
            'calibration_rule': '32 normal training recordings per seven IDs; 8 distinct frames per recording',
            'n_calibration_recordings': 224, 'n_calibration_frames': 1792,
            'n_validation_or_test_calibration': 0,
            'reference_calibration_deviation': 'reference uses every fifth row of all source data; this explicitly sampled subset excludes held-out validation',
            'calibration_manifest_sha256': None, 'script_sha256': sha256_file(__file__),
            'int8_io': True, 'supported_ops': 'TFLITE_BUILTINS_INT8',
            'tflite_threads': 1, 'delegate': 'default_XNNPACK_when_available'}
atomic_json(run/'calibration_manifest.json', calibration)
protocol['calibration_manifest_sha256'] = sha256_file(run/'calibration_manifest.json')
atomic_json(run/'protocol.json', protocol)
assert sha256_file(root/meta['cache_file']) == meta['cache_sha256']
cache = np.load(root/meta['cache_file'], mmap_mode='r')


def fc_graph(path):
    """Read constants and fused activations without relying on tensor names."""
    raw = Path(path).read_bytes()
    flat = schema.Model.GetRootAsModel(raw, 0)
    assert flat.SubgraphsLength() == 1
    graph = flat.Subgraphs(0)
    interpreter = tf.lite.Interpreter(model_path=str(path), num_threads=1,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    interpreter.allocate_tensors()
    layers, signatures = [], []
    for index in range(graph.OperatorsLength()):
        op = graph.Operators(index)
        assert flat.OperatorCodes(op.OpcodeIndex()).BuiltinCode() == schema.BuiltinOperator.FULLY_CONNECTED
        assert op.InputsLength() == 3 and op.OutputsLength() == 1
        weights = interpreter.get_tensor(op.Inputs(1))
        bias = interpreter.get_tensor(op.Inputs(2))
        assert weights.dtype == bias.dtype == np.float32
        options = schema.FullyConnectedOptions()
        table = op.BuiltinOptions()
        options.Init(table.Bytes, table.Pos)
        activation = options.FusedActivationFunction()
        assert activation in (schema.ActivationFunctionType.NONE, schema.ActivationFunctionType.RELU)
        layers.append((weights, bias, activation))
        signatures.append({'weights_shape': list(weights.shape),
                           'weights_sha256': hashlib.sha256(weights.tobytes()).hexdigest(),
                           'bias_sha256': hashlib.sha256(bias.tobytes()).hexdigest(),
                           'activation': int(activation), 'keep_num_dims': bool(options.KeepNumDims()),
                           'weights_format': int(options.WeightsFormat())})
    assert len(layers) == 10
    return layers, signatures


layers, source_signature = fc_graph(source_path)
h = initial = tf.keras.Input(shape=(640,), dtype=tf.float32)
for weights, bias, activation in layers:
    layer = tf.keras.layers.Dense(len(bias), activation='relu' if activation else None)
    h = layer(h)
    layer.set_weights([weights.T, bias])
model = tf.keras.Model(initial, h)
model.save(str(run/'paired_folded_model.h5'), include_optimizer=False)
fp32_bytes = tf.lite.TFLiteConverter.from_keras_model(model).convert()
fp32_path = run/'paired_fp32.tflite'
fp32_path.write_bytes(fp32_bytes)
_, regenerated_signature = fc_graph(fp32_path)
assert source_signature == regenerated_signature, 'FP32 constants/activations changed.'
atomic_json(run/'fp32_graph_signature.json', source_signature)


def representative():
    for item in calibration:
        for row in item['feature_rows']:
            assert row < meta['train_row_stop']
            yield [np.array(cache[row:row+1], dtype=np.float32)]


converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
quantized = converter.convert()
quantized_path = run/'paired_int8.tflite'
quantized_path.write_bytes(quantized)
interpreter = tf.lite.Interpreter(model_path=str(quantized_path), num_threads=1)
interpreter.allocate_tensors()
incoming, outgoing = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
assert incoming['dtype'] == outgoing['dtype'] == np.int8
assert incoming['shape'].tolist() == outgoing['shape'].tolist() == [1,640]
assert incoming['quantization'][0] > 0 and outgoing['quantization'][0] > 0
assert all(x['dtype'] != np.float32 for x in interpreter.get_tensor_details()), 'Unexpected float fallback.'
result = {'status': 'completed', 'scope': protocol['scope'],
          'original_keras_strict_gate_passed': float_result['strict_corrected_fp32_gate_passed'],
          'original_keras_task_qualification_passed': audit_result['score_qualification_passed'],
          'paired_fp32_functional_graph_equals_audited_source': True,
          'fp32_sha256': sha256_file(fp32_path), 'int8_sha256': sha256_file(quantized_path),
          'fp32_bytes': len(fp32_bytes), 'int8_bytes': len(quantized),
          'fp32_to_int8_file_size_ratio': len(fp32_bytes)/len(quantized),
          'input_quantization': {'scale': incoming['quantization'][0], 'zero_point': incoming['quantization'][1]},
          'output_quantization': {'scale': outgoing['quantization'][0], 'zero_point': outgoing['quantization'][1]},
          'n_calibration_recordings': len(calibration), 'n_calibration_frames': 1792,
          'no_float_fallback': True,
          'operations': [x['op_name'] for x in interpreter._get_ops_details()]}
atomic_json(run/'summary.json', result)
print(json.dumps(result, indent=2), flush=True)
