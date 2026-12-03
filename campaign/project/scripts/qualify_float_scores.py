"""Audit task-score stability over all allowed normal training recordings.

This is a new, explicitly training-diagnostic-informed qualification, not a
retroactive pass of the failed strict elementwise gate. Thresholds are frozen
before this audit; development labels and detection metrics are not consulted.
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--float-run-id', required=True)
parser.add_argument('--precision-run-id', required=True)
parser.add_argument('--run-id', required=True)
args = parser.parse_args()
if any(Path(v).name != v or v in ('.', '..') for v in vars(args).values()):
    raise ValueError('Unsafe run ID.')
root = Path(__file__).resolve().parents[1]
source = root / 'runs' / args.float_run_id
precision = root / 'runs' / args.precision_run_id
float_protocol = json.loads((source / 'protocol.json').read_text())
precision_result = json.loads((precision / 'summary.json').read_text())
assert precision_result['float64_algebra_passed']
assert precision_result['source_float_run'] == args.float_run_id
run = root / 'runs' / args.run_id
run.mkdir(parents=True, exist_ok=False)
os.environ.update(TF_USE_LEGACY_KERAS='1', TF_CPP_MIN_LOG_LEVEL='2',
                  TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1')
import numpy as np
import tensorflow as tf
from streaming_core import atomic_json, sha256_file
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
training = root / 'runs' / float_protocol['training_run_id']
trained = json.loads((training / 'progress.json').read_text())
model_path = training / trained['model_file']
assert sha256_file(model_path) == float_protocol['model_sha256']
lite_path = source / 'corrected_fp32_fold.tflite'
lite_sha = sha256_file(lite_path)
source_summary = json.loads((source / 'summary.json').read_text())
strict_passed = source_summary['strict_corrected_fp32_gate_passed']
assert lite_sha == source_summary['tflite_sha256']['corrected_fp32_fold']
meta = json.loads((root / 'data/features/toycar_train_fp32.json').read_text())
manifest_path = root / 'data/full_training_manifest.json'
assert sha256_file(manifest_path) == meta['training_manifest_sha256']
selected = [x for x in json.loads(manifest_path.read_text()) if x['row_stop'] <= meta['train_row_stop']]
assert len(selected) == 6300 and all(x['label'] == 0 for x in selected)
diagnostic_ids = {x['recording_id'] for x in json.loads((source / 'probe_manifest.json').read_text())}
# These task-oriented thresholds do not claim elementwise equivalence. Both
# absolute and relative score limits must pass. Relative L2 also prevents
# relying on cancellation in the reconstruction score alone.
limits = {'max_absolute_recording_score_error': 1e-3,
          'max_relative_recording_score_error': 1e-4,
          'max_relative_output_l2_error': 1e-5}
protocol = {'protocol_id': 'training_informed_score_stability_v1',
            'created_at': datetime.now(ZoneInfo('Asia/Kuala_Lumpur')).isoformat(),
            'status': 'frozen_before_audit', 'source_float_run': args.float_run_id,
            'precision_run': args.precision_run_id,
            'scope': '6300_normal_training_recordings_including_6286_not_in_diagnostic',
            'limits': limits,
            'rationale': 'Score error <0.01 percent with absolute cap 0.001; output relative L2 <=1e-5. Chosen after 14 training-only precision probes, before broad audit and INT8/test comparison.',
            'strict_elementwise_gate': 'passed' if strict_passed else 'failed_preserved_not_overridden',
            'not_original_preregistered_acceptance': True,
            'test_or_validation_inputs_used': 0,
            'model_sha256': trained['model_sha256'], 'fp32_tflite_sha256': lite_sha,
            'script_sha256': sha256_file(__file__), 'manifest_sha256': sha256_file(manifest_path),
            'delegate': 'default_XNNPACK_when_available', 'threads': 1, 'tflite_batch': 1}
atomic_json(run / 'protocol.json', protocol)
assert sha256_file(root / meta['cache_file']) == meta['cache_sha256']
cache = np.load(root / meta['cache_file'], mmap_mode='r')
model = tf.keras.models.load_model(str(model_path), compile=False)
interpreter = tf.lite.Interpreter(model_path=str(lite_path), num_threads=1)
interpreter.allocate_tensors()
incoming, outgoing = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
assert incoming['dtype'] == outgoing['dtype'] == np.float32
fields = ['recording_id', 'machine_id', 'in_initial_diagnostic', 'keras_score', 'fp32_tflite_score',
          'absolute_score_error', 'relative_score_error', 'relative_output_l2_error', 'max_abs_output_error', 'passed']
worst = {name: 0.0 for name in fields[5:9]}
failed = []
started = time.perf_counter()
with (run / 'per_recording.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for index, item in enumerate(selected):
        x = np.array(cache[item['row_start']:item['row_stop']])
        reference = model(x, training=False).numpy()
        output = np.empty_like(x)
        for frame in range(len(x)):
            interpreter.set_tensor(incoming['index'], x[frame:frame+1])
            interpreter.invoke()
            output[frame:frame+1] = interpreter.get_tensor(outgoing['index'])
        assert np.isfinite(reference).all() and np.isfinite(output).all()
        x64, reference64, output64 = x.astype(np.float64), reference.astype(np.float64), output.astype(np.float64)
        a = float(np.mean(np.square(x64-reference64)))
        b = float(np.mean(np.square(x64-output64)))
        diff = output64-reference64
        absolute, relative = abs(a-b), abs(a-b)/max(a, np.finfo(float).tiny)
        l2 = float(np.linalg.norm(diff)/max(np.linalg.norm(reference64), np.finfo(float).tiny))
        passed = absolute <= limits['max_absolute_recording_score_error'] and relative <= limits['max_relative_recording_score_error'] and l2 <= limits['max_relative_output_l2_error']
        row = dict(recording_id=item['recording_id'], machine_id=item['machine_id'],
                   in_initial_diagnostic=item['recording_id'] in diagnostic_ids,
                   keras_score=a, fp32_tflite_score=b, absolute_score_error=absolute,
                   relative_score_error=relative, relative_output_l2_error=l2,
                   max_abs_output_error=float(np.max(np.abs(diff))), passed=passed)
        writer.writerow(row)
        for name in worst:
            worst[name] = max(worst[name], row[name])
        if not passed:
            failed.append(item['recording_id'])
        if (index+1)%100 == 0 or index+1 == len(selected):
            stream.flush()
            atomic_json(run / 'progress.json', {'processed': index+1, 'n_failed': len(failed), 'elapsed_seconds': time.perf_counter()-started, 'maxima': worst})
            print(json.dumps({'processed': index+1, 'failed': len(failed)}), flush=True)
result = {'status': 'completed', 'score_qualification_passed': not failed,
          'n_recordings': len(selected), 'n_outside_initial_diagnostic': len(selected)-len(diagnostic_ids),
          'failed_recordings': failed, 'limits': limits, 'maxima': worst,
          'elapsed_seconds': time.perf_counter()-started,
          'strict_elementwise_gate_passed': strict_passed,
          'scope_warning': 'task-score stability qualification; not elementwise equivalence or original preregistration',
          'model_sha256': trained['model_sha256'], 'fp32_tflite_sha256': lite_sha}
atomic_json(run / 'summary.json', result)
print(json.dumps(result, indent=2), flush=True)
if failed:
    raise SystemExit('Task-score qualification failed.')
