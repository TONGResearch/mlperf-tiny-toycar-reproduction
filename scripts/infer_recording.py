"""Replay paired model scores on one verified official development recording.

This is a new inference entry point. The archived campaign implementation and
its frozen experimental evidence remain separate from this replay receipt.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audio', required=True, type=Path)
    parser.add_argument('--seed', type=int, choices=[17, 18, 19], default=17)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Output exists; choose a new receipt path.')
    root = Path(__file__).resolve().parents[1]
    package = root / 'campaign'
    manifest = json.loads((package / 'data_provenance/development_test_manifest.json').read_text())
    digest = hashlib.sha256(args.audio.read_bytes()).hexdigest()
    matches = [item for item in manifest if item['sha256'] == digest]
    if len(matches) != 1:
        raise ValueError('Audio is not a unique recording in the fixed official test manifest.')
    truth = matches[0]
    recording = Path(truth['file_path']).name
    conversion = package / 'results' / f'20261125_mac-a_paired_conversion_s{args.seed}_01'
    original_id = f'20261125_mac-a_paired_noise_s{args.seed}_' + ('02' if args.seed == 17 else '01')
    index = json.loads((package / 'analysis/campaign_index.json').read_text())
    entry = next(item for item in index['runs'] if item['run_id'] == original_id)
    os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '1')
    os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(package / 'project/scripts'))
    import numpy as np
    import soundfile as sf
    from paired_core import LiteRunner, audio_features
    import tensorflow as tf

    audio, sample_rate = sf.read(args.audio, dtype='float32')
    if sample_rate != 16000 or audio.ndim != 1:
        raise ValueError('Expected the original 16 kHz mono audio; no resampling is performed.')
    features = audio_features(audio, sample_rate)
    if features.shape != (196, 640):
        raise ValueError('Unexpected feature dimensions for the fixed test recording.')
    with (package / 'results' / original_id / 'predictions.csv').open(newline='') as handle:
        stored = {
            row['model_variant']: float(row['anomaly_score'])
            for row in csv.DictReader(handle)
            if row['recording_id'] == recording and row['condition'] == 'original'
        }
    results = {}
    for variant in ['fp32', 'int8']:
        model = conversion / f'paired_{variant}.tflite'
        model_sha = hashlib.sha256(model.read_bytes()).hexdigest()
        if model_sha != entry['model_sha256'][variant]:
            raise ValueError('Model hash differs from the frozen campaign index.')
        runner = LiteRunner(model, integer=(variant == 'int8'))
        reconstruction, coverage = runner.predict(features)
        score = float(np.mean(np.mean(np.square(features - reconstruction), axis=1)))
        if not np.isfinite(score):
            raise ValueError('Nonfinite recording score.')
        results[variant] = {
            'model_sha256': model_sha,
            'anomaly_score': score,
            'archived_original_score': stored[variant],
            'absolute_difference_from_archive': abs(score - stored[variant]),
            'input_coverage': coverage,
        }
    receipt = {
        'scope': 'One verified recording replay; no AUC, training or MCU validation',
        'recording_id': recording, 'source_sha256': digest,
        'label': truth['label'], 'machine_id': truth['machine_id'],
        'training_seed': args.seed, 'condition': 'original',
        'tensorflow': tf.__version__, 'numpy': np.__version__,
        'python': sys.version.split()[0], 'results': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as handle:
        json.dump(receipt, handle, indent=2)
        handle.write('\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
