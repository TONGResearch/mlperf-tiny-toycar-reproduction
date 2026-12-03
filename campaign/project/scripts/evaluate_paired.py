"""Complete, fixed-condition exploratory paired deployment evaluation."""
import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--conversion-run-id',required=True)
parser.add_argument('--keras-evaluation-run-id',required=True)
parser.add_argument('--run-id',required=True)
parser.add_argument('--include-noise',action='store_true')
parser.add_argument('--noise-only',action='store_true')
parser.add_argument('--noise-seed',type=int,default=20261125)
parser.add_argument('--variants',nargs='+',choices=['fp32','int8'],default=['fp32','int8'])
args=parser.parse_args()
if args.include_noise and args.noise_only:raise ValueError('Choose all conditions or noise-only.')
if len(set(args.variants))!=len(args.variants):raise ValueError('Duplicate variants.')
if any(Path(v).name!=v or v in ('.','..') for v in [args.run_id,args.conversion_run_id,args.keras_evaluation_run_id]):
    raise ValueError('Unsafe run ID.')
root=Path(__file__).resolve().parents[1]
conversion=root/'runs'/args.conversion_run_id
conversion_summary=json.loads((conversion/'summary.json').read_text())
conversion_protocol=json.loads((conversion/'protocol.json').read_text())
assert conversion_summary['status']=='completed' and conversion_summary['no_float_fallback']
reference_run=root/'runs'/args.keras_evaluation_run_id
reference_metadata=json.loads((reference_run/'metadata.json').read_text())
training_config=json.loads((root/'runs'/conversion_protocol['training_run_id']/'configuration.json').read_text())
assert reference_metadata['status']=='completed' and reference_metadata['n_failed']==0
assert reference_metadata['model_sha256']==conversion_protocol['model_sha256']
run=root/'runs'/args.run_id
run.mkdir(parents=True,exist_ok=False)
os.environ.update(TF_USE_LEGACY_KERAS='1',TF_CPP_MIN_LOG_LEVEL='2',
                  TF_NUM_INTRAOP_THREADS='1',TF_NUM_INTEROP_THREADS='1',
                  MPLCONFIGDIR=str(root/'cache/matplotlib'),NUMBA_CACHE_DIR=str(root/'cache/numba'))
os.chdir(run)
import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score
from paired_core import LiteRunner,extra_noise,audio_features
from streaming_core import atomic_json,sha256_file
from metrics_core import summarize
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
conditions=(['original','extra_awgn_20db','extra_awgn_10db'] if args.include_noise else
            ['extra_awgn_20db','extra_awgn_10db'] if args.noise_only else ['original'])
noise_seed=args.noise_seed
manifest_path=root/'data/development_test_manifest.json'
manifest=json.loads(manifest_path.read_text())
assert len(manifest)==2459 and all(x['split']=='test' and x['archive_checksum_verified'] for x in manifest)
assert sha256_file(manifest_path)==reference_metadata['test_manifest_sha256']
models={variant:conversion/f'paired_{variant}.tflite' for variant in args.variants}
for variant,path in models.items():
    assert sha256_file(path)==conversion_summary[f'{variant}_sha256']
protocol={'scope':'exploratory_paired_deployment_graph_comparison',
          'conditions_frozen_before_predictions':conditions,'noise_seed':noise_seed,
          'noise_rng':'PCG64_SeedSequence_seed_plus_little_endian_source_SHA256_words',
          'noise_rule':'normalize_empirical_Gaussian_power_to_whole_recording_SNR; same_noise_direction_across_strengths',
          'noise_precision':'mix_in_float64_then_cast_waveform_float32; measure_achieved_SNR_after_cast',
          'noise_clip_or_peak_normalization':False,'silence_policy':'leave_unchanged_and_mark_SNR_undefined',
          'n_noise_seeds':1,'noise_results_exploratory':True,'variants':args.variants,
          'same_features_for_both_models':True,
          'no_retraining_or_recalibration':True,
          'integer_rounding':'native_TFLite_QUANTIZE_builtin_v2_without_default_delegates_on_FP32_feature_matrix',
          'integer_interface_protocol':'runtime_quantize_v2',
          'input_range_metric':'fraction of FP32 features outside representable grid endpoints; actual int8 boundary fraction separate',
          'score':'mean_over_frames_of_mean_feature_squared_error_in_original_float64_feature_scale',
          'int8_error_attribution':'paired_int8_minus_paired_fp32; original_Keras_conversion_difference_separate',
          'original_keras_strict_gate_passed':conversion_summary['original_keras_strict_gate_passed'],
          'original_keras_task_qualification_passed':conversion_summary['original_keras_task_qualification_passed'],
          'training_run_id':conversion_protocol['training_run_id'],'training_seed':training_config['seed'],
          'conversion_run_id':args.conversion_run_id,'keras_evaluation_run_id':args.keras_evaluation_run_id,
          'source_model_sha256':conversion_protocol['model_sha256'],
          'model_sha256':{k:sha256_file(v) for k,v in models.items()},
          'test_manifest_sha256':sha256_file(manifest_path),
          'script_sha256':sha256_file(__file__),'paired_core_sha256':sha256_file(root/'scripts/paired_core.py'),
          'runtime':'TensorFlow_Lite_2.16.2_default_XNNPACK_when_available','threads':1,'batch':1,
          'in_memory_feature_validation':'exact_match_to_fixed_common_on_every_original_recording'}
atomic_json(run/'protocol.json',protocol)
metadata={'status':'running','n_recordings_planned':2459,'n_completed_recordings':0,'n_predictions':0,'n_failed':0,
          'expected_predictions':2459*len(conditions)*len(args.variants),
          'started_at':datetime.now(ZoneInfo('Asia/Kuala_Lumpur')).isoformat(),
          'environment':{p:importlib.metadata.version(p) for p in ['tensorflow','tf-keras','numpy','librosa','scikit-learn']}}
atomic_json(run/'metadata.json',metadata)
source=root/'upstream_tiny/benchmark/training/anomaly_detection/common.py'
spec=importlib.util.spec_from_file_location('fixed_common',source)
common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
runners={variant:LiteRunner(path,integer=variant=='int8') for variant,path in models.items()}
reference={row['recording_id']:row for row in csv.DictReader((reference_run/'predictions.csv').open())}
assert len(reference)==2459
fields=['run_id','model_variant','train_seed','condition','machine_id','recording_id','source_sha256','label','anomaly_score','status','error','input_elements','input_outside_grid','input_at_boundary']
noise_fields=['recording_id','source_sha256','condition','waveform_float32_sha256','silent_unchanged','achieved_snr_db','peak_abs','fraction_outside_pcm_unit_range']
rows=[];control_rows=[];started=time.perf_counter()
try:
    with (run/'predictions.csv').open('w',newline='') as stream,(run/'noise_audit.csv').open('w',newline='') as noise_stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        noise_writer=csv.DictWriter(noise_stream,fieldnames=noise_fields);noise_writer.writeheader()
        for index,item in enumerate(manifest):
            path=root/item['file_path']
            assert sha256_file(path)==item['sha256']
            audio,sr=common.file_load(str(path))
            assert audio.dtype==np.float32 and audio.ndim==1 and sr==16000
            original=common.file_to_vector_array(str(path),n_mels=128,frames=5,n_fft=1024,hop_length=512,power=2.0)
            assert np.array_equal(original,audio_features(audio,sr)), 'In-memory features differ.'
            for condition in conditions:
                if condition=='original':
                    waveform=audio
                    features=original
                    noise_stats={'silent_unchanged':False,'achieved_snr_db':None,'peak_abs':float(np.max(np.abs(audio))),
                                 'fraction_outside_pcm_unit_range':float(np.mean(np.abs(audio)>1.0))}
                else:
                    snr=20 if condition=='extra_awgn_20db' else 10
                    waveform,noise_stats=extra_noise(audio,item['sha256'],noise_seed,snr)
                    if noise_stats['achieved_snr_db'] is not None:
                        assert abs(noise_stats['achieved_snr_db']-snr)<1e-4
                    features=audio_features(waveform,sr)
                assert features.shape==(196,640) and np.isfinite(features).all()
                noise_writer.writerow(dict(recording_id=path.name,source_sha256=item['sha256'],condition=condition,
                    waveform_float32_sha256=hashlib.sha256(waveform.astype('<f4').tobytes()).hexdigest(),**noise_stats))
                for variant,runner in runners.items():
                    output,stats=runner.predict(features)
                    score=float(np.mean(np.mean(np.square(features-output),axis=1)))
                    assert math.isfinite(score)
                    row=dict(run_id=args.run_id,model_variant=variant,train_seed=training_config['seed'],condition=condition,
                        machine_id=item['machine_id'],recording_id=path.name,source_sha256=item['sha256'],
                        label=str(item['label']),anomaly_score=score,status='ok',error='',
                        input_elements=stats['n_elements'],input_outside_grid=stats['n_outside_grid'],input_at_boundary=stats['n_at_boundary'])
                    writer.writerow(row);rows.append(row)
                    if condition=='original' and variant=='fp32':
                        control=reference[path.name]
                        assert control['source_sha256']==item['sha256'] and control['label']==str(item['label'])
                        control_rows.append(dict(recording_id=path.name,keras_score=float(control['anomaly_score']),
                            paired_fp32_score=score,absolute_score_difference=abs(float(control['anomaly_score'])-score)))
            metadata.update(n_completed_recordings=index+1,n_predictions=len(rows),elapsed_seconds=time.perf_counter()-started)
            if (index+1)%100==0 or index+1==len(manifest):
                stream.flush();noise_stream.flush();atomic_json(run/'metadata.json',metadata)
                print(json.dumps({'recordings':index+1,'predictions':len(rows),'failed':0,'elapsed_seconds':metadata['elapsed_seconds']}),flush=True)
except Exception as error:
    metadata.update(status='failed',n_failed=1,error=repr(error),elapsed_seconds=time.perf_counter()-started)
    atomic_json(run/'metadata.json',metadata)
    raise
assert len(rows)==metadata['expected_predictions']
metrics=summarize(rows)
for row in metrics:
    if row['machine_id']=='macro':continue
    part=[x for x in rows if x['model_variant']==row['model_variant'] and x['condition']==row['condition'] and x['machine_id']==row['machine_id']]
    y=[int(x['label']) for x in part];scores=[x['anomaly_score'] for x in part]
    assert abs(row['roc_auc']-roc_auc_score(y,scores))<1e-12
    assert abs(row['standardized_pauc_0_1']-roc_auc_score(y,scores,max_fpr=.1))<1e-12
atomic_json(run/'metrics.json',metrics)
with (run/'metrics.csv').open('w',newline='') as stream:
    columns=list(dict.fromkeys(k for row in metrics for k in row))
    writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(metrics)
if control_rows:
    with (run/'keras_vs_paired_fp32.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(control_rows[0]));writer.writeheader();writer.writerows(control_rows)
metadata.update(status='completed',n_failed=0,metric_crosscheck='passed',n_exact_original_feature_matches=2459,
    elapsed_seconds=time.perf_counter()-started,ended_at=datetime.now(ZoneInfo('Asia/Kuala_Lumpur')).isoformat(),
    max_keras_to_fp32_recording_score_difference=max((x['absolute_score_difference'] for x in control_rows),default=None))
atomic_json(run/'metadata.json',metadata)
print(json.dumps([x for x in metrics if x['machine_id']=='macro'],indent=2),flush=True)
