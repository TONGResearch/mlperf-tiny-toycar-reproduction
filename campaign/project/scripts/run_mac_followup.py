"""Durable Mac-only follow-up; no Windows, network or user action required."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

root=Path(__file__).resolve().parents[1]
python=root/'.venv/bin/python'
state_path=root/'logs/step5-workflow-state.json'
protocol=json.loads((root/'environment/protocol-mac-only-followup-v1.json').read_text())
state={'status':'running','protocol_id':protocol['protocol_id'],'stages':[],
       'started_at':datetime.now(ZoneInfo('Asia/Kuala_Lumpur')).isoformat(),'owned_processes':[]}


def save():
    state['updated_at']=datetime.now(ZoneInfo('Asia/Kuala_Lumpur')).isoformat()
    temporary=state_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(state_path)


def run(script,arguments,label,diagnostic_failure=None):
    log=root/'logs'/('step5-'+label+'.log')
    done={'label':label,'script':script,'arguments':arguments,'status':'running','log':str(log.relative_to(root))}
    state['stages'].append(done);state['current_stage']=label;save()
    with log.open('w') as stream:
        process=subprocess.run([str(python),str(root/'scripts'/script),*arguments],cwd=root,stdout=stream,stderr=subprocess.STDOUT)
    done['returncode']=process.returncode
    if process.returncode:
        if diagnostic_failure:
            result=json.loads((root/'runs'/diagnostic_failure[0]/'summary.json').read_text())
            if result.get('status')!='completed' or result.get(diagnostic_failure[1]) is not False:
                raise RuntimeError(f'Unexpected diagnostic failure: {label}')
            done['status']='completed_with_documented_failed_gate'
        else:raise RuntimeError(f'Stage failed: {label}; inspect {log}')
    else:done['status']='completed'
    save();print(json.dumps(done),flush=True)


def names(seed):
    suffix='03' if seed==17 else '01'
    return {'training':f'20261125_mac-a_full_train_s{seed}_{suffix}',
            'keras':f'20261125_mac-a_retrained_development_s{seed}_01',
            'float':f'20261125_mac-a_retrained_float_gate_s{seed}_01',
            'precision':f'20261125_mac-a_retrained_precision_s{seed}_01',
            'audit':f'20261125_mac-a_float_score_audit_s{seed}_01',
            'conversion':f'20261125_mac-a_paired_conversion_s{seed}_01',
            'matrix':f'20261125_mac-a_paired_noise_s{seed}_01'}


def extra_evaluations(seed):
    n=names(seed)
    for noise in protocol['noise_seeds'][1:]:
        run('evaluate_paired.py',['--conversion-run-id',n['conversion'],'--keras-evaluation-run-id',n['keras'],
             '--run-id',f'20261125_mac-a_paired_noise_s{seed}_n{noise}_01','--noise-only','--noise-seed',str(noise)],f'noise-s{seed}-n{noise}')
    for calibration in protocol['calibration_seeds'][1:]:
        conversion=f'20261125_mac-a_paired_conversion_s{seed}_c{calibration}_01'
        run('convert_paired_diagnostic.py',['--float-run-id',n['float'],'--score-audit-run-id',n['audit'],
             '--run-id',conversion,'--calibration-seed',str(calibration)],f'conversion-s{seed}-c{calibration}')
        run('evaluate_paired.py',['--conversion-run-id',conversion,'--keras-evaluation-run-id',n['keras'],
             '--run-id',f'20261125_mac-a_calibration_sensitivity_s{seed}_c{calibration}_01','--variants','int8'],
             f'calibration-eval-s{seed}-c{calibration}')


def evaluate_training(seed):
    n=names(seed)
    run('plot_training_curves.py',['--run-id',n['training']],f'training-curves-s{seed}')
    run('evaluate_retrained.py',['--training-run-id',n['training'],'--run-id',n['keras']],f'keras-eval-s{seed}')
    run('check_retrained_conversion.py',['--training-run-id',n['training'],'--run-id',n['float']],f'float-s{seed}',(n['float'],'strict_corrected_fp32_gate_passed'))
    run('diagnose_retrained_precision.py',['--float-run-id',n['float'],'--run-id',n['precision']],f'precision-s{seed}')
    run('qualify_float_scores.py',['--float-run-id',n['float'],'--precision-run-id',n['precision'],'--run-id',n['audit']],
        f'score-audit-s{seed}',(n['audit'],'score_qualification_passed'))
    run('convert_paired_diagnostic.py',['--float-run-id',n['float'],'--score-audit-run-id',n['audit'],'--run-id',n['conversion']],f'conversion-s{seed}')
    run('evaluate_paired.py',['--conversion-run-id',n['conversion'],'--keras-evaluation-run-id',n['keras'],'--run-id',n['matrix'],'--include-noise'],f'matrix-s{seed}')
    run('analyze_paired.py',['--run-id',n['matrix']],f'paired-bootstrap-s{seed}')
    extra_evaluations(seed)


training19=None
training19_log=None
try:
    save()
    extra_evaluations(17)
    state['current_stage']='waiting_for_external_seed18_training';save()
    while True:
        path=root/'runs'/names(18)['training']/'progress.json'
        progress=json.loads(path.read_text())
        state['training18_epochs_completed']=progress['epochs_completed'];save()
        if progress['status']=='completed':break
        if time.time()-path.stat().st_mtime>900:raise RuntimeError('Seed18 progress stale; inspect external training.')
        time.sleep(5)
    train19=root/'runs'/names(19)['training']
    if train19.exists():raise ValueError('Seed19 directory exists; do not overwrite.')
    training19_log=(root/'logs/step5-full-train-s19-01.log').open('w')
    training19=subprocess.Popen(['caffeinate','-i',str(python),str(root/'scripts/train_full_streamed.py'),
        '--run-id',names(19)['training'],'--seed','19','--resident-cache','--compact-cache'],cwd=root,stdout=training19_log,stderr=subprocess.STDOUT)
    state['owned_processes'].append({'role':'seed19_training','pid':training19.pid});save()
    evaluate_training(18)
    state['current_stage']='waiting_for_seed19_training';save()
    while training19.poll() is None:
        path=root/'runs'/names(19)['training']/'progress.json'
        if path.exists():
            state['training19_epochs_completed']=json.loads(path.read_text())['epochs_completed'];save()
        time.sleep(5)
    if training19.returncode:raise RuntimeError('Seed19 training failed; inspect log/checkpoint.')
    training19_log.close()
    evaluate_training(19)
    # Timing is deliberately deferred until no training/evaluation job remains.
    for seed in (18,19):run('benchmark_paired.py',['--conversion-run-id',names(seed)['conversion']],f'runtime-s{seed}')
    state.update(status='completed',current_stage='all_planned_computation_completed',
                 finished_at=datetime.now(ZoneInfo('Asia/Kuala_Lumpur')).isoformat())
    save();print('FOLLOWUP_COMPLETED',flush=True)
except BaseException as error:
    state.update(status='failed',error=repr(error));save()
    # Do not discard a concurrently training model. Record ownership so the
    # parent can inspect/continue its saved native optimizer checkpoints.
    if training19 is not None:state['training19_process_returncode']=training19.poll();save()
    raise
