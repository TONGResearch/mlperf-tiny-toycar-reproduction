"""Rerun affected seed17 evaluations without modifying initial evidence."""
from pathlib import Path
import json,subprocess
root=Path(__file__).resolve().parents[1]
python=root/'.venv/bin/python';state_path=root/'logs/step5-integer-v2-replay-state.json'
state={'status':'running','stages':[],'reason':'replace custom rounding with installed native QUANTIZE; weights and noise definitions unchanged'}


def save():
    temp=state_path.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(state_path)


def run(name,script,arguments):
    state['current_stage']=name;save()
    log=root/'logs'/('step5-v2-'+name+'.log')
    with log.open('w') as stream:r=subprocess.run([str(python),str(root/'scripts'/script),*arguments],cwd=root,stdout=stream,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError(f'{name} failed: {log}')
    state['stages'].append({'name':name,'status':'completed'});save()


try:
    save();base=['--conversion-run-id','20261125_mac-a_paired_conversion_s17_01',
        '--keras-evaluation-run-id','20261125_mac-a_retrained_development_s17_01']
    run('main','evaluate_paired.py',base+['--run-id','20261125_mac-a_paired_noise_s17_02','--include-noise'])
    run('bootstrap','analyze_paired.py',['--run-id','20261125_mac-a_paired_noise_s17_02'])
    for seed in [20261126,20261127]:
        run('noise-'+str(seed),'evaluate_paired.py',base+['--run-id',f'20261125_mac-a_paired_noise_s17_n{seed}_02','--noise-only','--noise-seed',str(seed)])
    for calibration in [17202612,17202613]:
        run('calibration-'+str(calibration),'evaluate_paired.py',[
            '--conversion-run-id',f'20261125_mac-a_paired_conversion_s17_c{calibration}_01',
            '--keras-evaluation-run-id','20261125_mac-a_retrained_development_s17_01',
            '--run-id',f'20261125_mac-a_calibration_sensitivity_s17_c{calibration}_02','--variants','int8'])
    state.update(status='completed',current_stage='native_interface_replay_complete');save()
except BaseException as error:
    state.update(status='failed',error=repr(error));save();raise
