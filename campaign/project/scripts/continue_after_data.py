"""Finish this active task after the in-progress verified data download.

This is a bounded foreground-workflow runner, not a scheduled automation.
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

root=Path(__file__).resolve().parents[1]
state=root/'logs/step2-workflow-state.json'
environment=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')


def update(stage,**fields):
    value={'stage':stage,'updated_at':datetime.now(ZoneInfo('Asia/Kuala_Lumpur')).isoformat(),**fields}
    state.write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(value),flush=True)


deadline=time.monotonic()+600
update('waiting_for_verified_development_data')
while not (root/'data/development_test_manifest.json').exists():
    if time.monotonic()>deadline:
        update('data_wait_deadline_exceeded')
        raise SystemExit('Development data was not ready within the bounded wait.')
    time.sleep(3)
verified=json.loads((root/'data/development_archive_manifest.json').read_text())
assert verified['official_md5_verified']
steps=[
    ('complete_pretrained_evaluation','evaluate_pretrained.py',
     ['--run-id','20261125_mac-a_pretrained_development_01'],'step2-full-pretrained.log'),
    ('small_from_scratch_training_pilot','train_pilot.py',
     ['--run-id','20261125_mac-a_training_pilot_01'],'step2-training-pilot.log'),
    ('plot_complete_development_results','plot_pretrained_results.py',
     ['--run-id','20261125_mac-a_pretrained_development_01'],'step2-plot.log')]
for stage,script,arguments,log in steps:
    update(stage,log=log)
    command=[sys.executable,str(root/'scripts'/script),*arguments]
    with (root/'logs'/log).open('w') as stream:
        result=subprocess.run(command,cwd=root,env=environment,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:
        update('stage_failed',failed_stage=stage,returncode=result.returncode,log=log)
        raise SystemExit(result.returncode)
update('completed_pretrained_evaluation_and_training_pilot')
