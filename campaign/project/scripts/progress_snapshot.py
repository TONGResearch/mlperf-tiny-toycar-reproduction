"""Read-only compact progress for the active Mac campaign."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
out={'training':{}}
for seed in [18,19]:
    path=root/'runs'/f'20261125_mac-a_full_train_s{seed}_01/progress.json'
    if path.exists():
        data=json.loads(path.read_text());out['training'][str(seed)]=data['epochs_completed']
for name,key in [('step5-workflow-state.json','driver'),('step5-finalizer-state.json','finalizer')]:
    data=json.loads((root/'logs'/name).read_text())
    out[key]={'status':data['status'],'stage':data.get('current_stage')}
    if data.get('error'):out[key]['error']=data['error']
for seed in [18,19]:
    path=root/'runs'/f'20261125_mac-a_paired_noise_s{seed}_01/metadata.json'
    if path.exists():
        data=json.loads(path.read_text());out[f'matrix{seed}']={'status':data['status'],'recordings':data['n_completed_recordings'],'failed':data['n_failed']}
print(json.dumps(out))
