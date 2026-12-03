"""Plot a completed 100-epoch run, retaining loader-transition annotations."""
import argparse,json,os
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument('--run-id',required=True);args=parser.parse_args()
root=Path(__file__).resolve().parents[1];run=root/'runs'/args.run_id
p=json.loads((run/'progress.json').read_text());assert p['status']=='completed' and p['epochs_completed']==100
config=json.loads((run/'configuration.json').read_text())
history=p['history'];assert [x['epoch'] for x in history]==list(range(1,101))
origins=[x.get('origin_run',args.run_id) for x in history]
transitions=[history[i]['epoch'] for i in range(len(history)-1) if origins[i]!=origins[i+1]]
os.environ['MPLCONFIGDIR']=str(root/'cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
figure,ax=plt.subplots(figsize=(10,5),constrained_layout=True)
epochs=[x['epoch'] for x in history]
ax.plot(epochs,[x['loss'] for x in history],label='Training MSE',color='#176aa5')
ax.plot(epochs,[x['val_loss'] for x in history],label='Validation MSE',color='#d47d23')
ax.set(xlabel='Completed epoch',ylabel='Mean squared reconstruction error',yscale='log',
       title=f"ToyCar full normal-data training | seed {config['seed']} | fixed final epoch 100")
for epoch in transitions:ax.axvline(epoch,color='#94a3b8',linestyle=':',linewidth=1)
if transitions:
    ax.text(.98,.95,'Checkpoint continuations after epochs '+', '.join(map(str,transitions))+'\nModel, sample order and Adam state retained',
            transform=ax.transAxes,ha='right',va='top',fontsize=9,color='#475569')
ax.grid(alpha=.15);ax.legend(loc='center right');ax.spines[['top','right']].set_visible(False)
figure.savefig(run/'training_curves.png',dpi=180);figure.savefig(run/'training_curves.svg');plt.close(figure)
print(run/'training_curves.png')
