"""Plot only completed, complete-development predictions; never a smoke subset."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run-id',required=True)
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
run=root/'runs'/args.run_id
metadata=json.loads((run/'metadata.json').read_text())
assert metadata['status']=='completed' and metadata['n_failed']==0
assert metadata['scope'] in ['complete_development_pretrained_evaluation','complete_retrained_development_evaluation']
os.environ['MPLCONFIGDIR']=str(root/'cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,roc_auc_score
with (run/'predictions.csv').open(newline='') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==2459 and all(r['status']=='ok' for r in rows)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
figure,axes=plt.subplots(2,2,figsize=(10.8,8.1),constrained_layout=True)
for machine,ax in zip(['01','02','03','04'],axes.flat):
    selected=[r for r in rows if r['machine_id']==machine]
    labels=[int(r['label']) for r in selected]
    scores=[float(r['anomaly_score']) for r in selected]
    fpr,tpr,_=roc_curve(labels,scores)
    auc=roc_auc_score(labels,scores)
    pauc=roc_auc_score(labels,scores,max_fpr=.1)
    ax.axvspan(0,.1,color='#2877b5',alpha=.08)
    ax.plot([0,1],[0,1],color='#b6bec6',linestyle='--',linewidth=1)
    ax.plot(fpr,tpr,color='#176aa5',linewidth=1.8)
    ax.set(xlim=(0,1),ylim=(0,1.015),xlabel='False positive rate',ylabel='True positive rate',
           title=f'ToyCar ID {machine} | AUC {auc:.5f}')
    ax.text(.98,.05,f'Standardized pAUC @ 0.1: {pauc:.5f}\nn = {len(selected)} recordings',
            transform=ax.transAxes,ha='right',va='bottom',fontsize=9,color='#334155')
    ax.grid(alpha=.16)
title='Official pretrained Keras model' if metadata['scope']=='complete_development_pretrained_evaluation' else 'From-scratch Keras model (final epoch 100)'
figure.suptitle(title+': ToyCar development evaluation',fontsize=14)
figure.savefig(run/'development_roc.png',dpi=170)
figure.savefig(run/'development_roc.svg')
plt.close(figure)
(run/'plot_provenance.json').write_text(json.dumps({'predictions_sha256':hashlib.sha256((run/'predictions.csv').read_bytes()).hexdigest(),'n_recordings':2459,'source_run':args.run_id},indent=2)+'\n')
print(run/'development_roc.png')
