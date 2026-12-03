"""Create paper-width figures using the established experiment plot runtime."""
import argparse,json,os
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument('--summary-run-id',required=True);args=parser.parse_args()
root=Path(__file__).resolve().parents[1];run=root/'runs'/args.summary_run_id
assert json.loads((run/'summary.json').read_text())['status']=='completed'
macro={(x['model_variant'],x['condition']):x for x in json.loads((run/'aggregate_metrics.json').read_text()) if x['machine_id']=='macro'}
conditions=['original','extra_awgn_20db','extra_awgn_10db']
destination=run/'report_figures';destination.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(root/'cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(8,3.4))
for m,ax in enumerate(axes):
    for v,color in [('fp32','#176d97'),('int8','#d37529')]:
        key='mean_roc_auc' if m==0 else 'mean_standardized_pauc_0_1'
        sd='sd_across_training_seeds_roc_auc' if m==0 else 'sd_across_training_seeds_pauc'
        ax.errorbar(range(3),[macro[v,c][key] for c in conditions],yerr=[macro[v,c][sd] for c in conditions],marker='o',lw=1.8,color=color,capsize=3,label=v.upper())
    low=min(.45,min(macro[v,c][key]-macro[v,c][sd] for v in ['fp32','int8'] for c in conditions)-.03)
    high=max(1.,max(macro[v,c][key]+macro[v,c][sd] for v in ['fp32','int8'] for c in conditions)+.03)
    ax.set_xticks(range(3),['Original','+20 dB','+10 dB']);ax.set_ylim(max(0.,low),high)
    ax.set_ylabel('Macro ROC AUC' if m==0 else 'Macro standardized pAUC');ax.grid(axis='y',alpha=.2)
axes[0].legend(fontsize=9);fig.tight_layout();fig.savefig(destination/'main_results.png',dpi=220);plt.close(fig)
print(destination/'main_results.png')
