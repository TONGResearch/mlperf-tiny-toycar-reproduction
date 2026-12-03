"""Render an English research report using bundled document dependencies.

Run with the Codex bundled Python, after the complete campaign summary exists.
This consumes stored results only; it does not run or modify any experiment.
"""
import argparse,csv,json,html,os,subprocess
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,KeepTogether

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--summary-run-id',required=True)
parser.add_argument('--output',required=True,type=Path)
args=parser.parse_args()
root=Path(__file__).resolve().parents[1];run=root/'runs'/args.summary_run_id
summary=json.loads((run/'summary.json').read_text());assert summary['status']=='completed' and summary['n_predictions']==118032
aggregate=json.loads((run/'aggregate_metrics.json').read_text())
macro={(x['model_variant'],x['condition']):x for x in aggregate if x['machine_id']=='macro'}
original_change=macro['int8','original']['mean_roc_auc']-macro['fp32','original']['mean_roc_auc']
noise_auc_declines=all(macro[v,c]['mean_roc_auc']<macro[v,'original']['mean_roc_auc'] for v in ['fp32','int8'] for c in ['extra_awgn_20db','extra_awgn_10db'])
calibration_rows=list(csv.DictReader((run/'calibration_sensitivity.csv').open()))
calibration_spread=max(max(float(x['int8_roc_auc']) for x in calibration_rows if x['training_seed']==str(seed) and x['machine_id']=='macro')-
                       min(float(x['int8_roc_auc']) for x in calibration_rows if x['training_seed']==str(seed) and x['machine_id']=='macro') for seed in [17,18,19])
conditions=['original','extra_awgn_20db','extra_awgn_10db'];labels=['Original','Extra 20 dB','Extra 10 dB']
precision=[];strict=[];task=[];keras=[];training=[];bench=[];conversion=[]
for seed in [17,18,19]:
    path=root/'runs'/f'20261125_mac-a_high_precision_audit_s{seed}_01/summary.json'
    precision.append((seed,json.loads(path.read_text())))
    strict.append((seed,json.loads((root/'runs'/f'20261125_mac-a_retrained_float_gate_s{seed}_01/summary.json').read_text())))
    task.append((seed,json.loads((root/'runs'/f'20261125_mac-a_float_score_audit_s{seed}_01/summary.json').read_text())))
    keras.append((seed,json.loads((root/'runs'/f'20261125_mac-a_retrained_development_s{seed}_01/metrics.json').read_text())[-1]))
    training_name=f'20261125_mac-a_full_train_s{seed}_'+('03' if seed==17 else '01')
    training.append((seed,json.loads((root/'runs'/training_name/'progress.json').read_text())))
    c=root/'runs'/f'20261125_mac-a_paired_conversion_s{seed}_01'
    conversion.append((seed,json.loads((c/'summary.json').read_text())))
    timing='runtime_benchmark_runtimev2.json' if seed==17 else 'runtime_benchmark.json'
    bench.append((seed,json.loads((c/timing).read_text())))
refs=json.loads((root/'environment/report-references.json').read_text())['references']
pretrained=json.loads((root/'runs/20261125_mac-a_pretrained_development_01/metrics.json').read_text())[-1]
args.output.parent.mkdir(parents=True,exist_ok=True)
if args.output.exists():raise ValueError('Report output exists.')
# Plot in the established isolated experiment runtime. The bundled PDF runtime
# supplies ReportLab/pypdf but does not include Matplotlib.
subprocess.run([str(root/'.venv/bin/python'),str(root/'scripts/plot_report_figures.py'),
                '--summary-run-id',args.summary_run_id],check=True)
figure_dir=run/'report_figures';figure_dir.mkdir(exist_ok=True)
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='TitleX',fontName='Helvetica-Bold',fontSize=23,leading=27,textColor=colors.HexColor('#143c54'),spaceAfter=14))
styles.add(ParagraphStyle(name='SubX',fontSize=10,leading=14,textColor=colors.HexColor('#53646d'),spaceAfter=10))
styles.add(ParagraphStyle(name='BodyX',fontName='Helvetica',fontSize=9.5,leading=13.3,spaceAfter=8))
styles.add(ParagraphStyle(name='H1X',fontName='Helvetica-Bold',fontSize=16,leading=20,textColor=colors.HexColor('#143c54'),spaceAfter=11))
styles.add(ParagraphStyle(name='H2X',fontName='Helvetica-Bold',fontSize=10.5,leading=14,spaceBefore=5,spaceAfter=5))
styles.add(ParagraphStyle(name='SmallX',fontSize=8,leading=10.5,spaceAfter=6))
styles.add(ParagraphStyle(name='CodeX',fontName='Courier',fontSize=8.2,leading=11,spaceAfter=6))
story=[]
P=lambda text,style='BodyX':Paragraph(text,styles[style])


def add(text,style='BodyX'):story.append(P(text,style))


def table(rows,widths):
    data=[[P(html.escape(str(x)),'SmallX') for x in row] for row in rows]
    t=Table(data,colWidths=widths,hAlign='LEFT',repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8f0f4')),
        ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
        ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),5),
        ('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#a8bcc7')),
        ('LINEBELOW',(0,1),(-1,-1),.35,colors.HexColor('#dce4e8'))]))
    story.append(t);story.append(Spacer(1,9))


def page(title):story.append(PageBreak());add(title,'H1X')


add('Reproducing the MLPerf Tiny<br/>ToyCar anomaly detector','TitleX')
add('Compatibility reproduction, integer quantization and controlled added-noise evaluation<br/>Experiment campaign: 2026-11-25 | Mac-only computational workflow','SubX')
add('Three complete training runs and 118,032 predictions','H2X')
add('A fixed reference autoencoder was retrained from scratch for 100 epochs with each of three seeds. The full development test contains 2,459 recordings. FP32 and INT8 deployment graphs were compared on identical features, with three fixed additional-noise realizations and a separate three-sample calibration sensitivity study. Every required prediction completed; none was silently excluded.')
rows=[['Condition','FP32 AUC','INT8 AUC','FP32 pAUC','INT8 pAUC']]
for c,label in zip(conditions,labels):
    values=[]
    for key,sd in [('mean_roc_auc','sd_across_training_seeds_roc_auc'),('mean_standardized_pauc_0_1','sd_across_training_seeds_pauc')]:
        for v in ['fp32','int8']:values.append(f"{macro[v,c][key]:.4f} +/- {macro[v,c][sd]:.4f}")
    rows.append([label,*values])
table(rows,[77,107,107,107,107])
add('Mean +/- sample SD across training seeds 17, 18 and 19. For noisy conditions, metrics are first averaged over noise seeds within each training seed. pAUC is standardized at max_fpr=0.1. The 118,032 predictions are repeated evaluations of 2,459 distinct test recordings, not 118,032 independent sounds.','SmallX')
story.append(Image(str(figure_dir/'main_results.png'),width=505,height=214.6))
add('Interpretation and scope','H2X')
add(f"The original-condition INT8 minus FP32 mean AUC difference is {original_change:+.4f}. "+
    ('Macro AUC falls for both graphs under both added-noise strengths. ' if noise_auc_declines else 'Noise effects vary across graphs and conditions. ')+
    f"Original-condition AUC SD across training seeds is {macro['fp32','original']['sd_across_training_seeds_roc_auc']:.4f} for FP32 and {macro['int8','original']['sd_across_training_seeds_roc_auc']:.4f} for INT8; a single training run is insufficient to describe this variation.")
add('This documents a modern-environment reference-pipeline reproduction [1,2], not an official MLPerf submission. Noise and calibration follow-ups are exploratory. Failed historical checks and the separately declared FP64-reference audit remain visible. No novel detector, energy result or industrial deployment is claimed.')
page('1. Data, model and reproducibility protocol')
add('Task and data','H2X')
add('Only normal recordings are used to fit the autoencoder. Reconstruction error is an anomaly score, not a calibrated probability. ToyCar is obtained from the DCASE 2020 development and additional-training releases [3-7]. Dataset descriptions report existing environmental noise; the original condition is not called clean.')
add(f"As an evaluation control, the unchanged supplied ad01.h5 was first evaluated on all 2,459 recordings with zero failures: macro AUC {pretrained['roc_auc']:.6f}, standardized pAUC {pretrained['standardized_pauc_0_1']:.6f}. Per-ID metrics matched the supplied reference logs; per-recording comparisons are archived. This control validates the evaluation migration and is kept separate from newly initialized training runs.")
table([['Partition','Recordings','Machine IDs / rule'],['Training','6,300 normal','IDs 01-06: 1,000 each; ID 07: 300'],
       ['Validation','700 normal','Final 10% of the sorted concatenated feature array: ID 07 only'],
       ['Development test','2,459','IDs 01-04; 1,400 normal and 1,059 anomalous']], [95,105,305])
add('The validation split is intentionally preserved from the reference array-tail rule; it is not a balanced or stratified split. Uniform 196-window recordings make its boundary coincide with whole recordings. Raw-audio SHA256 sets are disjoint across all three partitions. Development test data are not used for fitting, calibration, checkpoint selection or stopping.')
add('Feature and network pipeline','H2X')
add('16 kHz mono audio -&gt; 128-bin Mel power spectrum (FFT 1024, hop 512) -&gt; log energy -&gt; fixed columns 50:250 -&gt; five adjacent frames -&gt; 196 inputs of 640 values per recording. The fixed crop, epsilon and feature ordering match common.py [2]. In-memory features were checked against the fixed extractor for every original test recording.')
add('Dense widths: 640 - 128 - 128 - 128 - 128 - 8 - 128 - 128 - 128 - 128 - 640. Each of the first nine Dense layers is followed by BatchNorm and ReLU; the output is linear. Training uses legacy Adam, MSE, batch 512 and 100 fixed epochs. The final model is always epoch 100, with 241,200 optimizer updates. No best test run is selected.')
add('Compatibility and memory adaptations','H2X')
add('Python 3.12.10, TensorFlow 2.16.2, tf-keras 2.16.0 and librosa 0.10.2.post1 replace the original dependency stack. Deterministic PCG64 epoch permutations differ from the original TensorLikeDataAdapter RNG. Training uses two CPU threads, one fit call per epoch and a retained optimizer. These differences prevent a claim of bitwise restoration of the original TF2.3 experiment.')
add('Exact repeated Mel-frame storage reduces the logical feature cache from 3,512,320,000 bytes to 716,800,000 bytes. All reconstructed windows were checked exactly. Controlled fits produced identical parameter updates and Adam state; checkpoint restoration produced an identical next update. Seed 17 continued across loader changes after epochs 28 and 29, retaining optimizer state. Subsequent seeds start directly with the validated compact loader.')
page('2. Numerical conversion audit')
add('Separate mathematical correctness from floating-point agreement','H2X')
add('The fixed conversion script omits the Dense bias from its BatchNorm fold [2]. An independent corrected implementation is kept separately from the unchanged upstream source. With scale = gamma / sqrt(var + epsilon), the correct parameters are:')
add('W_fold = W * scale<br/>b_fold = beta + (b - mean) * scale','CodeX')
add('For seed 17, omitting the bias produced output errors near 6.14 on normal-training probes. Correct folding was algebraically consistent in FP64. However, the initially chosen atol=1e-4, rtol=1e-5 elementwise FP32 comparison failed. This was a self-imposed engineering check, not an official MLPerf acceptance rule. A later task/output guard also failed for three seed-17 training recordings because relative output L2 exceeded 1e-5, although all recording-score limits passed. Both historical outcomes are retained.')
add('Reference diagnosis and qualification','H2X')
add('The outlier follow-up found that original Keras FP32 arithmetic itself can exceed the output-L2 guard relative to FP64; batch-one and batch-196 executions also differ. This supports a finite-precision / operation-order explanation. A new, explicitly training-diagnostic-informed audit therefore uses the original architecture in FP64 on the exact trained FP32 weights and inputs. The task/output numeric limits remain 0.001 absolute score error, 0.0001 relative score error and 0.00001 relative output L2; FP64 folded/unfolded algebra must agree within 1e-8. This is a changed reference, not a retroactive pass of the old check.')
rows=[['Train seed','FP64 audit','Worst output relative L2','Worst score absolute error']]
for seed,a in precision:
    worst_l2=max(x['relative_output_l2_error'] for x in a['maxima'].values())
    worst_score=max(x['absolute_score_error'] for x in a['maxima'].values())
    rows.append([seed,'PASS' if a['high_precision_qualification_passed'] else 'FAILED',f'{worst_l2:.3g}',f'{worst_score:.3g}'])
table(rows,[77,100,163,165])
add('Each row covers 6,300 normal training recordings and 700 held-out normal validation recordings; no test inputs enter this qualification. All per-recording values and failed historical checks are supplied. Any failure shown above remains a limitation rather than an exclusion.','SmallX')
add('Quantization anchor and integer interface','H2X')
add('Each INT8 model is generated from its paired corrected folded FP32 graph. Constants and fused activations of the regenerated FP32 graph match the audited source. The quantization comparison is INT8 minus paired FP32; original-Keras-to-FP32 differences are reported separately. Calibration uses 32 normal training recordings from each of seven IDs and eight distinct windows per recording: 224 recordings / 1,792 vectors. This bounded training-only subset is a study deviation from the reference every-fifth-vector calibration generator. Validation and test data are excluded. Main calibration seed 17202611 remains fixed; 17202612 and 17202613 are sensitivity checks, not candidates for best-sample selection.')
add('q = native TFLite QUANTIZE(x; scale, zero_point)<br/>x_hat = (q_out - zero_point_out) * scale_out','CodeX')
add('An installed-runtime oracle identified ten one-unit differences among 1,756,160 training-probe input elements with the initial custom nearest-even preprocessing. Final evaluations uniformly use native built-in QUANTIZE v2, with no default delegates for this external conversion. Seed-17 affected evaluations were rerun under distinct IDs; the initial results remain archived. The INT8 model has int8 input and output; affine parameters, representable-grid coverage, actual endpoint counts and dequantization are checked. The deployment graph has no float fallback. Scores use the same original floating features; external float preprocessing is not claimed to be integer-only.')
page('3. Perturbations, uncertainty and sensitivity')
add('Paired added-noise conditions','H2X')
add('Original, extra 20 dB and extra 10 dB Gaussian-noise conditions are fixed before evaluation. Noise seeds are 20261125, 20261126 and 20261127. A stable source SHA256 plus the fixed seed initializes PCG64. Both models and all trained weights use identical perturbed waveforms; strengths share the same underlying noise direction. Empirical whole-recording signal/noise powers determine the mixing coefficient. The waveform is mixed in FP64, cast to FP32 and its achieved SNR is measured after casting.')
add('No waveform clipping, peak normalization, retraining or recalibration is introduced. Silence has an explicit unchanged-waveform policy and undefined SNR. Noise hashes, achieved SNR, peaks and out-of-range fractions are archived. Added SNR describes an extra synthetic perturbation, not the machine/background SNR of the already noisy recordings.')
add('Paired conditional intervals','H2X')
rows=[['Condition','INT8 - FP32 AUC','AUC conditional 95% interval','INT8 - FP32 pAUC']]
intervals=summary['conditional_intervals']
for c,label in zip(conditions,labels):
    a=next(x for x in intervals if x['condition']==c and x['metric']=='roc_auc')
    b=next(x for x in intervals if x['condition']==c and x['metric']=='standardized_pauc_0_1')
    rows.append([label,f"{a['estimate']:+.5f}",f"[{a['conditional_ci95_low']:+.5f}, {a['conditional_ci95_high']:+.5f}]",f"{b['estimate']:+.5f}"])
table(rows,[92,120,165,128])
add('1,000 percentile bootstraps resample complete recordings, stratified by the four fixed IDs and class. Every model, noise condition and realization uses the same indices. Intervals are conditional on these trained models, observed IDs and fixed perturbations; within-ID/class recordings are treated as exchangeable, without session-level dependence modeling. They are not total uncertainty intervals over training seeds or unseen machines. Training-seed variability is reported separately as sample SD; three seeds are a small sample. The follow-up was specified after initial seed-17 observations and is exploratory, not a preregistered confirmatory test.','SmallX')
add('Calibration and per-ID review','H2X')
add('All nine original-condition INT8 calibration/training combinations are retained. The calibration sensitivity table shows their per-ID and macro scores; none replaces the preselected main calibration. Per-ID and per-training/noise-seed tables are included to prevent a favorable macro average or one noise realization from hiding variability. The sign of an AUC contrast alone does not establish a universal benefit: low-false-positive pAUC and individual-ID behavior must also be examined.')
add(f"The largest original-condition macro-AUC range across the three calibration samples within one training seed is {calibration_spread:.4f}. This is sensitivity to these fixed samples, not an estimate over every possible calibration dataset.")
page('4. Runtime, provenance and scope')
add('Host runtime measurements','H2X')
rows=[['Train seed','File bytes: FP32 / INT8','Median FP32 / INT8 (us)','p95 FP32 / INT8 (us)']]
for (seed,c),(_,b) in zip(conversion,bench):
    values=b['variants']
    rows.append([seed,f"{c['fp32_bytes']} / {c['int8_bytes']}",
        f"{values['fp32']['median_microseconds']:.2f} / {values['int8']['median_microseconds']:.2f}",
        f"{values['fp32']['p95_microseconds']:.2f} / {values['int8']['p95_microseconds']:.2f}"])
table(rows,[62,160,145,138])
add('Apple M2, macOS 14.6.1, 8 GiB host RAM; one-thread TFLite default XNNPACK when available, batch one. Each variant receives 200 warmups and 5,000 measured set_tensor + invoke + get_tensor calls, including Python call/indexing and array-copy overhead, in alternating blocks. External quantization/dequantization, features and scoring are excluded. Measurements are performed without concurrent campaign training/evaluation. Runtime kernels differ by dtype, so ratios describe this host/runtime only. No MCU latency, full-application latency or energy inference is made.')
add('Provenance and replay','H2X')
add('The source is pinned to MLCommons/tiny commit 4addd0fa08d216e20637637874e084895f289da4 [2]. Official archive MD5 and local SHA256 are recorded. Each recording, feature cache, trained model, calibration sample and prediction file has provenance. Run directories are unique; failed checks and interrupted seed-17 continuations remain available. Dependencies are isolated, pinned and recorded with the exact installed lock.')
add('The result package includes code, final models, training histories, prediction CSVs, complete per-ID metrics, conditional intervals, calibration manifests, numerical audits and checksums. Audio archives, the large feature cache and the machine-specific virtual environment remain outside the transfer archive; their exact restoration sources and hashes are supplied. A standard-library verifier recomputes the supplied metric tables and file hashes without TensorFlow or GPU installation.')
add('Mac owns all computational stages. The received Windows package documents hardware/tool preflight and dependency/network failures; it contains no successful audio inference or training. Its payload was checked locally. Windows execution is therefore not used as evidence for the reported scientific results and is not needed to complete them.')
add('Limits on interpretation','H2X')
add('This restores a reference pipeline in a documented compatibility environment, not the historical TF2.3 binary stack. It evaluates the full development set, not an audited MLPerf submission dataset or score. Only ToyCar and four development-test IDs are evaluated. Validation is the reference ID-07 tail split. Three training, noise and calibration seeds improve descriptive coverage but do not establish broad generalization. Synthetic Gaussian noise does not validate real industrial shifts or adversarial security. No new model or publication-ready novelty is established.')
page('References and evidence guide')
for reference in refs:
    add(f"[{reference['id']}] {html.escape(reference['citation'])} <link href=\"{html.escape(reference['url'])}\" color=\"#176d97\">Source</link>",'SmallX')
add('Dataset attribution','H2X')
add('The DCASE releases request citation of ToyADMOS, MIMII and the DCASE2020 Task2 description [3-7]. Only ToyCar data are evaluated here. The dataset pages state CC BY-NC-SA 4.0; upstream code attribution and license text are retained. This document does not supply a new license for original data or code.','SmallX')
add('Evidence locations inside the delivery','H2X')
for text in ['analysis/aggregate_metrics.csv: means and training-seed SD, all IDs.',
    'analysis/all_seed_condition_metrics.csv: every main training/noise/condition metric.',
    'analysis/paired_conditional_intervals.csv: paired contrasts and conditional intervals.',
    'analysis/calibration_sensitivity.csv: all calibration samples, without best-run selection.',
    'results/: per-run original predictions, protocols, hashes, failed checks and numerical audits.',
    'models_and_training/: final model files, configuration and complete epoch history.',
    'MANIFEST_SHA256.json and verify_campaign.py: transfer and metric review.',
    'Chinese handoff guide: remaining personal review and explanation work.']:
    add(html.escape(text),'SmallX')
add('The conclusions are generated from completed run artifacts. All source counts and pairings are checked before aggregation; no failed prediction is converted to a zero score or dropped.','SmallX')


def decorate(canvas,document):
    width,height=A4
    canvas.saveState();canvas.setStrokeColor(colors.HexColor('#c6d5dd'));canvas.line(43,height-36,width-43,height-36)
    canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#61727b'))
    canvas.drawString(43,height-27,'TOYCAR ANOMALY DETECTION  |  REPRODUCTION REPORT')
    canvas.drawString(43,25,'Reference pipeline + documented compatibility changes')
    canvas.drawRightString(width-43,25,str(document.page));canvas.restoreState()


document=SimpleDocTemplate(str(args.output),pagesize=A4,rightMargin=43,leftMargin=43,topMargin=52,bottomMargin=43,
    title='Reproducing the MLPerf Tiny ToyCar anomaly detector',author='Research project report')
document.build(story,onFirstPage=decorate,onLaterPages=decorate)
from pypdf import PdfReader
reader=PdfReader(str(args.output))
all_text='\n'.join(page.extract_text() or '' for page in reader.pages)
for text in ['118,032','6,300','References and evidence guide','Compatibility']:
    assert text.lower() in all_text.lower(),text
(run/'report_metadata.json').write_text(json.dumps({'pdf_path':str(args.output),'pages':len(reader.pages),
    'generated_at':datetime.now(ZoneInfo('Asia/Kuala_Lumpur')).isoformat(),'text_checks_passed':True,
    'visual_review_required':True},indent=2)+'\n')
print(json.dumps({'pdf':str(args.output),'pages':len(reader.pages),'text_checks':True}))
