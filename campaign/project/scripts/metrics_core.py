"""Independent, standard-library recording-level metric checker.

This is a control implementation. Compare against the pinned sklearn version
before accepting scientific results from a new environment.
"""
import argparse
import bisect
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def roc_points(labels, scores):
    if len(labels) != len(scores) or not labels:
        raise ValueError('Labels and scores must be nonempty and aligned.')
    if any(type(y) not in (int, bool) or y not in (0, 1) for y in labels):
        raise ValueError('Labels must be binary integers.')
    if any(not math.isfinite(float(s)) for s in scores):
        raise ValueError('Non-finite anomaly score.')
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError('Both classes are required for AUC.')
    ranked = sorted(zip(scores, labels), reverse=True)
    points = [(0.0, 0.0)]
    tp = fp = 0
    index = 0
    while index < len(ranked):
        score = ranked[index][0]
        while index < len(ranked) and ranked[index][0] == score:
            tp += ranked[index][1]
            fp += 1 - ranked[index][1]
            index += 1
        points.append((fp / negatives, tp / positives))
    return points


def integrate(points):
    return sum((x1 - x0) * (y0 + y1) / 2
               for (x0, y0), (x1, y1) in zip(points, points[1:]))


def auc_and_standardized_pauc(labels, scores, max_fpr=0.1):
    if not 0 < max_fpr <= 1:
        raise ValueError('max_fpr must be in (0, 1].')
    points = roc_points(labels, scores)
    auc = integrate(points)
    if max_fpr == 1:
        return auc, auc
    stop = bisect.bisect_right([p[0] for p in points], max_fpr)
    left, right = points[stop - 1], points[stop]
    fraction = (max_fpr - left[0]) / (right[0] - left[0])
    endpoint = (max_fpr, left[1] + fraction * (right[1] - left[1]))
    partial = integrate(points[:stop] + [endpoint])
    minimum = 0.5 * max_fpr ** 2
    maximum = max_fpr
    standardized = 0.5 * (1 + (partial - minimum) / (maximum - minimum))
    return auc, standardized


def summarize(rows):
    if not rows:
        raise ValueError('No predictions: empty templates are not results.')
    grouped = defaultdict(list)
    seen = set()
    for row in rows:
        key = tuple(str(row.get(k, '')) for k in
                    ('run_id', 'model_variant', 'condition', 'machine_id', 'recording_id'))
        if not key[-1] or not key[-2]:
            raise ValueError('Missing recording_id or machine_id.')
        if key in seen:
            raise ValueError(f'Duplicate prediction: {key}')
        seen.add(key)
        if row.get('status') != 'ok':
            raise ValueError(f'Failed/missing prediction cannot enter metrics: {key}')
        label = int(row['label'])
        if str(row['label']) not in ('0', '1'):
            raise ValueError('Unexpected label encoding.')
        score = float(row['anomaly_score'])
        grouped[key[:-1]].append((label, score))
    output = []
    macros = defaultdict(list)
    for key, values in sorted(grouped.items()):
        labels, scores = zip(*values)
        auc, pauc = auc_and_standardized_pauc(labels, scores)
        result = dict(zip(('run_id', 'model_variant', 'condition', 'machine_id'), key))
        result.update(n_normal=labels.count(0), n_anomaly=labels.count(1),
                      n_failed=0, roc_auc=auc, standardized_pauc_0_1=pauc)
        output.append(result)
        macros[key[:-1]].append(result)
    for key, values in sorted(macros.items()):
        result = dict(zip(('run_id', 'model_variant', 'condition'), key))
        result.update(machine_id='macro', n_machine_ids=len(values),
                      roc_auc=sum(r['roc_auc'] for r in values)/len(values),
                      standardized_pauc_0_1=sum(r['standardized_pauc_0_1'] for r in values)/len(values))
        output.append(result)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    with args.predictions.open(newline='', encoding='utf-8') as stream:
        result = summarize(list(csv.DictReader(stream)))
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
