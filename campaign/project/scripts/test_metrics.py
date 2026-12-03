"""Numerical/protocol checks; synthetic fixtures are not experiment results."""
import math
import unittest
from metrics_core import auc_and_standardized_pauc, summarize


class MetricChecks(unittest.TestCase):
    def test_perfect_ranking(self):
        self.assertEqual(auc_and_standardized_pauc([0, 0, 1, 1], [0, 1, 2, 3]), (1.0, 1.0))

    def test_ties_are_grouped(self):
        auc, pauc = auc_and_standardized_pauc([0, 1, 0, 1], [2, 2, 2, 2])
        self.assertAlmostEqual(auc, 0.5)
        self.assertAlmostEqual(pauc, 0.5)

    def test_reversed_ranking(self):
        auc, pauc = auc_and_standardized_pauc([0, 0, 1, 1], [3, 2, 1, 0])
        self.assertEqual(auc, 0.0)
        self.assertAlmostEqual(pauc, 0.4736842105263158)

    def test_nonfinite_score_rejected(self):
        for bad in [float('nan'), float('inf'), float('-inf')]:
            with self.assertRaises(ValueError):
                auc_and_standardized_pauc([0, 1], [0, bad])

    def test_missing_class_rejected(self):
        with self.assertRaises(ValueError):
            auc_and_standardized_pauc([0, 0], [1, 2])

    def test_empty_template_rejected(self):
        with self.assertRaises(ValueError):
            summarize([])

    def test_failures_and_duplicates_rejected(self):
        row = dict(run_id='synthetic', model_variant='test', condition='original',
                   machine_id='01', recording_id='a', label='0', anomaly_score='1', status='error')
        with self.assertRaises(ValueError):
            summarize([row])
        row['status'] = 'ok'
        with self.assertRaises(ValueError):
            summarize([row, row])

    def test_macro_is_not_pooled(self):
        rows = []
        # Each ID ranks correctly, but arbitrary between-ID offsets hurt pooled AUC.
        for machine_id, scores in [('01', [100, 101]), ('02', [0, 1])]:
            for index, (label, score) in enumerate(zip([0, 1], scores)):
                rows.append(dict(run_id='synthetic', model_variant='test', condition='original',
                                 machine_id=machine_id, recording_id=str(index), label=str(label),
                                 anomaly_score=str(score), status='ok'))
        self.assertEqual(summarize(rows)[-1]['roc_auc'], 1)
        self.assertEqual(auc_and_standardized_pauc([0, 1, 0, 1], [100, 101, 0, 1])[0], .75)

    def test_dense_bn_bias_formula(self):
        x, weight, bias = 3., 2., 4.
        mean, variance, gamma, beta, epsilon = 5., 8., 3., 2., 1.
        multiplier = gamma / math.sqrt(variance + epsilon)
        direct = ((x*weight + bias - mean) / math.sqrt(variance+epsilon))*gamma + beta
        corrected = x*(weight*multiplier) + beta + (bias-mean)*multiplier
        omitted_bias = x*(weight*multiplier) + beta - mean*multiplier
        self.assertAlmostEqual(direct, corrected)
        self.assertAlmostEqual(direct - omitted_bias, bias * multiplier)

    def test_against_sklearn_when_available(self):
        try:
            from sklearn.metrics import roc_auc_score
        except ImportError:
            self.skipTest('Pinned sklearn is not installed yet; external cross-check pending.')
        import random
        rng = random.Random(2026)
        for _ in range(100):
            labels = [0]*30 + [1]*20
            scores = [rng.randrange(12) for _ in labels]
            auc, pauc = auc_and_standardized_pauc(labels, scores)
            self.assertAlmostEqual(auc, roc_auc_score(labels, scores), places=12)
            self.assertAlmostEqual(pauc, roc_auc_score(labels, scores, max_fpr=.1), places=12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
